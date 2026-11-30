import joblib, numpy as np, pandas as pd
import coldvest as cv
from sklearn.inspection import permutation_importance
d = cv.load(); y = d["default"].to_numpy(); res = {}
for name, num, cat in [("Full file (bank and bureau data)", cv.NUM, cv.FULL_CAT), ("Thin file (no bank or bureau data)", cv.THIN_NUM, cv.THIN_CAT)]:
    for kind in ("logit", "gbm"):
        res[(name, kind)] = cv.cv_scores(d, num, cat, kind)
mb, sb_, pb = cv.cv_scores(d, ["amount", "duration"], [], "logit")
best_thin = max([k for k in res if k[0].startswith("Thin")], key=lambda k: res[k][0]); best_full = max([k for k in res if k[0].startswith("Full")], key=lambda k: res[k][0])
p_thin = res[best_thin][2]
thin_model = cv.pipe(cv.THIN_NUM, cv.THIN_CAT, best_thin[1]).fit(d[cv.THIN_NUM + cv.THIN_CAT], y)
imp = permutation_importance(thin_model, d[cv.THIN_NUM + cv.THIN_CAT], y, scoring="roc_auc", n_repeats=10, random_state=0)
impdf = pd.DataFrame({"feature": cv.THIN_NUM + cv.THIN_CAT, "auc_drop": imp.importances_mean}).sort_values("auc_drop", ascending=False)
inc = cv.inclusion(y, p_thin)
M = {"n_loans": len(d), "default_rate": float(y.mean()),
     "models": [{"model": f"{k[0]} · {'logistic' if k[1]=='logit' else 'gradient boosting'}", "auc": v[0], "auc_sd": v[1]} for k, v in res.items()] + [{"model": "Loan size and duration only · logistic", "auc": mb, "auc_sd": sb_}],
     "best_thin": {"model": best_thin[1], "auc": res[best_thin][0]}, "best_full": {"model": best_full[1], "auc": res[best_full][0]},
     "approval_curve_thin": cv.approval_curve(y, p_thin), "inclusion": inc, "importance_thin": impdf.head(10).to_dict("records"),
     "room": cv.room_economics(), "fx": cv.FX, "tbill": cv.TBILL,
     "fair_fee": cv.fair_fee(), "fee_curve": cv.fee_curve(default_rate=inc["default_rate_approved"]),
     "investor_old_fee": cv.simulate_investor(fee_mean=200, default_rate=inc["default_rate_approved"]),
     "investor_scored": cv.simulate_investor(fee_mean=450, default_rate=inc["default_rate_approved"], scored=True),
     "investor_unscored": cv.simulate_investor(fee_mean=450, scored=False), "room_fair": cv.room_economics(fee=450)}

# ColdVest Shield: robustness layer
SC = [("Fixed fee, 1 room", dict(rooms=1, fee_rule="fixed")), ("Proof-of-Freshness fee, 1 room", dict(rooms=1)),
      ("Proof-of-Freshness, 3 rooms", dict(rooms=3)), ("Full Shield: 3 rooms + 15% first-loss", dict(rooms=3, reserve=0.15)),
      ("Full Shield, if only 1.0 kg saved", dict(rooms=3, reserve=0.15, kg_mean=1.0))]
M["shield"] = [dict(name=nm, **{k: v for k, v in cv.simulate_portfolio(n=4000, **kw).items() if k != "samples"}) for nm, kw in SC]
M["shield_samples"] = {"single_fixed": cv.simulate_portfolio(n=1500, rooms=1, fee_rule="fixed")["samples"], "shield": cv.simulate_portfolio(n=1500, rooms=3, reserve=0.15)["samples"]}
cv.save_json(M, cv.RESULTS / "metrics.json")
joblib.dump(thin_model, cv.MODELS / "coldvest_thinfile.joblib")
o = d.copy(); o["p_default_thin_oof"] = p_thin; o.to_csv(cv.PROC / "loans_scored.csv", index=False)
print(M["room_fair"]); print(M["fair_fee"]); print([{k: round(v,3) for k,v in x.items()} for x in M["fee_curve"]]); print({k: v for k, v in M["investor_scored"].items() if k != "samples"}); print({k: v for k, v in M["investor_unscored"].items() if k != "samples"}); print(inc)
