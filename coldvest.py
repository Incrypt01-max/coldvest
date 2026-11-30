"""ColdVest: own a slice of a solar cold room.

1. Room economics and a Monte Carlo investor model (4,000 futures) against 364-day Treasury bills.
2. Fair fee rule (original idea): the trader keeps at least 75% of the food value storage saves her.
3. Thin-file credit scoring for "store now, pay at sale", trained on real loan outcomes (Statlog German Credit,
   1,000 loans) with every bank and bureau field removed, compared with a full-file model.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import roc_auc_score, brier_score_loss

ROOT = Path(__file__).resolve().parent
FLAT = not (ROOT / "data").exists() and (ROOT / "metrics.json").exists()  # phone-friendly upload: every file in one folder
if FLAT:
    RAW = ROOT / "german_credit.csv"; PROC = MODELS = RESULTS = ROOT
else:
    RAW = ROOT / "data" / "raw" / "german_credit.csv"
    PROC = ROOT / "data" / "processed"; MODELS = ROOT / "models"; RESULTS = ROOT / "results"
    for p in (PROC, MODELS, RESULTS): p.mkdir(parents=True, exist_ok=True)

NUM = ["duration", "amount", "installment_rate", "present_residence", "age", "number_credits", "people_liable"]
FULL_CAT = ["status", "credit_history", "purpose", "savings", "employment_duration", "personal_status_sex", "other_debtors",
            "property", "other_installment_plans", "housing", "job", "telephone", "foreign_worker"]
# Thin file: no bank account balance, no savings account, no bureau history, no record of other credits
BUREAU = ["status", "credit_history", "savings", "other_installment_plans", "number_credits"]
THIN_NUM = [c for c in NUM if c not in BUREAU]; THIN_CAT = [c for c in FULL_CAT if c not in BUREAU]

def load():
    d = pd.read_csv(RAW)
    d["default"] = (d["credit_risk"] == 0).astype(int)  # 0 = bad credit in this encoding
    return d

def pipe(num, cat, kind="gbm"):
    pre = make_column_transformer((StandardScaler(), num), (OneHotEncoder(handle_unknown="ignore"), cat))
    est = LogisticRegression(max_iter=2000, C=0.5) if kind == "logit" else HistGradientBoostingClassifier(max_iter=200, learning_rate=0.04, max_depth=3, min_samples_leaf=25, l2_regularization=1.0, random_state=0)
    if kind == "gbm":
        pre = make_column_transformer((OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat), ("passthrough", num))
    return make_pipeline(pre, est)

def cv_scores(d, num, cat, kind, seeds=(1, 2, 3, 4, 5)):
    """Repeated 5-fold out-of-fold predictions (small data: 1,000 loans)."""
    aucs, preds = [], np.zeros(len(d))
    for s in seeds:
        p = cross_val_predict(pipe(num, cat, kind), d[num + cat], d["default"], cv=StratifiedKFold(5, shuffle=True, random_state=s), method="predict_proba")[:, 1]
        aucs.append(roc_auc_score(d["default"], p)); preds += p / len(seeds)
    return float(np.mean(aucs)), float(np.std(aucs)), preds

def approval_curve(y, p, rates=(0.5, 0.6, 0.7, 0.8)):
    out = []
    for r in rates:
        thr = np.quantile(p, r); ok = p <= thr
        out.append({"approval_rate": r, "default_rate_approved": float(y[ok].mean()), "default_rate_declined": float(y[~ok].mean())})
    return out

def payback(crates_per_week=10, crate_value=30000, loss_without=0.40, loss_with=0.10, fee_per_crate_day=250, days_stored=4,
            asset_cost=687700, weeks=26, interest_flat=0.15, margin=1.3):
    """Trader economics (all inputs adjustable in the app; defaults are illustrative, see README for sources).
    Option A: pay-per-crate storage at a shared solar cold room. Option B: own a solar cold box on credit."""
    saved_per_crate = crate_value * (loss_without - loss_with)
    store_cost = fee_per_crate_day * days_stored
    weekly_saving_A = crates_per_week * (saved_per_crate - store_cost)
    weekly_repay_B = asset_cost * (1 + interest_flat) / weeks
    weekly_saving_B = crates_per_week * saved_per_crate
    return {"saved_per_crate": saved_per_crate, "store_cost_per_crate": store_cost, "weekly_net_gain_A": weekly_saving_A,
            "weekly_repay_B": weekly_repay_B, "weekly_saving_B": weekly_saving_B, "coverage_B": weekly_saving_B / weekly_repay_B,
            "approve_B": bool(weekly_saving_B >= margin * weekly_repay_B), "kg_saved_per_year": crates_per_week * 52 * 25 * (loss_without - loss_with),
            "weeks_to_payback_B": asset_cost * (1 + interest_flat) / weekly_saving_B}

def inclusion(y, p_thin, approve_rate=0.7):
    """Thin-file applicants a lender can now price: share approved by the thin-file model at a target approval rate,
    and the default rate among them, against the portfolio average."""
    thr = np.quantile(p_thin, approve_rate); ok = p_thin <= thr
    return {"approval_rate": approve_rate, "default_rate_approved": float(y[ok].mean()), "portfolio_default_rate": float(y.mean()),
            "relative_default_cut": float(1 - y[ok].mean() / y.mean())}

def save_json(o, path): Path(path).write_text(json.dumps(o, indent=2, default=float))


FX = 1358.0  # naira per US dollar, official NFEM rate, mid-November 2026
TBILL = 0.1589  # 364-day Nigerian Treasury Bill stop rate, 11 November 2026

def room_economics(cost_usd=25000, crates=150, fee=200, util=0.70, opex_share=0.30, years=7, fx=FX, kg_saved_per_crate_day=1.5):
    """One solar cold room (ColdHubs-style: about 3 t, 150 crates of 20 kg, fee per crate per day; cost USD 16k to 32k).
    Returns yearly revenue, net cash to investors, simple yield, payback and food saved."""
    capex = cost_usd * fx
    revenue = crates * util * fee * 365
    net = revenue * (1 - opex_share)
    kg = crates * util * 365 * kg_saved_per_crate_day
    return {"capex": capex, "revenue": revenue, "net": net, "yield": net / capex, "payback_years": capex / net, "kg_saved_per_year": kg}

def irr(cfs):
    lo, hi = -0.99, 2.0
    f = lambda r: sum(c / (1 + r) ** t for t, c in enumerate(cfs))
    if f(lo) * f(hi) > 0: return float("nan")
    for _ in range(100):
        mid = (lo + hi) / 2
        if f(lo) * f(mid) <= 0: hi = mid
        else: lo = mid
    return (lo + hi) / 2

def simulate_investor(n=4000, seed=7, years=7, default_rate=0.216, recovery=0.5, cost_usd=25000, fee_mean=200, util_a=7, util_b=3, opex_share=0.30, scored=True):
    """Monte Carlo of a 7-year cold-room note. Uncertain: utilisation (beta, mean 0.70), fee (normal around 200 naira),
    cost (uniform USD 16k to 32k around the chosen cost), and unpaid fees from traders who store now and pay at sale.
    Unpaid share = default rate x (1 - recovery). Default rate 21.6% comes from the thin-file model approving the safest
    70% of applicants; unscored lending uses the 30% portfolio average."""
    rng = np.random.default_rng(seed); out = []; dr = default_rate if scored else 0.30
    for _ in range(n):
        u = rng.beta(util_a, util_b); fee = max(80, rng.normal(fee_mean, 30)); cost = rng.uniform(cost_usd * 0.7, cost_usd * 1.3) * FX
        credit_share = 0.5  # half of crate-days are stored on credit (store now, pay at sale)
        loss = credit_share * dr * (1 - recovery)
        net = 150 * u * fee * 365 * (1 - opex_share) * (1 - loss)
        out.append(irr([-cost] + [net] * years))
    a = np.array(out)
    return {"irr_p10": float(np.nanpercentile(a, 10)), "irr_p50": float(np.nanpercentile(a, 50)), "irr_p90": float(np.nanpercentile(a, 90)),
            "prob_beats_tbill": float(np.nanmean(a > TBILL)), "prob_loss": float(np.nanmean(a < 0)), "samples": [float(x) for x in np.nan_to_num(a, nan=-0.99)[:1500]]}


def fair_fee(kg_saved_per_crate_day=1.5, price_per_kg=1200, trader_share=0.75):
    """Original idea: the fee is set so the trader keeps at least `trader_share` of the food value cold storage saves.
    Value saved per crate-day = kg saved x price per kg (default 30,000 naira per 25 kg crate = 1,200 naira per kg)."""
    v = kg_saved_per_crate_day * price_per_kg
    return {"value_saved_per_crate_day": v, "max_fair_fee": v * (1 - trader_share), "trader_share": trader_share}

def fee_curve(fees=(100, 200, 300, 400, 450, 500), default_rate=0.216):
    rows = []
    for f in fees:
        s = simulate_investor(n=1500, fee_mean=f, default_rate=default_rate)
        rows.append({"fee": f, "irr_p50": s["irr_p50"], "irr_p10": s["irr_p10"], "irr_p90": s["irr_p90"], "prob_beats_tbill": s["prob_beats_tbill"],
                     "trader_keeps": 1 - f / fair_fee()["value_saved_per_crate_day"]})
    return rows


# ---------------- Robustness layer: ColdVest Shield ----------------
def simulate_portfolio(n=4000, seed=11, rooms=1, rho=0.35, years=7, cost_usd=25000, fee_rule="measured", fixed_fee=450,
                       kg_mean=1.5, kg_sd=0.35, price_mean=1200, price_sd=0.20, util_mean=0.70, util_conc=10,
                       opex_share=0.30, default_rate=0.216, recovery=0.5, credit_share=0.5, reserve=0.0, cap=0.30):
    """Monte Carlo of an investor whose money is split equally across `rooms` cold rooms in different markets.
    Each room's utilisation, food saved per crate-day and tomato price get a market-wide shock (correlation rho) plus a
    room-specific shock, so diversification helps but cannot remove common risk.
    fee_rule="measured": Proof-of-Freshness fee = 25% of the value storage actually saved (crates weighed in and out),
    so the trader keeps 75% in every future. fee_rule="fixed": flat fee regardless of what was saved.
    reserve: share of the room cost raised from a first-loss partner (grant or operator) that absorbs losses first;
    investors are paid first, up to a capped return (cap), and the partner takes what is left."""
    from scipy.stats import norm, beta as B
    rng = np.random.default_rng(seed); a, b = util_mean * util_conc, (1 - util_mean) * util_conc
    out, trader_keep = [], []
    for _ in range(n):
        zm = rng.standard_normal(3)
        cost = net = 0.0; keeps = []
        for _ in range(rooms):
            e = rng.standard_normal(3); s = np.sqrt(rho) * zm + np.sqrt(1 - rho) * e
            u = B.ppf(norm.cdf(s[0]), a, b)
            kg = max(0.2, kg_mean * np.exp(kg_sd * s[1] - kg_sd ** 2 / 2))
            price = price_mean * np.exp(price_sd * s[2] - price_sd ** 2 / 2)
            value = kg * price
            fee = 0.25 * value if fee_rule == "measured" else fixed_fee
            keeps.append(1 - fee / value)
            c = rng.uniform(cost_usd * 0.7, cost_usd * 1.3) * FX
            loss = credit_share * default_rate * (1 - recovery)
            cost += c; net += 150 * u * fee * 365 * (1 - opex_share) * (1 - loss)
        inv = cost * (1 - reserve)
        if reserve > 0:  # waterfall: investors are paid first, up to a capped 30% a year; the first-loss partner gets the rest
            A = inv * cap / (1 - (1 + cap) ** -years); pay = min(net, A)
        else:
            pay = net
        out.append(irr([-inv] + [pay] * years))
        trader_keep.append(np.mean(keeps))
    arr = np.array(out)
    return {"rooms": rooms, "fee_rule": fee_rule, "reserve": reserve, "irr_p10": float(np.nanpercentile(arr, 10)), "irr_p50": float(np.nanpercentile(arr, 50)),
            "irr_p90": float(np.nanpercentile(arr, 90)), "prob_beats_tbill": float(np.nanmean(arr > TBILL)), "prob_loss": float(np.nanmean(arr < 0)),
            "trader_keeps_min": float(np.min(trader_keep)), "trader_keeps_p10": float(np.percentile(trader_keep, 10)),
            "samples": [float(x) for x in np.nan_to_num(arr, nan=-0.99)[:1500]]}
