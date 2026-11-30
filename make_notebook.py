import nbformat as nbf, os, sys
from nbconvert.preprocessors import ExecutePreprocessor
md=nbf.v4.new_markdown_cell; code=nbf.v4.new_code_cell
nb=nbf.v4.new_notebook(); nb.cells=[
md("# ColdVest: own a slice of a solar cold room (investor returns, fair fee, thin-file credit)\n**Team XNERGIA · 10Alytics Global Hackathon 2026 · Finance track · SDG 12**\n\nCredit data: Statlog German Credit (1,000 real loans). Trader economics: adjustable assumptions from Nigerian studies and 2026 price listings."),
code("import os, sys; sys.path.insert(0, os.getcwd())\nimport pandas as pd, numpy as np, coldvest as fc\nd = fc.load(); print(d.shape, 'default rate', d['default'].mean())"),
md("## 1. Exploration"),
code("d.groupby('employment_duration')['default'].agg(['mean','size']).round(3)"),
code("d.groupby(pd.qcut(d['duration'], 4))['default'].mean().round(3)"),
md("## 2. Full file versus thin file\nThe thin file removes everything a trader without a bank relationship cannot show: account balance, savings, bureau history, other credits, number of credits. 5 x repeated 5-fold cross-validation (small data)."),
code("rows=[]\nfor name,num,cat in [('Full file',fc.NUM,fc.FULL_CAT),('Thin file',fc.THIN_NUM,fc.THIN_CAT)]:\n    for kind in ('logit','gbm'):\n        m,s,p=fc.cv_scores(d,num,cat,kind); rows.append({'data':name,'model':kind,'auc':m,'sd':s})\n        if name=='Thin file' and kind=='gbm': p_thin=p\npd.DataFrame(rows).round(3)"),
code("pd.DataFrame(fc.approval_curve(d['default'].to_numpy(), p_thin)).round(3)"),
code("pd.Series(fc.inclusion(d['default'].to_numpy(), p_thin)).round(3)"),
md("## 3. Room economics\nOne ColdHubs-style room: 150 crates of 20 kg, fee per crate per day, cost US$16k to 32k (central US$25k), NFEM rate N1,358 per dollar, 70% use, 30% running costs."),
code("pd.DataFrame([dict(fee=f, **fc.room_economics(fee=f)) for f in (200, 450)]).round(3)"),
md("## 4. Investor returns: 4,000 simulated futures vs 364-day Treasury bills (15.89%)\nAt the old fee (N200) the median return is about 1%. This is the problem our first model found."),
code("old = fc.simulate_investor(fee_mean=200); new = fc.simulate_investor(fee_mean=450); unsc = fc.simulate_investor(fee_mean=450, scored=False)\npd.DataFrame({k: {m: v for m, v in r.items() if m != 'samples'} for k, r in [('old fee 200', old), ('fair fee 450, scored credit', new), ('fair fee 450, unscored credit', unsc)]}).T.round(3)"),
md("## 5. The fair fee rule (original idea)\nThe trader keeps at least 75% of the food value storage saves her. Value saved = 1.5 kg x N1,200 per kg = N1,800 per crate-day, so the fee cap is N450."),
code("print(fc.fair_fee()); pd.DataFrame(fc.fee_curve()).round(3)"),
code("# sensitivity: the two riskiest assumptions\nrows=[]\nfor kg in (0.75, 1.0, 1.5, 2.0):\n    for price in (800, 1200, 1600):\n        cap = fc.fair_fee(kg, price)['max_fair_fee']; r = fc.simulate_investor(n=800, fee_mean=cap)\n        rows.append({'kg_saved': kg, 'price_per_kg': price, 'fee_cap': cap, 'irr_p50': r['irr_p50'], 'beats_tbill': r['prob_beats_tbill']})\npd.DataFrame(rows).round(3)"),
md("## 6. Robustness: the ColdVest Shield\nFood saved, tomato price, room use and cost vary together across markets (correlation 0.35). We compare a flat fee with the Proof-of-Freshness fee (25% of measured value saved), slices across 3 rooms, and a 15% first-loss partner (investors paid first, capped at 30%)."),
code("SC = [('Flat fee, 1 room', dict(rooms=1, fee_rule='fixed')), ('Proof-of-Freshness, 1 room', dict(rooms=1)), ('Proof-of-Freshness, 3 rooms', dict(rooms=3)), ('Full Shield', dict(rooms=3, reserve=0.15)), ('Full Shield, 1.0 kg', dict(rooms=3, reserve=0.15, kg_mean=1.0))]\npd.DataFrame([dict(design=n, **{k: v for k, v in fc.simulate_portfolio(n=2000, **kw).items() if k not in ('samples', 'fee_rule')}) for n, kw in SC]).round(3)"),
md("Reading: the flat fee leaves the trader with under 54% of the value saved in the worst 1 future in 10. The Proof-of-Freshness fee fixes that but adds investor risk; diversification and the first-loss partner bring investors back to beating T-bills in about 89% of futures."),
md("## 7. Honest reading\n- German Credit proves the thin-file method, not Nigerian default rates.\n- Trader inputs are assumptions; a cooperative pilot must measure them.\n- Returns are simulations from published ranges. The riskiest numbers are kg saved per crate-day and tomato price (see sensitivity); the Mile 12 pilot measures them first.\n- Credit scoring changes returns only a little because half of crate-days are on credit and half of defaults are recovered; its main value is letting thin-file traders store on credit safely.\n- A public offer must go through an SEC Nigeria registered crowdfunding portal."),
]
ExecutePreprocessor(timeout=900).preprocess(nb, {"metadata": {"path": os.getcwd()}})
os.makedirs("notebooks", exist_ok=True); nbf.write(nb, "notebooks/coldvest_analysis.ipynb"); print("notebook ok")
