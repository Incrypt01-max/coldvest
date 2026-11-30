# COLDVEST: your money, their market, less waste

**Team XNERGIA** · Igbinosa Nosa Delight · Udomeh Ebinum Gerald · Olajide Komolafe
10Alytics Global Hackathon 2026 · Finance track · SDG 12.3

![COLDVEST](hero.png)

Close to half of Nigeria's fresh tomatoes are lost after harvest. Solar cold rooms keep them fresh for up to 21 days instead of 2,
but one room costs about US$25,000, far beyond any single trader. ColdVest lets anyone **own a slice of a solar cold room from ₦50,000**:

1. **Invest.** Small and diaspora investors fund a named room at a market.
2. **Store.** Traders pay a fee per crate per day, capped by the **fair fee rule**: the trader always keeps at least 75% of the food value storage saves her.
3. **Credit.** A thin-file model lets traders with no bank history store now and pay at sale.
4. **Return.** Fees, after running costs and unpaid fees, flow back to investors over 7 years.

## Results

| What | Result |
|---|---|
| Median investor return, old fee (₦200) | 1.2% a year; loss in 44% of futures (the problem our first model found) |
| Median investor return, fair fee (₦450) | 27.7% a year; beats 364-day T-bills (15.89%) in 86% of 4,000 futures; loss in 0.6% |
| Food saved per room | about 57 tonnes a year |
| Thin-file credit model | ROC-AUC 0.706 (full bank file 0.786); approving the safest 70% cuts defaults from 30% to 21.6% |
| **ColdVest Shield** (Proof-of-Freshness fee + 3-room slices + 15% first-loss) | beats T-bills in 89% of futures, bad case 15.1%, loss in 0.7%; trader keeps 75% in every future |

## The ColdVest Shield (robustness layer)

Stress-testing our own design showed that a flat ₦450 fee leaves the trader with under 54% of the value saved in the worst 1 future in 10.
Three layers fix it: **Proof-of-Freshness fee** (crates weighed in and out; fee = 25% of value actually saved), **slices across three markets**,
and a **15% first-loss partner** (investors paid first, capped at 30% a year). See `coldvest.simulate_portfolio` and the Shield tab.

Traders use ColdVest through a **USSD menu** that works on any handset with no data (Trader phone tab).

**Riskiest assumptions.** Food saved per crate-day (at 1.0 kg instead of 1.5 kg, even the full Shield beats T-bills in only about half of futures) and room cost
(at US$40,000 the median is about 11%). The pilot measures both before any money is raised. Returns are simulations, not pilot data.
Credit data is German (UCI), a stand-in until pilot repayment data exists. Any public offer must use an SEC Nigeria registered crowdfunding portal.

## Run it

```bash
pip install -r requirements.txt
python run_pipeline.py          # credit models, room economics, investor simulations -> results/metrics.json
streamlit run app.py            # the prototype
python make_notebook.py         # rebuilds and executes notebooks/coldvest_analysis.ipynb
```

## What is in the repository

All files sit in one folder: `app.py` (Streamlit prototype), `coldvest.py` (models, simulations, Shield), `run_pipeline.py`, `make_notebook.py`,
`coldvest_analysis.ipynb` (executed notebook), `german_credit.csv` (source data, UCI 144), `loans_scored.csv`, `coldvest_thinfile.joblib` (trained model),
`metrics.json` (every number used), `DATA_DICTIONARY.md`, and the pitch PDF, proposal, impact assessment and 2-minute film.

## Sources

- IFPRI on ColdHubs (shelf life 2 to 21 days): https://www.ifpri.org/blog/coldhubs-addressing-crucial-problem-food-loss-nigeria-solar-powered-refrigeration
- PwC, Nigerian tomato industry (about 45% lost): https://www.pwc.com/ng/en/assets/pdf/nigeria-tomato-industry.pdf
- REEEP SOARING fact sheet (rooms cost US$16,000 to 32,000): https://reeep.org/wp-content/uploads/2024/11/SOARING-fact-sheet-solar-cooling.pdf
- Nairametrics, 364-day T-bill at 15.89% (11 November 2026): https://nairametrics.com/2026/11/12/ntb-investors-pour-n1-08-trillion-on-364-day-bill-179-85-of-n600-billion-offer/
- TechEconomy, NFEM ₦1,358.09 per dollar (17 November 2026): https://techeconomy.ng/dollar-to-naira-exchange-rate-today-november-18-2026
- Statlog German Credit, UCI: https://archive.ics.uci.edu/dataset/144

Live prototype and interactive web pitch: links in our portal submission.
