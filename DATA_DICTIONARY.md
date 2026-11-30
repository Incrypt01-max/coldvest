# Data dictionary

Source: Statlog German Credit (UCI 144), 1,000 loans. Target `default` = 1 if credit_risk == 0.

**Removed for the thin file (bank and bureau data):** status, credit_history, savings, other_installment_plans, number_credits.

**Thin-file fields used:** duration, amount, installment_rate, present_residence, age, people_liable, purpose, employment_duration, personal_status_sex, other_debtors, property, housing, job, telephone, foreign_worker.

**Trader economics (assumptions, adjustable in the app):** crates per week 10; value per crate 30,000 naira; spoilage 40% without and 10% with cold storage; solar cold box 687,700 naira; 26-week loan at 15% flat; approval needs food saved >= 1.3 x repayment.

## Room and investor assumptions (coldvest.py)

| Assumption | Value | Source or reason |
|---|---|---|
| Room cost | US$25,000 (simulated 17,500 to 32,500) | REEEP SOARING fact sheet: US$16,000 to 32,000 |
| Exchange rate | 1,358 naira per dollar | NFEM, 17 November 2026 |
| Crates | 150 of about 20 kg | ColdHubs-style room |
| Use | 70% average (beta distribution) | Assumption |
| Running costs | 30% of revenue | Assumption |
| Food saved | 1.5 kg per crate-day | Assumption: riskiest; measured first in the pilot |
| Tomato price | 1,200 naira per kg | 30,000 naira per 25 kg crate |
| Fair fee | 450 naira per crate-day (trader keeps 75%) | Fair fee rule |
| Credit share | 50% of crate-days stored on credit | Assumption |
| Default after scoring | 21.6%, half recovered | Thin-file model at 70% approval |
| Benchmark | 15.89% 364-day Treasury bill | CBN auction, 11 November 2026 |
