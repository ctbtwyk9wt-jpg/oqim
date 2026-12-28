# Oqim

[![CI](https://github.com/ctbtwyk9wt-jpg/oqim/actions/workflows/ci.yml/badge.svg)](https://github.com/ctbtwyk9wt-jpg/oqim/actions/workflows/ci.yml)

**Advances on state contracts in Uzbekistan, priced by a risk model built on a public history of 227k deals.**

A small company wins a state contract, buys materials, delivers, and only then gets paid. Oqim is a working prototype
of the engine a bank would need to advance that money: it scores the supplier, explains the score, makes an offer,
refuses to finance the same contract twice, and accounts for every tiyin.

![The demo: a contract, its risk, the reasons and the offer](docs/demo.png)

## Results

The model learned from companies flagged on the state portal's tax-risk list in early 2023. It was judged on
**2,759 companies active in the year before June 2024**, of which 140 were flagged in that month's batch.

| Ranking on the 2024 wave | ROC AUC (95% CI) | PR AUC | Flagged companies found in the riskiest 10% |
| --- | ---: | ---: | ---: |
| **Oqim model** | **0.846** (0.818–0.869) | 0.247 | 46% |
| Logistic regression | 0.838 (0.808–0.863) | 0.225 | 43% |
| Registration age alone | 0.786 (0.755–0.816) | 0.130 | 32% |
| "New and cheap is risky", written by hand | 0.436 (0.391–0.481) | 0.044 | 9% |

Among the suppliers it would approve, 1.6% were flagged; among those it declines, 13.4%.

![Predicted and observed share of flagged suppliers](reports/calibration.png)

## What the headline number does not say

The test score is higher than cross-validation on the training wave (0.775). That is a reason for suspicion, not for joy.

| Question | Answer |
| --- | --- |
| Is it a leak? | No sign of one. With shuffled training labels the AUC is 0.49. A test deletes the future and checks that no feature moves. |
| Does it only remember companies? | No. On 1,992 suppliers it had never seen the AUC is 0.837. |
| Then why is it higher? | The 2024 set has many newly registered companies, which are almost never flagged. Among companies of the same age the AUC is **0.764**. |
| Do the trees earn their keep? | Barely. Logistic regression is within the confidence interval. |
| Does it make more money than a simple rule? | Not under these illustrative terms. The best cut-off by registration age alone earns 0.48 bn UZS and the model's best earns 0.47 bn. |

## Four things the data overruled

1. **"Paid" did not mean paid.** The feed has a payment status that looks like a perfect label. In a sample of 1,213 deals
   it matched the treasury registration code one to one and did not depend on the age of the deal. A model trained on it
   would predict paperwork.
2. **Newcomers with deep discounts were not the risky ones.** That hand-written rule does worse than a coin flip. A constraint
   "older is safer" cost the first model 0.04 AUC before cross-validation exposed it.
3. **The probabilities did not travel.** 27% of the companies were flagged in the first wave and 5.1% in the second, so
   the untouched model predicted 25% on average. The order was right and the level was wrong. Moving one number, the
   intercept, cut the calibration error from 0.203 to 0.009 (measured on suppliers not used to set it).
4. **Unflagged is not safe.** The demo offered its best terms to a company with no history at all. The score was correct and
   the decision absurd. Now the model speaks only for tax risk; without a contract in the last year a person decides, and
   an advance never exceeds the largest contract the supplier won in that year.

More in the [model card](docs/model-card.md) and the [design notes](docs/design.md).

## How it works

```mermaid
flowchart LR
    feed[Public deals and<br/>tax-risk list] --> features[Point-in-time<br/>features]
    features --> model[Gradient boosting<br/>+ calibration]
    model --> policy[Offer policy<br/>+ track record]
    policy --> desk[Financing desk]
    desk --> guard[(One contract,<br/>one financing)]
    desk --> ledger[(oqim-ledger)]
```

- **One contract, one financing.** Press *Break me* in the demo: 1,000 simultaneous attempts to sell the same contract, spelled
  four ways. One goes through. The guard is a unique index, not an `if`.
- **Money is double-entry.** Advances and repayments go through [oqim-ledger](https://github.com/ctbtwyk9wt-jpg/oqim-ledger), in the same
  transaction as the claim on the contract.
- **Every offer has reasons**, computed from exact TreeSHAP values.

## Run it

```bash
docker compose up --build
```

Open [http://localhost:8000](http://localhost:8000). The trained model is in the repository, so no data is needed. The contracts in the demo are made up.

## Reproduce the numbers

```bash
pip install -e ".[dev]"
python scripts/fetch_flags.py                 # two public lists, seconds
python scripts/fetch_deals.py --workers 6     # 14,000 polite requests, a couple of hours
python -m oqim.train                          # under a minute
```

Tests need PostgreSQL (`OQIM_TEST_DSN`, by default `postgresql://oqim:oqim@localhost:5432/oqim_test`) and use generated data only: `pytest`.

## Limits

This is a prototype: the bank is simulated and no real money moves. A tax-risk flag is neither a default nor a finding of
wrongdoing; it is the best public outcome I found. Pricing terms are illustrative. Raw data and company names are not in
this repository, and the score must not be used to label real companies.

MIT license.
