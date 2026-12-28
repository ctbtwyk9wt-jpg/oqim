# Model card

**What it predicts.** The probability that a company winning state auctions will be put on the procurement portal's public
tax-risk list. **What it does not predict:** default, non-delivery or wrongdoing.

**Intended use.** A demonstration of credit-style modelling on public data. Not for decisions about real companies.

## Data

| Set | Suppliers | Flagged | Deals considered |
| --- | ---: | ---: | --- |
| Fit | 3,362 | 911 | 2022-01-18 to 2023-01-17 |
| Calibration | 1,057 | 304 | same year, other suppliers |
| Test | 2,759 | 140 | 2023-06-26 to 2024-06-24 |

One row per supplier: its last deal before the wave. Companies flagged earlier are excluded. Sole proprietors are
excluded because the list has none. Seventeen features describe the deal and the supplier's previous 365 days; no names,
regions or identifiers go in, except a rough registration age derived from the TIN.

## Choices, and when they were made

| Choice | When |
| --- | --- |
| Label, waves, companies only, one row per supplier, rolling-year history, pricing terms | Before any model was trained |
| No monotone constraints, tree size, number of rounds | On the training wave, by cross-validation |
| Age-only rival, same-age AUC, a supplier split that does not depend on the download | **After** seeing the test score, to explain it |
| Track-record limit and manual review for newcomers | **After** the test, because of the demo |

The model was not re-tuned after the test. The stable split moved the test AUC from 0.847 to 0.846.

## Results

ROC AUC 0.846 (0.818–0.869), by resampling suppliers. PR AUC 0.247 at a base rate of 5.1%.
Same-age AUC 0.764; never-seen suppliers 0.837; suppliers seen in training as unflagged 0.792.

| Decision | Suppliers | Flagged later |
| --- | ---: | ---: |
| Approve | 52% | 1.6% |
| A person decides | 19% | 1.9% |
| Decline | 29% | 13.4% |

Under the illustrative terms (fee 4%, funding 18% a year for 60 days, 15% of the advance lost after a flag) this policy
earns 0.13 bn UZS on the test set. Without the track-record limit it earns 0.30 bn, and advancing to everyone
loses 0.80 bn. A few very large contracts dominate these sums, so treat them as a sanity check.

![Profit as more suppliers are approved](../reports/profit.png)

**Dishonest-supplier registry.** Of 2,689 companies active in the year before September 2025, only 7 were later put on this court-confirmed registry. The AUC on them is 0.52 (95% CI 0.32–0.72), too wide to claim anything.

## Known weaknesses

- **The label partly measures size.** Larger and older companies are flagged more often. The list has a `tax_gap` field, so it may
  concern VAT payers; small companies may be unflagged because nobody measured them.
- **How the list is compiled is not documented.** In the first wave the flags cluster in office hours, so some flags may depend on
  activity on the portal. The second wave was one batch, which is why it is the test.
- **The list has not grown since June 2024**, so the level of the probabilities is that of 2024.
- **Only winners are visible.** Companies that bid and lost are not in the data.

## Drift

Population stability index between training and test, largest first: `usual_discount` 0.15, `bids` 0.14, `discount` 0.14, `tenure_days` 0.10. Above about 0.25 would call for retraining.
