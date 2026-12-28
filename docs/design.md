# Oqim: design

*Oqim* is Uzbek for "flow". Status: working prototype. No real money moves, and the bank is simulated.

## Problem

A small company wins a state contract and has to buy materials, deliver, and only then gets paid. Banks
want collateral it does not have. The contract itself is the collateral, if someone can answer three
questions quickly:

1. Is this contract real, and has it already been financed somewhere else?
2. Is this supplier safe to advance money to? The payer is the state, so the main risk is the **supplier**, not the payer's credit.
3. Where is every tiyin, from the advance to the final split?

Oqim answers them behind one API that a bank or microfinance organisation can call.

## Goals

- A supplier-risk model trained on **real** procurement history and judged the way a lender would judge it:
  out-of-time, calibrated, and compared in money, not only in AUC.
- A contract can be financed **once**, whatever the number of simultaneous attempts.
- Every movement of money is double-entry and safe to retry.
- Every decision comes with reasons a credit officer can read.

## Non-goals

A mobile app, crypto, a marketplace of investors, real lending, naming real companies as "risky" in public.

## Approaches considered

| Approach | Trade-off | Verdict |
| --- | --- | --- |
| Another factoring marketplace | Two platforms already share the digital segment | Rejected |
| Consumer or SME credit score on a public foreign dataset | Easy labels, no link to Uzbekistan | Rejected |
| **Supplier risk on state contracts + financing engine** | Noisy labels, but local, real and public | **Chosen** |

## Parts

| Part | Responsibility |
| --- | --- |
| `scripts/fetch_deals.py` | Resumable download of the public auction history |
| `oqim.data` | Clean deals; point-in-time features; label from a public list |
| `oqim.risk` | Baselines, model, out-of-time evaluation, calibration, reason codes |
| `oqim.policy` | Turns a probability into an offer: advance rate, fee, expected profit |
| `oqim.service` | API, financing state machine, double-financing guard, demo page |
| [`oqim-ledger`](https://github.com/ctbtwyk9wt-jpg/oqim-ledger) | Double-entry money core, a separate library |

## Decisions

1. **Features only look backwards.** A feature for a deal uses deals strictly before its timestamp. A test
   deletes the future and checks that no feature changes.
2. **Two waves, one experiment each.** The portal's tax-risk list grew in two waves: January to April 2023
   and 25 June 2024. The model learns from the first and is judged on the second, using only deals from the
   year before each. Everything used in training is older than every test deal.
3. **Three candidate labels were examined before one was used.**

   | Candidate | What the data showed | Verdict |
   | --- | --- | --- |
   | `kazna_payment_status` ("Paid / Not paid") | In a sample of 1,213 deals over five years it matched the treasury-registration code one to one, did not depend on the age of the deal, and could read "Paid" in the second the deal was signed | It records paperwork, not payment. Rejected |
   | Registry of dishonest suppliers | Court-confirmed and exactly on topic, but 60 companies, the earliest from September 2025 | Too few to learn from |
   | Tax-risk list | 9,536 companies with dates; 1,320 of the 1,321 flags of the second wave were set by one batch job within an hour, so the date does not depend on what the company was doing | **Used** |
4. **The database enforces uniqueness.** The double-financing guard is a unique index on a normalised
   contract fingerprint, not an `if` in application code.
5. **The model does not have the last word.** It knows about tax risk only, and new companies are almost never on that
   list. So the supplier's record decides separately: no contract in the last year means a person decides, and an advance
   is never larger than the largest contract the supplier won in that year. Added after the demo offered its best
   terms to a company with no history.
6. **Python and PostgreSQL only.** No queue or extra store until a measurement asks for one.

## Limits

- A tax-risk flag is **not** a default and not a finding of wrongdoing. It is a public signal a lender would not ignore.
- How the list was compiled is not documented on the portal. Flags of the first wave may partly follow a company's
  activity on the platform.
- The list has only companies, so sole proprietors are outside the model and need a manual decision.
- Only winners of completed auctions are public. The model never sees companies that lost.
- Pricing parameters (expected loss after a flag, cost of capital) are assumptions, kept in one place (`Terms`) and
  fixed before the test results were seen.

Results and known weaknesses are in the [model card](model-card.md).
