# Oqim: design

*Oqim* is Uzbek for "flow". Status: working prototype. No real money moves, and the bank is simulated.

## Problem

A small company wins a state contract and has to buy materials, deliver, and only then gets paid. Banks
want collateral it does not have. The contract itself is the collateral, if someone can answer three
questions quickly:

1. Is this contract real, and has it already been financed somewhere else?
2. Will this supplier deliver? The payer is the state, so the main risk is **performance**, not the payer's credit.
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
| **Performance risk on state contracts + financing engine** | Rare, noisy labels, but local, real and public | **Chosen** |

## Parts

| Part | Responsibility |
| --- | --- |
| `scripts/fetch_deals.py` | Resumable download of the public auction history |
| `oqim.data` | Clean deals; point-in-time features; label from a public registry |
| `oqim.risk` | Baselines, model, out-of-time evaluation, calibration, reason codes |
| `oqim.policy` | Turns a probability into an offer: advance rate, fee, expected profit |
| `oqim.service` | API, financing state machine, double-financing guard, demo page |
| [`oqim-ledger`](https://github.com/ctbtwyk9wt-jpg/oqim-ledger) | Double-entry money core, a separate library |

## Decisions

1. **Features only look backwards.** A feature for a deal uses deals strictly before its timestamp. A test
   deletes the future and checks that no feature changes.
2. **Time split, never random.** The same supplier appears many times; a random split leaks it.
   Deals whose outcome window has not finished are excluded, not counted as "good".
3. **`kazna_payment_status` is not a payment label.** The feed has a field that reads "Paid / Not paid".
   In a sample of 1,213 deals over five years it matched the treasury-registration code one to one and did not
   depend on the age of the deal; some deals are "paid" in the second they are signed. Training on it
   would give a model that predicts paperwork.
4. **The database enforces uniqueness.** The double-financing guard is a unique index on a normalised
   contract fingerprint, not an `if` in application code.
5. **Python and PostgreSQL only.** No queue or extra store until a measurement asks for one.

## Limits

- Being listed in a registry is a proxy for non-performance. It is neither proof nor a loan default.
- Only winners of completed auctions are public, so the model never sees companies that lost.
- Pricing parameters (loss given failure, cost of capital) are assumptions and are kept in one place.
