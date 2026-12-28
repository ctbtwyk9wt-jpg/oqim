"""From a probability to an offer. Every assumption about money is in ``Terms``."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Terms:
    """Illustrative numbers, not market data. A real lender replaces them with its own.

    A tax-risk flag is not a default. ``loss_given_flag`` assumes that about one flagged supplier in
    four goes on to fail and that a failure costs a little over half of the advance.
    """

    fee: float = 0.04  # share of the advance, for the whole term
    funding_cost: float = 0.18  # per year
    term_days: int = 60
    loss_given_flag: float = 0.15  # expected share of the advance lost if the supplier is flagged
    advance_rates: tuple[float, ...] = (0.7, 0.5, 0.3)  # of the contract value, for grades A, B, C

    @property
    def carry(self) -> float:
        return self.funding_cost * self.term_days / 365

    @property
    def break_even(self) -> float:
        """The flag probability at which an advance earns exactly nothing."""
        return (self.fee - self.carry) / (self.fee + self.loss_given_flag)


@dataclass(frozen=True)
class Offer:
    approved: bool
    grade: str
    probability: float
    advance: int  # tiyin
    fee: int  # tiyin
    expected_profit: int  # tiyin


def expected_profit(p: float, advance: float, terms: Terms) -> float:
    return advance * ((1 - p) * terms.fee - p * terms.loss_given_flag - terms.carry)


def make_offer(p: float, contract_amount: int, terms: Terms | None = None) -> Offer:
    """Grades A, B, C split the profitable range into thirds. Above break-even the answer is no."""
    terms = terms or Terms()
    if not 0 <= p <= 1 or contract_amount <= 0:
        raise ValueError("p must be a probability and the contract amount positive")
    if p >= terms.break_even:
        return Offer(False, "D", p, 0, 0, 0)
    tier = min(int(3 * p / terms.break_even), 2)
    advance = int(contract_amount * terms.advance_rates[tier])
    return Offer(True, "ABC"[tier], p, advance, round(advance * terms.fee), round(expected_profit(p, advance, terms)))
