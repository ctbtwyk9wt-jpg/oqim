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
    decision: str  # "approve", "decline" or "review"
    grade: str  # A, B, C when approved, otherwise "-"
    probability: float
    advance: int = 0  # tiyin
    fee: int = 0  # tiyin
    expected_profit: int = 0  # tiyin
    limited_by_record: bool = False

    @property
    def approved(self) -> bool:
        return self.decision == "approve"


def expected_profit(p: float, advance: float, terms: Terms) -> float:
    return advance * ((1 - p) * terms.fee - p * terms.loss_given_flag - terms.carry)


def make_offer(p: float, contract_amount: int, largest_past: int, terms: Terms | None = None) -> Offer:
    """``largest_past`` is the supplier's largest contract of the last year, 0 if there was none.

    The model only knows about tax risk, and new companies are almost never on that list. Reading this
    as "safe" would give the best terms to a company nobody has seen work. So the record decides
    separately: no contract in a year means a person decides, and an advance is never larger than the
    largest contract the supplier has already won.
    """
    terms = terms or Terms()
    if not 0 <= p <= 1 or contract_amount <= 0 or largest_past < 0:
        raise ValueError("p must be a probability and the amounts must not be negative")
    if p >= terms.break_even:
        return Offer("decline", "-", p)
    if largest_past == 0:
        return Offer("review", "-", p)
    tier = min(int(3 * p / terms.break_even), 2)
    wanted = int(contract_amount * terms.advance_rates[tier])
    advance = min(wanted, largest_past)
    fee, profit = round(advance * terms.fee), round(expected_profit(p, advance, terms))
    return Offer("approve", "ABC"[tier], p, advance, fee, profit, limited_by_record=advance < wanted)
