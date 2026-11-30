"""Core domain models for option chains, positions, and payoff analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
import math
from typing import Literal

from payoff_builder.config import ChargesConfig, ContractConfig, DrawMode

OptionType = Literal["call", "put"]
QuoteSide = Literal["ask", "bid"]

ANALYSIS_DISCLAIMER = (
    "Analysis only — not investment advice, not an executable order, "
    "and not a claim of positive expected value."
)


def _require_nonzero_int_lots(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value == 0:
        raise ValueError(
            f"{field_name} must be a non-zero integer lot count (no fractional lots), got {value!r}."
        )
    return value


def _require_finite_number(value: float, field_name: str, *, allow_zero: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{field_name} must be finite, got {value!r}.")
    if allow_zero and fval < 0.0:
        raise ValueError(f"{field_name} must be >= 0, got {value!r}.")
    if not allow_zero and fval <= 0.0:
        raise ValueError(f"{field_name} must be > 0, got {value!r}.")
    return fval


@dataclass(frozen=True)
class OptionQuote:
    """Bid/ask quotes and optional liquidity metrics for one strike."""

    strike: float
    call_bid: float | None
    call_ask: float | None
    put_bid: float | None
    put_ask: float | None
    call_oi: int | None = None
    call_volume: int | None = None
    put_oi: int | None = None
    put_volume: int | None = None

    def bid(self, option_type: OptionType) -> float | None:
        return self.call_bid if option_type == "call" else self.put_bid

    def ask(self, option_type: OptionType) -> float | None:
        return self.call_ask if option_type == "call" else self.put_ask

    def open_interest(self, option_type: OptionType) -> int | None:
        return self.call_oi if option_type == "call" else self.put_oi

    def volume(self, option_type: OptionType) -> int | None:
        return self.call_volume if option_type == "call" else self.put_volume

    def mid(self, option_type: OptionType) -> float | None:
        b = self.bid(option_type)
        a = self.ask(option_type)
        if b is None or a is None:
            return None
        return 0.5 * (b + a)

    def spread(self, option_type: OptionType) -> float | None:
        b = self.bid(option_type)
        a = self.ask(option_type)
        if b is None or a is None:
            return None
        return a - b

    def spread_pct(self, option_type: OptionType) -> float | None:
        m = self.mid(option_type)
        sp = self.spread(option_type)
        if m is None or sp is None:
            return None
        if m <= 0.0:
            return math.inf
        return sp / m


@dataclass(frozen=True)
class OptionChain:
    """Single-underlying, single-expiry option chain snapshot."""

    contract: ContractConfig
    spot: float
    forward: float
    futures_bid: float
    futures_ask: float
    expiry_date: date
    as_of_date: date
    quotes: tuple[OptionQuote, ...]
    is_synthetic: bool = False
    source_note: str = ""

    @property
    def strikes(self) -> tuple[float, ...]:
        return tuple(q.strike for q in self.quotes)

    def quote_for_strike(self, strike: float, tol: float = 1e-6) -> OptionQuote:
        """Return the listed OptionQuote matching `strike` or raise KeyError."""
        for quote in self.quotes:
            if abs(quote.strike - strike) <= tol:
                return quote
        raise KeyError(
            f"Strike {strike} is not listed in the option chain for "
            f"{self.contract.symbol} expiry {self.expiry_date.isoformat()}."
        )


@dataclass(frozen=True)
class OptionLeg:
    """Unpriced integer-lot European option leg (+ buy, - sell)."""

    option_type: OptionType
    strike: float
    quantity: int

    def __post_init__(self) -> None:
        if self.option_type not in ("call", "put"):
            raise ValueError(f"option_type must be 'call' or 'put', got {self.option_type!r}.")
        object.__setattr__(
            self, "strike", _require_finite_number(self.strike, "strike", allow_zero=False)
        )
        _require_nonzero_int_lots(self.quantity, "quantity")


@dataclass(frozen=True)
class LinearLeg:
    """Unpriced integer-lot linear (futures/forward) leg (+ buy, - sell)."""

    quantity: int
    label: str = "LINEAR"

    def __post_init__(self) -> None:
        _require_nonzero_int_lots(self.quantity, "quantity")


@dataclass(frozen=True)
class PricedOptionLeg:
    """Integer-lot European option leg priced at ask (buys) or bid (sells)."""

    option_type: OptionType
    strike: float
    quantity: int
    entry_price: float
    quote_side: QuoteSide | None = None

    def __post_init__(self) -> None:
        if self.option_type not in ("call", "put"):
            raise ValueError(f"option_type must be 'call' or 'put', got {self.option_type!r}.")
        object.__setattr__(
            self, "strike", _require_finite_number(self.strike, "strike", allow_zero=False)
        )
        _require_nonzero_int_lots(self.quantity, "quantity")
        object.__setattr__(
            self, "entry_price", _require_finite_number(self.entry_price, "entry_price", allow_zero=True)
        )
        expected_side: QuoteSide = "ask" if self.quantity > 0 else "bid"
        if self.quote_side is None:
            object.__setattr__(self, "quote_side", expected_side)
        elif self.quote_side != expected_side:
            raise ValueError(
                f"Option leg with quantity={self.quantity} must use quote_side={expected_side!r}, "
                f"got {self.quote_side!r}."
            )


@dataclass(frozen=True)
class PricedLinearLeg:
    """Integer-lot futures/forward leg priced at ask (buys) or bid (sells)."""

    quantity: int
    entry_price: float
    quote_side: QuoteSide | None = None
    label: str = "LINEAR"

    def __post_init__(self) -> None:
        _require_nonzero_int_lots(self.quantity, "quantity")
        object.__setattr__(
            self, "entry_price", _require_finite_number(self.entry_price, "entry_price", allow_zero=False)
        )
        expected_side: QuoteSide = "ask" if self.quantity > 0 else "bid"
        if self.quote_side is None:
            object.__setattr__(self, "quote_side", expected_side)
        elif self.quote_side != expected_side:
            raise ValueError(
                f"Linear leg with quantity={self.quantity} must use quote_side={expected_side!r}, "
                f"got {self.quote_side!r}."
            )


@dataclass(frozen=True)
class PricedBasket:
    """Priced multi-leg position basket for a single underlying and expiry."""

    contract: ContractConfig
    option_legs: tuple[PricedOptionLeg, ...] = ()
    linear_legs: tuple[PricedLinearLeg, ...] = ()
    charges: ChargesConfig = field(default_factory=ChargesConfig.zero)
    cash_offset: float = 0.0
    cash_discount_factor: float = 1.0

    def __post_init__(self) -> None:
        if isinstance(self.cash_offset, bool) or not isinstance(self.cash_offset, (int, float)):
            raise ValueError(f"cash_offset must be a finite number, got {self.cash_offset!r}.")
        if not math.isfinite(float(self.cash_offset)):
            raise ValueError(f"cash_offset must be finite, got {self.cash_offset!r}.")
        object.__setattr__(self, "cash_offset", float(self.cash_offset))
        object.__setattr__(
            self,
            "cash_discount_factor",
            _require_finite_number(self.cash_discount_factor, "cash_discount_factor", allow_zero=False),
        )

    @property
    def lot_size(self) -> int:
        return self.contract.lot_size

    @property
    def leg_count(self) -> int:
        return len(self.option_legs) + len(self.linear_legs)

    @property
    def has_short_options(self) -> bool:
        return any(leg.quantity < 0 for leg in self.option_legs)

    @property
    def has_linear_legs(self) -> bool:
        return len(self.linear_legs) > 0

    @property
    def requires_margin(self) -> bool:
        return self.has_short_options or self.has_linear_legs


@dataclass(frozen=True)
class CostBreakdown:
    """Explicit entry cost breakdown in contract currency."""

    option_premium_net: float  # + net debit paid, - net credit received
    cash_offset_cost: float  # cash_offset * cash_discount_factor
    estimated_charges: float  # always >= 0
    total_entry_cost: float  # option_premium_net + cash_offset_cost + estimated_charges
    per_leg_charges: tuple[float, ...]


@dataclass(frozen=True)
class KinkPoint:
    """Exact slope-change vertex on the piecewise-linear expiry payoff."""

    strike: float
    gross_payoff: float
    net_pnl: float
    slope_left: float  # d(netPnL)/dS just below strike (currency per 1 index point)
    slope_right: float  # d(netPnL)/dS just above strike (currency per 1 index point)
    slope_change: float  # slope_right - slope_left


@dataclass(frozen=True)
class TailAnalysis:
    """Analytical tail behavior on S in [0, +inf), independent of drawn grid."""

    left_tail_slope: float  # slope for 0 <= S < min_strike (or all S if no options)
    right_tail_slope: float  # slope for S > max_strike (or all S if no options)
    gross_payoff_at_zero: float
    net_pnl_at_zero: float
    left_tail_adverse: bool  # True when left_tail_slope > 0 (losses grow as S -> 0)
    right_tail_unbounded_loss: bool  # True when right_tail_slope < 0 (loss -> inf as S -> +inf)
    right_tail_unbounded_profit: bool  # True when right_tail_slope > 0
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class WindowSummary:
    """Summary of P&L inside a user-selected display/drawing window [s_min, s_max]."""

    s_min: float
    s_max: float
    window_min_net_pnl: float
    window_max_net_pnl: float
    global_loss_exceeds_window: bool
    note: str


@dataclass(frozen=True)
class GridEvaluation:
    """Evaluated gross payoff and net P&L arrays over a spot grid."""

    spot_grid: tuple[float, ...]
    gross_payoff: tuple[float, ...]
    net_pnl: tuple[float, ...]


@dataclass(frozen=True)
class BasketAnalysis:
    """Complete analytical expiry evaluation of a PricedBasket."""

    basket: PricedBasket
    cost: CostBreakdown
    kinks: tuple[KinkPoint, ...]
    tails: TailAnalysis
    min_net_pnl: float  # signed worst-case P&L over S in [0, +inf); -inf if unlimited loss
    max_net_pnl: float  # signed best-case P&L over S in [0, +inf); +inf if unlimited profit
    max_loss: float  # non-negative loss magnitude = max(0.0, -min_net_pnl); +inf if unlimited
    max_profit: float  # non-negative profit magnitude = max(0.0, max_net_pnl); +inf if unlimited
    is_max_loss_unlimited: bool
    is_max_profit_unlimited: bool
    break_evens: tuple[float, ...]
    flat_zero_intervals: tuple[tuple[float, float | None], ...]
    margin_computed: bool
    margin_note: str
    disclaimer: str = ANALYSIS_DISCLAIMER
    grid_evaluation: GridEvaluation | None = None
    window_summary: WindowSummary | None = None


@dataclass(frozen=True)
class TargetCurve:
    """User-drawn target expiry curve on a spot grid."""

    spot_grid: tuple[float, ...]
    target_values: tuple[float, ...]
    mode: DrawMode = "net_pnl"
