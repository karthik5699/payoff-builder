"""Configuration models and JSON loader for Payoff Builder.

All exchange contract parameters (lot_size, strike_step, tick_size) and charge
assumptions are loaded from configuration with explicit as-of dates and never
hardcoded in source logic.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
import json
import math
from pathlib import Path
from typing import Any, Literal


DrawMode = Literal["net_pnl", "gross_payoff"]
ExerciseStyle = Literal["european"]


def _parse_iso_date(value: str | date, field_name: str) -> date:
    if isinstance(value, date):
        return value
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be an ISO YYYY-MM-DD date string.")
    try:
        return date.fromisoformat(value.strip())
    except ValueError as exc:
        raise ValueError(
            f"{field_name} must be a valid ISO YYYY-MM-DD date, got {value!r}."
        ) from exc


def _require_positive_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer, got {value!r}.")
    return value


def _require_positive_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a positive number, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{field_name} must be finite and > 0, got {value!r}.")
    return fval


def _require_non_negative_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a non-negative number, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{field_name} must be finite and >= 0, got {value!r}.")
    return fval


def _require_non_negative_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer, got {value!r}.")
    return value


@dataclass(frozen=True)
class ContractConfig:
    """Exchange contract parameters with an explicit validity (as-of) date."""

    symbol: str
    display_name: str
    exchange: str
    currency: str
    exercise_style: ExerciseStyle
    lot_size: int
    strike_step: float
    tick_size: float
    as_of_date: date
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.symbol or not self.symbol.strip():
            raise ValueError("contract.symbol must be a non-empty string.")
        if not self.display_name or not self.display_name.strip():
            raise ValueError("contract.display_name must be a non-empty string.")
        if not self.exchange or not self.exchange.strip():
            raise ValueError("contract.exchange must be a non-empty string.")
        if not self.currency or not self.currency.strip():
            raise ValueError("contract.currency must be a non-empty string.")
        if self.exercise_style != "european":
            raise ValueError(
                f"Only 'european' exercise_style is supported, got {self.exercise_style!r}."
            )
        _require_positive_int(self.lot_size, "contract.lot_size")
        object.__setattr__(
            self, "strike_step", _require_positive_float(self.strike_step, "contract.strike_step")
        )
        object.__setattr__(
            self, "tick_size", _require_positive_float(self.tick_size, "contract.tick_size")
        )
        object.__setattr__(
            self, "as_of_date", _parse_iso_date(self.as_of_date, "contract.as_of_date")
        )

    def with_overrides(
        self,
        *,
        lot_size: int | None = None,
        strike_step: float | None = None,
        tick_size: float | None = None,
        as_of_date: date | str | None = None,
        notes: str | None = None,
    ) -> ContractConfig:
        """Return a validated copy with user-supplied overrides."""
        updates: dict[str, Any] = {}
        if lot_size is not None:
            updates["lot_size"] = lot_size
        if strike_step is not None:
            updates["strike_step"] = strike_step
        if tick_size is not None:
            updates["tick_size"] = tick_size
        if as_of_date is not None:
            updates["as_of_date"] = _parse_iso_date(as_of_date, "as_of_date")
        if notes is not None:
            updates["notes"] = notes
        return replace(self, **updates)


@dataclass(frozen=True)
class ChargesConfig:
    """Configurable transaction cost model (brokerage, exchange fees, taxes)."""

    as_of_date: date
    brokerage_per_leg_flat: float = 0.0
    option_buy_turnover_rate: float = 0.0
    option_sell_turnover_rate: float = 0.0
    linear_buy_turnover_rate: float = 0.0
    linear_sell_turnover_rate: float = 0.0
    gst_rate_on_brokerage: float = 0.0
    notes: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "as_of_date", _parse_iso_date(self.as_of_date, "charges.as_of_date")
        )
        for field_name in (
            "brokerage_per_leg_flat",
            "option_buy_turnover_rate",
            "option_sell_turnover_rate",
            "linear_buy_turnover_rate",
            "linear_sell_turnover_rate",
            "gst_rate_on_brokerage",
        ):
            val = getattr(self, field_name)
            object.__setattr__(
                self, field_name, _require_non_negative_float(val, f"charges.{field_name}")
            )

    @classmethod
    def zero(cls, as_of_date: date | str = date(2026, 11, 30)) -> ChargesConfig:
        """Return a zero-charges configuration (useful for theoretical verification)."""
        return cls(
            as_of_date=_parse_iso_date(as_of_date, "as_of_date"),
            notes="Zero charges (theoretical P&L without transaction costs).",
        )


@dataclass(frozen=True)
class LiquidityFilterConfig:
    """Optional liquidity constraints for filtering listed option quotes."""

    min_open_interest: int = 0
    max_spread_pct: float | None = None
    max_spread_abs: float | None = None

    def __post_init__(self) -> None:
        _require_non_negative_int(self.min_open_interest, "liquidity_filters.min_open_interest")
        if self.max_spread_pct is not None:
            object.__setattr__(
                self,
                "max_spread_pct",
                _require_non_negative_float(self.max_spread_pct, "liquidity_filters.max_spread_pct"),
            )
        if self.max_spread_abs is not None:
            object.__setattr__(
                self,
                "max_spread_abs",
                _require_non_negative_float(self.max_spread_abs, "liquidity_filters.max_spread_abs"),
            )


@dataclass(frozen=True)
class SyntheticChainConfig:
    """Parameters for generating a synthetic Black-Scholes option chain."""

    spot: float
    risk_free_rate: float
    dividend_yield: float
    days_to_expiry: int
    base_iv: float
    skew_per_10pct_otm: float = 0.0
    smile_curvature: float = 0.0
    window_pct: float = 0.12
    base_spread_pct: float = 0.008
    min_spread_ticks: int = 1
    futures_spread_ticks: int = 40

    def __post_init__(self) -> None:
        object.__setattr__(self, "spot", _require_positive_float(self.spot, "synthetic_chain.spot"))
        for fname in ("risk_free_rate", "dividend_yield", "skew_per_10pct_otm", "smile_curvature"):
            val = getattr(self, fname)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"synthetic_chain.{fname} must be a finite number, got {val!r}.")
            object.__setattr__(self, fname, float(val))
        _require_non_negative_int(self.days_to_expiry, "synthetic_chain.days_to_expiry")
        object.__setattr__(self, "base_iv", _require_positive_float(self.base_iv, "synthetic_chain.base_iv"))
        object.__setattr__(
            self, "window_pct", _require_positive_float(self.window_pct, "synthetic_chain.window_pct")
        )
        object.__setattr__(
            self,
            "base_spread_pct",
            _require_non_negative_float(self.base_spread_pct, "synthetic_chain.base_spread_pct"),
        )
        _require_non_negative_int(self.min_spread_ticks, "synthetic_chain.min_spread_ticks")
        _require_non_negative_int(self.futures_spread_ticks, "synthetic_chain.futures_spread_ticks")


@dataclass(frozen=True)
class ProposedDefaultsConfig:
    """Proposed MVP defaults (explicitly separated from stated user requirements)."""

    status: str
    draw_mode: DrawMode
    max_legs: int
    allow_short_options: bool
    allow_linear_leg: bool
    window_pct_around_spot: float
    liquidity_filters: LiquidityFilterConfig
    charges: ChargesConfig
    synthetic_chain: SyntheticChainConfig
    notes: str = ""

    def __post_init__(self) -> None:
        if self.draw_mode not in ("net_pnl", "gross_payoff"):
            raise ValueError(f"draw_mode must be 'net_pnl' or 'gross_payoff', got {self.draw_mode!r}.")
        _require_positive_int(self.max_legs, "proposed_defaults.max_legs")
        object.__setattr__(
            self,
            "window_pct_around_spot",
            _require_positive_float(self.window_pct_around_spot, "proposed_defaults.window_pct_around_spot"),
        )


@dataclass(frozen=True)
class AppConfig:
    """Top-level configuration container loaded from JSON."""

    schema_version: str
    contract: ContractConfig
    proposed_defaults: ProposedDefaultsConfig


def default_nifty50_config_path() -> Path:
    """Return path to the bundled NIFTY 50 config JSON."""
    return Path(__file__).resolve().parents[2] / "config" / "nifty50.json"


def load_app_config(path: str | Path) -> AppConfig:
    """Load and validate an AppConfig from a JSON file."""
    config_path = Path(path)
    raw = json.loads(config_path.read_text(encoding="utf-8"))

    contract_raw = raw["contract"]
    contract = ContractConfig(
        symbol=contract_raw["symbol"],
        display_name=contract_raw["display_name"],
        exchange=contract_raw["exchange"],
        currency=contract_raw["currency"],
        exercise_style=contract_raw["exercise_style"],
        lot_size=contract_raw["lot_size"],
        strike_step=contract_raw["strike_step"],
        tick_size=contract_raw["tick_size"],
        as_of_date=_parse_iso_date(contract_raw["as_of_date"], "contract.as_of_date"),
        notes=contract_raw.get("notes", ""),
    )

    pd_raw = raw["proposed_defaults"]
    lf_raw = pd_raw.get("liquidity_filters", {})
    liquidity_filters = LiquidityFilterConfig(
        min_open_interest=lf_raw.get("min_open_interest", 0),
        max_spread_pct=lf_raw.get("max_spread_pct"),
        max_spread_abs=lf_raw.get("max_spread_abs"),
    )

    ch_raw = pd_raw["charges"]
    charges = ChargesConfig(
        as_of_date=_parse_iso_date(ch_raw["as_of_date"], "charges.as_of_date"),
        brokerage_per_leg_flat=ch_raw.get("brokerage_per_leg_flat", 0.0),
        option_buy_turnover_rate=ch_raw.get("option_buy_turnover_rate", 0.0),
        option_sell_turnover_rate=ch_raw.get("option_sell_turnover_rate", 0.0),
        linear_buy_turnover_rate=ch_raw.get("linear_buy_turnover_rate", 0.0),
        linear_sell_turnover_rate=ch_raw.get("linear_sell_turnover_rate", 0.0),
        gst_rate_on_brokerage=ch_raw.get("gst_rate_on_brokerage", 0.0),
        notes=ch_raw.get("notes", ""),
    )

    sc_raw = pd_raw["synthetic_chain"]
    synthetic_chain = SyntheticChainConfig(
        spot=sc_raw["spot"],
        risk_free_rate=sc_raw["risk_free_rate"],
        dividend_yield=sc_raw["dividend_yield"],
        days_to_expiry=sc_raw["days_to_expiry"],
        base_iv=sc_raw["base_iv"],
        skew_per_10pct_otm=sc_raw.get("skew_per_10pct_otm", 0.0),
        smile_curvature=sc_raw.get("smile_curvature", 0.0),
        window_pct=sc_raw.get("window_pct", 0.12),
        base_spread_pct=sc_raw.get("base_spread_pct", 0.008),
        min_spread_ticks=sc_raw.get("min_spread_ticks", 1),
        futures_spread_ticks=sc_raw.get("futures_spread_ticks", 40),
    )

    proposed_defaults = ProposedDefaultsConfig(
        status=pd_raw.get("status", "proposed_not_user_approved"),
        draw_mode=pd_raw["draw_mode"],
        max_legs=pd_raw["max_legs"],
        allow_short_options=bool(pd_raw["allow_short_options"]),
        allow_linear_leg=bool(pd_raw["allow_linear_leg"]),
        window_pct_around_spot=pd_raw["window_pct_around_spot"],
        liquidity_filters=liquidity_filters,
        charges=charges,
        synthetic_chain=synthetic_chain,
        notes=pd_raw.get("notes", ""),
    )

    return AppConfig(
        schema_version=str(raw.get("schema_version", "1.0")),
        contract=contract,
        proposed_defaults=proposed_defaults,
    )
