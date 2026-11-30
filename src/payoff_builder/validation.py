"""Input validation and liquidity filtering for option chains and drawn curves."""

from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import median

from payoff_builder.config import LiquidityFilterConfig
from payoff_builder.models import OptionChain, OptionQuote, OptionType, TargetCurve


class ValidationError(ValueError):
    """Raised when option chain or target curve validation fails."""

    def __init__(self, issues: list[str] | tuple[str, ...]) -> None:
        self.issues: tuple[str, ...] = tuple(issues)
        message = "Validation failed:\n- " + "\n- ".join(self.issues)
        super().__init__(message)


@dataclass(frozen=True)
class ValidationReport:
    """Structured validation outcome separating hard errors from advisory warnings."""

    errors: tuple[str, ...]
    warnings: tuple[str, ...]

    @property
    def is_valid(self) -> bool:
        return len(self.errors) == 0


def _is_multiple_of(value: float, step: float, tol: float = 1e-6) -> bool:
    if step <= 0:
        return False
    ratio = value / step
    return abs(ratio - round(ratio)) <= tol


def inspect_option_chain(
    chain: OptionChain,
    *,
    strict_strike_step: bool = False,
    strict_tick_size: bool = False,
) -> ValidationReport:
    """Inspect an OptionChain and return all hard errors and non-fatal warnings."""
    errors: list[str] = []
    warnings: list[str] = []

    if not math.isfinite(chain.spot) or chain.spot <= 0.0:
        errors.append(f"spot must be finite and > 0, got {chain.spot!r}.")
    if not math.isfinite(chain.forward) or chain.forward <= 0.0:
        errors.append(f"forward must be finite and > 0, got {chain.forward!r}.")
    if not math.isfinite(chain.futures_bid) or chain.futures_bid < 0.0:
        errors.append(f"futures_bid must be finite and >= 0, got {chain.futures_bid!r}.")
    if not math.isfinite(chain.futures_ask) or chain.futures_ask < 0.0:
        errors.append(f"futures_ask must be finite and >= 0, got {chain.futures_ask!r}.")
    if (
        math.isfinite(chain.futures_bid)
        and math.isfinite(chain.futures_ask)
        and chain.futures_bid > chain.futures_ask
    ):
        errors.append(
            f"futures_bid ({chain.futures_bid}) exceeds futures_ask ({chain.futures_ask})."
        )

    if chain.expiry_date < chain.as_of_date:
        errors.append(
            f"expiry_date ({chain.expiry_date.isoformat()}) precedes as_of_date "
            f"({chain.as_of_date.isoformat()})."
        )

    if not chain.quotes:
        errors.append("Option chain contains no strike quotes.")
        return ValidationReport(errors=tuple(errors), warnings=tuple(warnings))

    prev_strike: float | None = None
    step = chain.contract.strike_step
    tick = chain.contract.tick_size

    for idx, q in enumerate(chain.quotes):
        if not math.isfinite(q.strike) or q.strike <= 0.0:
            errors.append(f"Row {idx}: strike must be finite and > 0, got {q.strike!r}.")
            continue

        if prev_strike is not None:
            if q.strike < prev_strike:
                errors.append(
                    f"Row {idx}: strikes are unsorted ({q.strike} after {prev_strike})."
                )
            elif q.strike == prev_strike:
                errors.append(f"Row {idx}: duplicate strike {q.strike}.")
        prev_strike = q.strike

        if not _is_multiple_of(q.strike, step):
            msg = f"Strike {q.strike} is not aligned to configured strike_step ({step})."
            if strict_strike_step:
                errors.append(msg)
            else:
                warnings.append(msg)

        for opt_type, bid, ask, oi, vol in (
            ("call", q.call_bid, q.call_ask, q.call_oi, q.call_volume),
            ("put", q.put_bid, q.put_ask, q.put_oi, q.put_volume),
        ):
            if bid is None or ask is None:
                errors.append(
                    f"Strike {q.strike} {opt_type}: missing bid or ask quote "
                    f"(bid={bid!r}, ask={ask!r})."
                )
                continue

            if not math.isfinite(bid) or not math.isfinite(ask):
                errors.append(
                    f"Strike {q.strike} {opt_type}: non-finite quote (bid={bid!r}, ask={ask!r})."
                )
                continue

            if bid < 0.0 or ask < 0.0:
                errors.append(
                    f"Strike {q.strike} {opt_type}: negative price (bid={bid}, ask={ask})."
                )
                continue

            if bid > ask:
                errors.append(
                    f"Strike {q.strike} {opt_type}: bid ({bid}) is greater than ask ({ask})."
                )

            if not _is_multiple_of(bid, tick) or not _is_multiple_of(ask, tick):
                msg = (
                    f"Strike {q.strike} {opt_type}: bid/ask ({bid}/{ask}) not aligned to "
                    f"configured tick_size ({tick})."
                )
                if strict_tick_size:
                    errors.append(msg)
                else:
                    warnings.append(msg)

            if oi is not None and oi < 0:
                errors.append(f"Strike {q.strike} {opt_type}: negative open interest ({oi}).")
            if vol is not None and vol < 0:
                errors.append(f"Strike {q.strike} {opt_type}: negative volume ({vol}).")
            if oi == 0:
                warnings.append(f"Strike {q.strike} {opt_type}: zero open interest (illiquid).")
            if ask == 0.0:
                warnings.append(f"Strike {q.strike} {opt_type}: zero ask price (no valid offer).")

    return ValidationReport(errors=tuple(errors), warnings=tuple(warnings))


def validate_option_chain(
    chain: OptionChain,
    *,
    strict_strike_step: bool = False,
    strict_tick_size: bool = False,
) -> ValidationReport:
    """Validate an OptionChain; raise ValidationError if any hard errors exist."""
    report = inspect_option_chain(
        chain,
        strict_strike_step=strict_strike_step,
        strict_tick_size=strict_tick_size,
    )
    if not report.is_valid:
        raise ValidationError(report.errors)
    return report


def is_option_liquid(
    quote: OptionQuote,
    option_type: OptionType,
    filters: LiquidityFilterConfig,
) -> bool:
    """Return True if a single option side passes the user's liquidity filters."""
    bid = quote.bid(option_type)
    ask = quote.ask(option_type)
    if bid is None or ask is None:
        return False
    if not (math.isfinite(bid) and math.isfinite(ask)):
        return False
    if bid < 0.0 or ask <= 0.0 or bid > ask:
        return False

    oi = quote.open_interest(option_type)
    if filters.min_open_interest > 0:
        if oi is None or oi < filters.min_open_interest:
            return False

    spread = ask - bid
    if filters.max_spread_abs is not None and spread > filters.max_spread_abs + 1e-12:
        return False

    if filters.max_spread_pct is not None:
        spread_pct = quote.spread_pct(option_type)
        if spread_pct is None or not math.isfinite(spread_pct):
            return False
        if spread_pct > filters.max_spread_pct + 1e-12:
            return False

    return True


def filter_chain_by_liquidity(
    chain: OptionChain,
    filters: LiquidityFilterConfig,
    *,
    require_both_sides: bool = True,
) -> tuple[OptionChain, list[float]]:
    """Filter an option chain's strikes by liquidity, returning (filtered_chain, removed_strikes).

    Raises ValidationError if the chain itself is invalid or if zero strikes remain.
    """
    validate_option_chain(chain)

    kept: list[OptionQuote] = []
    removed: list[float] = []

    for quote in chain.quotes:
        call_ok = is_option_liquid(quote, "call", filters)
        put_ok = is_option_liquid(quote, "put", filters)
        passed = (call_ok and put_ok) if require_both_sides else (call_ok or put_ok)
        if passed:
            kept.append(quote)
        else:
            removed.append(quote.strike)

    if not kept:
        raise ValidationError(
            [
                "No strikes remained after applying liquidity filters "
                f"(min_open_interest={filters.min_open_interest}, "
                f"max_spread_pct={filters.max_spread_pct}, "
                f"max_spread_abs={filters.max_spread_abs})."
            ]
        )

    filtered = OptionChain(
        contract=chain.contract,
        spot=chain.spot,
        forward=chain.forward,
        futures_bid=chain.futures_bid,
        futures_ask=chain.futures_ask,
        expiry_date=chain.expiry_date,
        as_of_date=chain.as_of_date,
        quotes=tuple(kept),
        is_synthetic=chain.is_synthetic,
        source_note=chain.source_note,
    )
    return filtered, removed


def inspect_target_curve(
    curve: TargetCurve,
    *,
    max_gap_ratio: float = 5.0,
    min_step: float = 1e-6,
    max_jump_slope: float | None = None,
) -> ValidationReport:
    """Inspect a user-drawn target curve for ordering, gaps, or vertical jumps."""
    errors: list[str] = []
    warnings: list[str] = []

    xs = curve.spot_grid
    ys = curve.target_values

    if len(xs) != len(ys):
        errors.append(
            f"spot_grid length ({len(xs)}) does not match target_values length ({len(ys)})."
        )
        return ValidationReport(errors=tuple(errors), warnings=tuple(warnings))

    if len(xs) < 2:
        errors.append("Target curve must contain at least 2 points.")
        return ValidationReport(errors=tuple(errors), warnings=tuple(warnings))

    for idx, (x, y) in enumerate(zip(xs, ys)):
        if not math.isfinite(x) or not math.isfinite(y):
            errors.append(f"Point {idx}: non-finite coordinate (S={x!r}, y={y!r}).")
        elif x < 0.0:
            errors.append(f"Point {idx}: spot level S must be >= 0, got {x}.")

    if errors:
        return ValidationReport(errors=tuple(errors), warnings=tuple(warnings))

    diffs: list[float] = []
    for idx in range(len(xs) - 1):
        dx = xs[idx + 1] - xs[idx]
        dy = ys[idx + 1] - ys[idx]
        if dx < 0.0:
            errors.append(
                f"Points {idx}->{idx + 1}: spot_grid is unsorted ({xs[idx + 1]} < {xs[idx]})."
            )
        elif dx == 0.0:
            if abs(dy) > 1e-9:
                errors.append(
                    f"Points {idx}->{idx + 1}: vertical jump at S={xs[idx]} "
                    f"(target jumps from {ys[idx]} to {ys[idx + 1]})."
                )
            else:
                errors.append(f"Points {idx}->{idx + 1}: duplicate spot coordinate S={xs[idx]}.")
        else:
            if dx < min_step and abs(dy) > 1e-6:
                errors.append(
                    f"Points {idx}->{idx + 1}: near-vertical jump between S={xs[idx]} "
                    f"and S={xs[idx + 1]} (dy={dy})."
                )
            if max_jump_slope is not None and abs(dy / dx) > max_jump_slope:
                errors.append(
                    f"Points {idx}->{idx + 1}: vertical jump / slope ({dy / dx:.2f}) exceeds "
                    f"allowed limit ({max_jump_slope})."
                )
            diffs.append(dx)

    if not errors and len(diffs) >= 2:
        med_dx = median(diffs)
        if med_dx > 0.0:
            for idx, dx in enumerate(diffs):
                if dx > max_gap_ratio * med_dx:
                    errors.append(
                        f"Points {idx}->{idx + 1}: gap in drawn curve between S={xs[idx]} "
                        f"and S={xs[idx + 1]} (dx={dx:.4g} > {max_gap_ratio}x median step {med_dx:.4g})."
                    )

    return ValidationReport(errors=tuple(errors), warnings=tuple(warnings))


def validate_target_curve(
    curve: TargetCurve,
    *,
    max_gap_ratio: float = 5.0,
    min_step: float = 1e-6,
    max_jump_slope: float | None = None,
) -> ValidationReport:
    """Validate a user-drawn target curve; raise ValidationError on invalid geometry."""
    report = inspect_target_curve(
        curve,
        max_gap_ratio=max_gap_ratio,
        min_step=min_step,
        max_jump_slope=max_jump_slope,
    )
    if not report.is_valid:
        raise ValidationError(report.errors)
    return report
