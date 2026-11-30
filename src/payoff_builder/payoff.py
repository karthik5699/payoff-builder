"""Stage 1 analytical expiry payoff and net P&L engine.

Key guarantees:
- All lot scaling comes strictly from `ContractConfig.lot_size` (never hardcoded).
- Buys are priced at `ask`, sells are priced at `bid`.
- Kinks, tail slopes, max loss/profit (including S=0 and S->+inf), and break-evens
  are computed analytically across S in [0, +inf), not merely sampled on a grid.
- Margin is explicitly reported as not computed.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
import math

import numpy as np

from payoff_builder.config import ChargesConfig, ContractConfig, LiquidityFilterConfig
from payoff_builder.models import (
    ANALYSIS_DISCLAIMER,
    BasketAnalysis,
    CostBreakdown,
    GridEvaluation,
    KinkPoint,
    LinearLeg,
    OptionChain,
    OptionLeg,
    PricedBasket,
    PricedLinearLeg,
    PricedOptionLeg,
    TailAnalysis,
    WindowSummary,
)
from payoff_builder.validation import (
    ValidationError,
    is_option_liquid,
    validate_option_chain,
)

_ZERO_TOL = 1e-7
_BE_MERGE_TOL = 1e-6


def price_basket_from_chain(
    chain: OptionChain,
    *,
    option_legs: Sequence[OptionLeg] = (),
    linear_legs: Sequence[LinearLeg] = (),
    charges: ChargesConfig | None = None,
    cash_offset: float = 0.0,
    cash_discount_factor: float = 1.0,
    contract: ContractConfig | None = None,
    liquidity_filters: LiquidityFilterConfig | None = None,
) -> PricedBasket:
    """Price unpriced option and linear legs from an OptionChain using ask for buys, bid for sells."""
    validate_option_chain(chain)
    resolved_contract = contract or chain.contract
    resolved_charges = charges if charges is not None else ChargesConfig.zero(chain.as_of_date)

    priced_options: list[PricedOptionLeg] = []
    for leg in option_legs:
        quote = chain.quote_for_strike(leg.strike)
        if liquidity_filters is not None and not is_option_liquid(
            quote, leg.option_type, liquidity_filters
        ):
            raise ValidationError(
                [
                    f"Leg {leg.option_type} strike {leg.strike} failed liquidity filters "
                    f"(oi={quote.open_interest(leg.option_type)}, "
                    f"spread={quote.spread(leg.option_type)})."
                ]
            )
        if leg.quantity > 0:
            price = quote.ask(leg.option_type)
            side = "ask"
        else:
            price = quote.bid(leg.option_type)
            side = "bid"
        if price is None:
            raise ValidationError(
                [f"Missing {side} quote for {leg.option_type} at strike {leg.strike}."]
            )
        priced_options.append(
            PricedOptionLeg(
                option_type=leg.option_type,
                strike=quote.strike,
                quantity=leg.quantity,
                entry_price=price,
                quote_side=side,
            )
        )

    priced_linear: list[PricedLinearLeg] = []
    for leg in linear_legs:
        if leg.quantity > 0:
            price = chain.futures_ask
            side = "ask"
        else:
            price = chain.futures_bid
            side = "bid"
        priced_linear.append(
            PricedLinearLeg(
                quantity=leg.quantity,
                entry_price=price,
                quote_side=side,
                label=leg.label,
            )
        )

    return PricedBasket(
        contract=resolved_contract,
        option_legs=tuple(priced_options),
        linear_legs=tuple(priced_linear),
        charges=resolved_charges,
        cash_offset=cash_offset,
        cash_discount_factor=cash_discount_factor,
    )


def compute_cost_breakdown(basket: PricedBasket) -> CostBreakdown:
    """Compute entry cost breakdown: option premium (ask/bid), explicit cash offset, and charges."""
    lot = basket.contract.lot_size
    ch = basket.charges

    option_premium_net = 0.0
    per_leg_charges: list[float] = []
    brokerage_with_gst = ch.brokerage_per_leg_flat * (1.0 + ch.gst_rate_on_brokerage)

    for leg in basket.option_legs:
        option_premium_net += lot * leg.quantity * leg.entry_price
        turnover = abs(leg.quantity) * lot * leg.entry_price
        rate = ch.option_buy_turnover_rate if leg.quantity > 0 else ch.option_sell_turnover_rate
        per_leg_charges.append(brokerage_with_gst + turnover * rate)

    for leg in basket.linear_legs:
        notional_turnover = abs(leg.quantity) * lot * leg.entry_price
        rate = ch.linear_buy_turnover_rate if leg.quantity > 0 else ch.linear_sell_turnover_rate
        per_leg_charges.append(brokerage_with_gst + notional_turnover * rate)

    cash_offset_cost = basket.cash_offset * basket.cash_discount_factor
    estimated_charges = sum(per_leg_charges)
    total_entry_cost = option_premium_net + cash_offset_cost + estimated_charges

    return CostBreakdown(
        option_premium_net=option_premium_net,
        cash_offset_cost=cash_offset_cost,
        estimated_charges=estimated_charges,
        total_entry_cost=total_entry_cost,
        per_leg_charges=tuple(per_leg_charges),
    )


def leg_expiry_payoff(
    leg: PricedOptionLeg | PricedLinearLeg,
    spot: float,
    lot_size: int,
) -> float:
    """Expiry payoff of a single priced leg at underlying level `spot` (>= 0)."""
    if not math.isfinite(spot) or spot < 0.0:
        raise ValueError(f"spot must be finite and >= 0, got {spot!r}.")
    if isinstance(leg, PricedOptionLeg):
        if leg.option_type == "call":
            intrinsic = max(spot - leg.strike, 0.0)
        else:
            intrinsic = max(leg.strike - spot, 0.0)
        return float(lot_size * leg.quantity) * intrinsic
    return float(lot_size * leg.quantity) * (spot - leg.entry_price)


def evaluate_gross_payoff_scalar(basket: PricedBasket, spot: float) -> float:
    """Gross expiry payoff of the basket at a single underlying level `spot`."""
    if not math.isfinite(spot) or spot < 0.0:
        raise ValueError(f"spot must be finite and >= 0, got {spot!r}.")
    lot = basket.contract.lot_size
    total = basket.cash_offset
    for leg in basket.option_legs:
        total += leg_expiry_payoff(leg, spot, lot)
    for leg in basket.linear_legs:
        total += leg_expiry_payoff(leg, spot, lot)
    return total


def evaluate_net_pnl_scalar(
    basket: PricedBasket,
    spot: float,
    cost: CostBreakdown | None = None,
) -> float:
    """Net expiry P&L = gross_payoff(spot) - total_entry_cost."""
    resolved_cost = cost if cost is not None else compute_cost_breakdown(basket)
    return evaluate_gross_payoff_scalar(basket, spot) - resolved_cost.total_entry_cost


def evaluate_on_grid(
    basket: PricedBasket,
    spot_grid: Sequence[float] | np.ndarray,
    cost: CostBreakdown | None = None,
) -> GridEvaluation:
    """Vectorized evaluation of gross payoff and net P&L on a spot grid."""
    grid = np.asarray(spot_grid, dtype=float)
    if grid.ndim != 1 or grid.size == 0:
        raise ValueError("spot_grid must be a non-empty 1D sequence of spot values.")
    if not np.all(np.isfinite(grid)) or np.any(grid < 0.0):
        raise ValueError("All spot_grid values must be finite and >= 0.")

    resolved_cost = cost if cost is not None else compute_cost_breakdown(basket)
    lot = float(basket.contract.lot_size)

    gross = np.full(grid.shape, basket.cash_offset, dtype=float)
    for leg in basket.option_legs:
        if leg.option_type == "call":
            intrinsic = np.maximum(grid - leg.strike, 0.0)
        else:
            intrinsic = np.maximum(leg.strike - grid, 0.0)
        gross += (lot * leg.quantity) * intrinsic

    for leg in basket.linear_legs:
        gross += (lot * leg.quantity) * (grid - leg.entry_price)

    net = gross - resolved_cost.total_entry_cost
    return GridEvaluation(
        spot_grid=tuple(float(x) for x in grid),
        gross_payoff=tuple(float(v) for v in gross),
        net_pnl=tuple(float(v) for v in net),
    )


def _merge_flat_intervals(
    intervals: list[tuple[float, float | None]],
) -> tuple[tuple[float, float | None], ...]:
    if not intervals:
        return ()
    merged: list[tuple[float, float | None]] = [intervals[0]]
    for start, end in intervals[1:]:
        prev_start, prev_end = merged[-1]
        if prev_end is not None and abs(start - prev_end) <= _BE_MERGE_TOL:
            merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))
    return tuple(merged)


def _point_in_flat_interval(
    point: float,
    intervals: tuple[tuple[float, float | None], ...],
) -> bool:
    for start, end in intervals:
        if end is None:
            if point >= start - _BE_MERGE_TOL:
                return True
        elif start - _BE_MERGE_TOL <= point <= end + _BE_MERGE_TOL:
            return True
    return False


def _compute_break_evens(
    xs: list[float],
    ys: list[float],
    right_tail_lots: int,
    right_tail_slope: float,
) -> tuple[tuple[float, ...], tuple[tuple[float, float | None], ...]]:
    """Analytically find all S >= 0 where netPnL(S) == 0 across segments and right ray."""
    raw_points: list[float] = []
    raw_flat: list[tuple[float, float | None]] = []

    for i in range(len(xs) - 1):
        x0, x1 = xs[i], xs[i + 1]
        y0, y1 = ys[i], ys[i + 1]
        z0 = abs(y0) <= _ZERO_TOL
        z1 = abs(y1) <= _ZERO_TOL

        if z0 and z1:
            raw_flat.append((x0, x1))
        else:
            if z0:
                raw_points.append(x0)
            if z1:
                raw_points.append(x1)
            if (y0 < -_ZERO_TOL and y1 > _ZERO_TOL) or (y0 > _ZERO_TOL and y1 < -_ZERO_TOL):
                root = x0 - y0 * (x1 - x0) / (y1 - y0)
                raw_points.append(root)

    # Right ray [x_last, +inf)
    x_last, y_last = xs[-1], ys[-1]
    z_last = abs(y_last) <= _ZERO_TOL
    if z_last and right_tail_lots == 0:
        raw_flat.append((x_last, None))
    else:
        if z_last:
            raw_points.append(x_last)
        elif right_tail_lots != 0:
            if (y_last < -_ZERO_TOL and right_tail_slope > 0.0) or (
                y_last > _ZERO_TOL and right_tail_slope < 0.0
            ):
                root = x_last - y_last / right_tail_slope
                if root >= x_last - _BE_MERGE_TOL:
                    raw_points.append(max(x_last, root))

    flat_intervals = _merge_flat_intervals(raw_flat)

    dedup_points: list[float] = []
    for pt in sorted(raw_points):
        if _point_in_flat_interval(pt, flat_intervals):
            continue
        if not dedup_points or abs(pt - dedup_points[-1]) > _BE_MERGE_TOL:
            dedup_points.append(pt)

    return tuple(dedup_points), flat_intervals


def _build_window_summary(
    basket: PricedBasket,
    cost: CostBreakdown,
    kinks: tuple[KinkPoint, ...],
    window: tuple[float, float],
    global_min_net_pnl: float,
    is_max_loss_unlimited: bool,
) -> WindowSummary:
    s_min, s_max = window
    if not (math.isfinite(s_min) and math.isfinite(s_max)) or s_min < 0.0 or s_min >= s_max:
        raise ValueError(f"window must satisfy 0 <= s_min < s_max, got {window!r}.")

    critical_in_window = [s_min, s_max] + [
        k.strike for k in kinks if s_min < k.strike < s_max
    ]
    vals = [evaluate_net_pnl_scalar(basket, s, cost) for s in critical_in_window]
    w_min = min(vals)
    w_max = max(vals)

    global_loss_exceeds_window = is_max_loss_unlimited or (
        global_min_net_pnl < w_min - _ZERO_TOL
    )
    if is_max_loss_unlimited:
        note = (
            f"Behaviour outside [{s_min:g}, {s_max:g}] is not part of the drawing window "
            "but IS reported analytically: right tail has UNLIMITED loss as S -> +inf."
        )
    elif global_loss_exceeds_window:
        note = (
            f"Behaviour outside [{s_min:g}, {s_max:g}] is not part of the drawing window "
            f"but IS reported analytically: worst-case P&L outside the window reaches "
            f"{global_min_net_pnl:,.2f} {basket.contract.currency} "
            f"(vs {w_min:,.2f} {basket.contract.currency} inside the window)."
        )
    else:
        note = (
            f"Behaviour outside [{s_min:g}, {s_max:g}] is not part of the drawing window "
            "and has been checked analytically; no larger loss occurs outside this window."
        )

    return WindowSummary(
        s_min=s_min,
        s_max=s_max,
        window_min_net_pnl=w_min,
        window_max_net_pnl=w_max,
        global_loss_exceeds_window=global_loss_exceeds_window,
        note=note,
    )


def analyze_basket(
    basket: PricedBasket,
    *,
    spot_grid: Sequence[float] | np.ndarray | None = None,
    window: tuple[float, float] | None = None,
) -> BasketAnalysis:
    """Perform exact analytical expiry analysis of a PricedBasket on S in [0, +inf)."""
    lot = basket.contract.lot_size
    currency = basket.contract.currency
    cost = compute_cost_breakdown(basket)

    call_lots_at: dict[float, int] = defaultdict(int)
    put_lots_at: dict[float, int] = defaultdict(int)
    for leg in basket.option_legs:
        if leg.option_type == "call":
            call_lots_at[leg.strike] += leg.quantity
        else:
            put_lots_at[leg.strike] += leg.quantity

    unique_strikes = sorted(set(call_lots_at.keys()) | set(put_lots_at.keys()))
    total_call_lots = sum(call_lots_at.values())
    total_put_lots = sum(put_lots_at.values())
    total_linear_lots = sum(leg.quantity for leg in basket.linear_legs)

    left_tail_lots = total_linear_lots - total_put_lots
    right_tail_lots = total_linear_lots + total_call_lots
    left_tail_slope = float(lot * left_tail_lots)
    right_tail_slope = float(lot * right_tail_lots)

    running_lots = left_tail_lots
    kinks: list[KinkPoint] = []
    for strike in unique_strikes:
        delta_lots = call_lots_at[strike] + put_lots_at[strike]
        slope_left = float(lot * running_lots)
        slope_right = float(lot * (running_lots + delta_lots))
        slope_change = float(lot * delta_lots)
        if delta_lots != 0:
            gross = evaluate_gross_payoff_scalar(basket, strike)
            kinks.append(
                KinkPoint(
                    strike=strike,
                    gross_payoff=gross,
                    net_pnl=gross - cost.total_entry_cost,
                    slope_left=slope_left,
                    slope_right=slope_right,
                    slope_change=slope_change,
                )
            )
        running_lots += delta_lots

    assert running_lots == right_tail_lots, "Internal slope accounting mismatch."

    critical_xs = [0.0, *unique_strikes]
    critical_ys = [evaluate_net_pnl_scalar(basket, s, cost) for s in critical_xs]

    gross_at_zero = evaluate_gross_payoff_scalar(basket, 0.0)
    net_pnl_at_zero = critical_ys[0]

    left_tail_adverse = left_tail_lots > 0
    right_tail_unbounded_loss = right_tail_lots < 0
    right_tail_unbounded_profit = right_tail_lots > 0

    tail_warnings: list[str] = []
    if right_tail_unbounded_loss:
        tail_warnings.append(
            f"Unlimited loss on right tail (S -> +inf): net upside slope is "
            f"{right_tail_slope:.2f} {currency}/point ({right_tail_lots} net lots)."
        )
    if left_tail_adverse:
        ref = f"strike {unique_strikes[0]:g}" if unique_strikes else "all S"
        tail_warnings.append(
            f"Adverse left-tail slope below {ref}: P&L falls by "
            f"{left_tail_slope:.2f} {currency}/point as S drops toward 0 "
            f"(net P&L at S=0 is {net_pnl_at_zero:,.2f} {currency})."
        )

    tails = TailAnalysis(
        left_tail_slope=left_tail_slope,
        right_tail_slope=right_tail_slope,
        gross_payoff_at_zero=gross_at_zero,
        net_pnl_at_zero=net_pnl_at_zero,
        left_tail_adverse=left_tail_adverse,
        right_tail_unbounded_loss=right_tail_unbounded_loss,
        right_tail_unbounded_profit=right_tail_unbounded_profit,
        warnings=tuple(tail_warnings),
    )

    min_net_pnl = -math.inf if right_tail_unbounded_loss else min(critical_ys)
    max_net_pnl = math.inf if right_tail_unbounded_profit else max(critical_ys)
    max_loss = math.inf if right_tail_unbounded_loss else max(0.0, -min_net_pnl)
    max_profit = math.inf if right_tail_unbounded_profit else max(0.0, max_net_pnl)

    break_evens, flat_zero_intervals = _compute_break_evens(
        critical_xs,
        critical_ys,
        right_tail_lots,
        right_tail_slope,
    )

    grid_eval = evaluate_on_grid(basket, spot_grid, cost) if spot_grid is not None else None
    window_summary = (
        _build_window_summary(
            basket,
            cost,
            tuple(kinks),
            window,
            min_net_pnl,
            right_tail_unbounded_loss,
        )
        if window is not None
        else None
    )

    if basket.requires_margin:
        margin_note = (
            "Margin not computed: basket includes short option or linear legs that require "
            "exchange margin (which can be large and changes with exchange rules and volatility)."
        )
    else:
        margin_note = (
            "Margin not computed (not modelled in MVP; long-only options require upfront "
            "premium plus charges)."
        )

    return BasketAnalysis(
        basket=basket,
        cost=cost,
        kinks=tuple(kinks),
        tails=tails,
        min_net_pnl=min_net_pnl,
        max_net_pnl=max_net_pnl,
        max_loss=max_loss,
        max_profit=max_profit,
        is_max_loss_unlimited=right_tail_unbounded_loss,
        is_max_profit_unlimited=right_tail_unbounded_profit,
        break_evens=break_evens,
        flat_zero_intervals=flat_zero_intervals,
        margin_computed=False,
        margin_note=margin_note,
        disclaimer=ANALYSIS_DISCLAIMER,
        grid_evaluation=grid_eval,
        window_summary=window_summary,
    )
