"""Stage 2: Continuous LP relaxation fitter on listed option chain strikes.

Solves the L1 payoff-matching problem with unrestricted continuous (real-valued)
lot quantities via HiGHS (`scipy.optimize.linprog`). Outputs are explicitly
typed as non-tradable continuous relaxations (`ContinuousFitResult`) so
fractional quantities never leak into integer-lot `PricedBasket` objects.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

from payoff_builder.config import ChargesConfig, LiquidityFilterConfig
from payoff_builder.models import (
    ANALYSIS_DISCLAIMER,
    DrawMode,
    OptionChain,
    OptionType,
    QuoteSide,
    TargetCurve,
)
from payoff_builder.validation import (
    is_option_liquid,
    validate_option_chain,
    validate_target_curve,
)

WeightingMode = Literal["uniform", "spot_gaussian"]


@dataclass(frozen=True)
class ContinuousOptionLeg:
    """Fractional (non-tradable) option leg from Stage 2 continuous LP relaxation."""

    option_type: OptionType
    strike: float
    quantity: float  # signed continuous lots (+ buy, - sell)
    entry_price: float
    quote_side: QuoteSide


@dataclass(frozen=True)
class ContinuousLinearLeg:
    """Fractional (non-tradable) linear leg from Stage 2 continuous LP relaxation."""

    quantity: float  # signed continuous lots (+ buy, - sell)
    entry_price: float
    quote_side: QuoteSide
    label: str = "LINEAR"


@dataclass(frozen=True)
class LPFitOptions:
    """Configurable options for the Stage 2 continuous LP fit."""

    allow_short_options: bool = True
    allow_linear_leg: bool = True
    weighting: WeightingMode = "spot_gaussian"
    custom_weights: tuple[float, ...] | None = None
    liquidity_filters: LiquidityFilterConfig | None = None
    charges: ChargesConfig | None = None
    cash_discount_factor: float = 1.0
    l1_lot_regularization: float = 1e-6
    zero_lot_tolerance: float = 1e-6


@dataclass(frozen=True)
class ContinuousFitResult:
    """Outcome of Stage 2 continuous LP fit (explicitly non-tradable)."""

    success: bool
    status_message: str
    mode: DrawMode
    option_legs: tuple[ContinuousOptionLeg, ...]
    linear_legs: tuple[ContinuousLinearLeg, ...]
    cash_offset: float
    entry_cost: float
    spot_grid: tuple[float, ...]
    target_values: tuple[float, ...]
    fitted_values: tuple[float, ...]
    weights: tuple[float, ...]
    weighted_mae: float
    mae: float
    max_abs_error: float
    is_continuous_relaxation: bool = True
    is_tradable: bool = False
    margin_computed: bool = False
    margin_note: str = "Margin not computed (Stage 2 continuous relaxation; fractional lots are not tradable)."
    disclaimer: str = ANALYSIS_DISCLAIMER


def build_grid_weights(
    spot_grid: np.ndarray,
    spot_center: float,
    weighting: WeightingMode,
    custom_weights: Sequence[float] | None = None,
) -> np.ndarray:
    """Return normalized strictly-positive weights (mean == 1.0) over `spot_grid`."""
    m = spot_grid.size
    if custom_weights is not None:
        w = np.asarray(custom_weights, dtype=float)
        if w.shape != (m,):
            raise ValueError(f"custom_weights length ({w.size}) must match spot_grid ({m}).")
        if not np.all(np.isfinite(w)) or np.any(w <= 0.0):
            raise ValueError("All custom_weights must be finite and > 0.")
    elif weighting == "uniform":
        w = np.ones(m, dtype=float)
    elif weighting == "spot_gaussian":
        span = float(spot_grid[-1] - spot_grid[0])
        sigma = max(0.25 * span, 1.0)
        w = 0.25 + 0.75 * np.exp(-0.5 * ((spot_grid - spot_center) / sigma) ** 2)
    else:
        raise ValueError(f"Unknown weighting mode: {weighting!r}.")
    return w * (m / float(np.sum(w)))


def _build_design_columns(
    chain: OptionChain,
    spot_grid: np.ndarray,
    mode: DrawMode,
    options: LPFitOptions,
) -> tuple[list[tuple[str, float, float, QuoteSide]], np.ndarray, np.ndarray]:
    """Build non-negative instrument columns (meta, basis_matrix[M, P], cost_per_lot[P]).

    Each column represents +1 lot of a single buy (+) or sell (-) instrument using
    ask for buys and bid for sells.
    """
    lot = float(chain.contract.lot_size)
    ch = options.charges if options.charges is not None else ChargesConfig.zero(chain.as_of_date)
    lf = options.liquidity_filters

    meta: list[tuple[str, float, float, QuoteSide]] = []
    cols: list[np.ndarray] = []
    costs: list[float] = []

    for q in chain.quotes:
        # Calls
        call_ok = lf is None or is_option_liquid(q, "call", lf)
        if call_ok and q.call_ask is not None and q.call_bid is not None:
            intrinsic_c = np.maximum(spot_grid - q.strike, 0.0)
            buy_cost = lot * q.call_ask * (1.0 + ch.option_buy_turnover_rate)
            meta.append(("call_buy", q.strike, q.call_ask, "ask"))
            costs.append(buy_cost)
            cols.append(lot * intrinsic_c - (buy_cost if mode == "net_pnl" else 0.0))

            if options.allow_short_options:
                sell_cost = lot * q.call_bid * (-1.0 + ch.option_sell_turnover_rate)
                meta.append(("call_sell", q.strike, q.call_bid, "bid"))
                costs.append(sell_cost)
                cols.append(-lot * intrinsic_c - (sell_cost if mode == "net_pnl" else 0.0))

        # Puts
        put_ok = lf is None or is_option_liquid(q, "put", lf)
        if put_ok and q.put_ask is not None and q.put_bid is not None:
            intrinsic_p = np.maximum(q.strike - spot_grid, 0.0)
            buy_cost = lot * q.put_ask * (1.0 + ch.option_buy_turnover_rate)
            meta.append(("put_buy", q.strike, q.put_ask, "ask"))
            costs.append(buy_cost)
            cols.append(lot * intrinsic_p - (buy_cost if mode == "net_pnl" else 0.0))

            if options.allow_short_options:
                sell_cost = lot * q.put_bid * (-1.0 + ch.option_sell_turnover_rate)
                meta.append(("put_sell", q.strike, q.put_bid, "bid"))
                costs.append(sell_cost)
                cols.append(-lot * intrinsic_p - (sell_cost if mode == "net_pnl" else 0.0))

    if options.allow_linear_leg:
        lin_buy_charge = lot * chain.futures_ask * ch.linear_buy_turnover_rate
        meta.append(("linear_buy", chain.futures_ask, chain.futures_ask, "ask"))
        costs.append(lin_buy_charge)
        cols.append(
            lot * (spot_grid - chain.futures_ask) - (lin_buy_charge if mode == "net_pnl" else 0.0)
        )

        lin_sell_charge = lot * chain.futures_bid * ch.linear_sell_turnover_rate
        meta.append(("linear_sell", chain.futures_bid, chain.futures_bid, "bid"))
        costs.append(lin_sell_charge)
        cols.append(
            -lot * (spot_grid - chain.futures_bid) - (lin_sell_charge if mode == "net_pnl" else 0.0)
        )

    if not cols:
        return [], np.zeros((spot_grid.size, 0), dtype=float), np.zeros(0, dtype=float)

    basis = np.column_stack(cols)
    return meta, basis, np.asarray(costs, dtype=float)


def fit_continuous_lp(
    chain: OptionChain,
    target: TargetCurve,
    options: LPFitOptions | None = None,
) -> ContinuousFitResult:
    """Fit a TargetCurve using continuous (real) lot quantities on listed strikes via LP."""
    validate_option_chain(chain)
    validate_target_curve(target)
    opts = options or LPFitOptions()

    spot_grid = np.asarray(target.spot_grid, dtype=float)
    y_target = np.asarray(target.target_values, dtype=float)
    m = spot_grid.size
    weights = build_grid_weights(spot_grid, chain.spot, opts.weighting, opts.custom_weights)

    meta, basis, cost_per_lot = _build_design_columns(chain, spot_grid, target.mode, opts)
    p = len(meta)
    has_cash = target.mode == "gross_payoff"

    if p == 0 and not has_cash:
        return ContinuousFitResult(
            success=False,
            status_message="No eligible instruments remained in the option chain after filters.",
            mode=target.mode,
            option_legs=(),
            linear_legs=(),
            cash_offset=0.0,
            entry_cost=0.0,
            spot_grid=target.spot_grid,
            target_values=target.target_values,
            fitted_values=tuple(0.0 for _ in range(m)),
            weights=tuple(float(w) for w in weights),
            weighted_mae=float(np.mean(weights * np.abs(y_target))),
            mae=float(np.mean(np.abs(y_target))),
            max_abs_error=float(np.max(np.abs(y_target))),
        )

    # Variables: [q_0..q_{p-1}, (c if gross_payoff), e_0..e_{m-1}]
    # Minimize: sum_j (w_j / m) * e_j + reg * sum_k q_k
    n_cash = 1 if has_cash else 0
    n_vars = p + n_cash + m

    c_obj = np.zeros(n_vars, dtype=float)
    c_obj[:p] = opts.l1_lot_regularization
    c_obj[p + n_cash :] = weights / float(m)

    # Constraints:
    #  1)  A*q + c - e <=  y_target
    #  2) -A*q - c - e <= -y_target
    row_blocks = np.zeros((2 * m, n_vars), dtype=float)
    if p > 0:
        row_blocks[:m, :p] = basis
        row_blocks[m:, :p] = -basis
    if has_cash:
        row_blocks[:m, p] = 1.0
        row_blocks[m:, p] = -1.0
    idx = np.arange(m)
    row_blocks[idx, p + n_cash + idx] = -1.0
    row_blocks[m + idx, p + n_cash + idx] = -1.0

    b_ub = np.concatenate([y_target, -y_target])

    bounds: list[tuple[float | None, float | None]] = [(0.0, None)] * p
    if has_cash:
        bounds.append((None, None))
    bounds.extend([(0.0, None)] * m)

    res = linprog(
        c=c_obj,
        A_ub=csc_matrix(row_blocks),
        b_ub=b_ub,
        bounds=bounds,
        method="highs",
    )

    if not res.success or res.x is None:
        return ContinuousFitResult(
            success=False,
            status_message=f"LP solver did not converge: {res.message}",
            mode=target.mode,
            option_legs=(),
            linear_legs=(),
            cash_offset=0.0,
            entry_cost=0.0,
            spot_grid=target.spot_grid,
            target_values=target.target_values,
            fitted_values=tuple(0.0 for _ in range(m)),
            weights=tuple(float(w) for w in weights),
            weighted_mae=math.inf,
            mae=math.inf,
            max_abs_error=math.inf,
        )

    q_sol = res.x[:p]
    cash_offset = float(res.x[p]) if has_cash else 0.0

    option_legs: list[ContinuousOptionLeg] = []
    linear_legs: list[ContinuousLinearLeg] = []
    entry_cost = cash_offset * opts.cash_discount_factor

    # Threshold tiny solver noise and build readable continuous legs
    q_clean = np.where(q_sol > opts.zero_lot_tolerance, q_sol, 0.0)
    for k, qty in enumerate(q_clean):
        if qty == 0.0:
            continue
        kind, strike, price, side = meta[k]
        entry_cost += float(qty * cost_per_lot[k])
        if kind == "call_buy":
            option_legs.append(ContinuousOptionLeg("call", strike, float(qty), price, side))
        elif kind == "call_sell":
            option_legs.append(ContinuousOptionLeg("call", strike, float(-qty), price, side))
        elif kind == "put_buy":
            option_legs.append(ContinuousOptionLeg("put", strike, float(qty), price, side))
        elif kind == "put_sell":
            option_legs.append(ContinuousOptionLeg("put", strike, float(-qty), price, side))
        elif kind == "linear_buy":
            linear_legs.append(
                ContinuousLinearLeg(float(qty), price, side, label=f"{chain.contract.symbol}_FUT")
            )
        elif kind == "linear_sell":
            linear_legs.append(
                ContinuousLinearLeg(float(-qty), price, side, label=f"{chain.contract.symbol}_FUT")
            )

    fitted = (basis @ q_clean if p > 0 else np.zeros(m, dtype=float)) + cash_offset
    abs_err = np.abs(y_target - fitted)

    return ContinuousFitResult(
        success=True,
        status_message="Optimal continuous LP fit found.",
        mode=target.mode,
        option_legs=tuple(option_legs),
        linear_legs=tuple(linear_legs),
        cash_offset=cash_offset,
        entry_cost=float(entry_cost),
        spot_grid=target.spot_grid,
        target_values=target.target_values,
        fitted_values=tuple(float(v) for v in fitted),
        weights=tuple(float(w) for w in weights),
        weighted_mae=float(np.mean(weights * abs_err)),
        mae=float(np.mean(abs_err)),
        max_abs_error=float(np.max(abs_err)),
    )
