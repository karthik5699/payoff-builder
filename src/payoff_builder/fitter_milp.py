"""Stage 3: Constrained integer-lot MILP payoff fitter via HiGHS (`scipy.optimize.milp`).

Enforces:
- Strictly integer lot quantities (no fractional lots reach output).
- Cardinality cap (`max_legs`) and mutual exclusion (cannot simultaneously buy and sell same contract).
- Entry cost cap (`max_net_debit`), including ask/bid spreads and configurable charges.
- Exact analytical worst-case loss cap (`max_loss`) across S in [0, +inf): checked at
  S = 0, every candidate strike kink, and right-tail slope >= 0.
- Optional liquidity filters (`min_open_interest`, `max_spread_pct`, `max_spread_abs`).
- Explicit time limit and clear infeasibility diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from payoff_builder.config import ChargesConfig, LiquidityFilterConfig
from payoff_builder.fitter_lp import WeightingMode, build_grid_weights
from payoff_builder.models import (
    ANALYSIS_DISCLAIMER,
    BasketAnalysis,
    DrawMode,
    LinearLeg,
    OptionChain,
    OptionLeg,
    PricedBasket,
    QuoteSide,
    TargetCurve,
)
from payoff_builder.payoff import analyze_basket, price_basket_from_chain
from payoff_builder.validation import (
    is_option_liquid,
    validate_option_chain,
    validate_target_curve,
)


@dataclass(frozen=True)
class MILPFitOptions:
    """User-configurable constraints and solver settings for Stage 3 integer MILP fitting."""

    max_legs: int = 6
    min_legs: int = 0
    max_lots_per_leg: int | None = None  # None -> auto-sized tightly from target slope
    max_net_debit: float | None = None
    max_loss: float | None = None
    forbid_unlimited_loss: bool = False
    allow_short_options: bool = True
    allow_linear_leg: bool = True
    weighting: WeightingMode = "spot_gaussian"
    custom_weights: tuple[float, ...] | None = None
    liquidity_filters: LiquidityFilterConfig | None = None
    charges: ChargesConfig | None = None
    cash_discount_factor: float = 1.0
    strike_padding_steps: int | None = None  # None -> all chain strikes; int -> pad around target window
    otm_band_steps: int | None = None  # None -> both C/P at all strikes; int -> OTM + +-band around forward
    time_limit_seconds: float = 3.0
    mip_rel_gap: float = 1e-3
    lot_parsimony_penalty: float = 1e-5
    leg_parsimony_penalty: float = 1e-4


@dataclass(frozen=True)
class MILPFitResult:
    """Outcome of Stage 3 constrained integer MILP fit."""

    success: bool
    feasible: bool
    is_optimal: bool
    status_message: str
    infeasibility_reason: str | None
    mode: DrawMode
    basket: PricedBasket | None
    analysis: BasketAnalysis | None
    spot_grid: tuple[float, ...]
    target_values: tuple[float, ...]
    fitted_values: tuple[float, ...] | None
    weights: tuple[float, ...]
    weighted_mae: float | None
    mae: float | None
    max_abs_error: float | None
    solve_time_seconds: float
    candidate_strike_count: int
    margin_computed: bool = False
    margin_note: str = "Margin not computed (not modelled in MVP)."
    disclaimer: str = ANALYSIS_DISCLAIMER


@dataclass(frozen=True)
class _InstrumentColumn:
    group_id: str  # e.g., "call:24500.0" or "linear"
    kind: str  # "call_buy", "call_sell", "put_buy", "put_sell", "linear_buy", "linear_sell"
    strike: float  # strike for options, entry_price for linear
    price: float
    side: QuoteSide
    cost_per_lot: float
    right_tail_lot_delta: int  # +1 long call / long linear, -1 short call / short linear, 0 puts
    target_col: np.ndarray  # contribution per lot on target grid (mode-specific)
    pnl_vertex_col: np.ndarray  # net P&L contribution per lot at analytical vertices [0, K_1..K_n]


def _select_candidate_quotes(
    chain: OptionChain,
    spot_grid: np.ndarray,
    padding_steps: int | None,
):
    if padding_steps is None:
        return chain.quotes
    step = chain.contract.strike_step
    low = float(spot_grid[0]) - padding_steps * step
    high = float(spot_grid[-1]) + padding_steps * step
    selected = tuple(q for q in chain.quotes if low - 1e-6 <= q.strike <= high + 1e-6)
    return selected if selected else chain.quotes


def _auto_max_lots(target: TargetCurve, lot_size: int) -> int:
    xs = np.asarray(target.spot_grid, dtype=float)
    ys = np.asarray(target.target_values, dtype=float)
    dx = np.diff(xs)
    dy = np.diff(ys)
    max_slope = float(np.max(np.abs(dy / np.maximum(dx, 1e-9))))
    est = int(math.ceil(max_slope / float(lot_size))) + 2
    return max(4, min(est, 50))


def _build_columns(
    chain: OptionChain,
    spot_grid: np.ndarray,
    mode: DrawMode,
    opts: MILPFitOptions,
) -> tuple[list[_InstrumentColumn], np.ndarray]:
    lot = float(chain.contract.lot_size)
    step = chain.contract.strike_step
    ch = opts.charges if opts.charges is not None else ChargesConfig.zero(chain.as_of_date)
    lf = opts.liquidity_filters
    candidate_quotes = _select_candidate_quotes(chain, spot_grid, opts.strike_padding_steps)

    band_half = opts.otm_band_steps * step if opts.otm_band_steps is not None else None

    def _side_eligible(q, opt_type: str) -> bool:
        if lf is not None and not is_option_liquid(q, opt_type, lf):  # type: ignore[arg-type]
            return False
        if opt_type == "call":
            if q.call_bid is None or q.call_ask is None:
                return False
            if band_half is not None and q.strike < chain.forward - band_half - 1e-6:
                return False
        else:
            if q.put_bid is None or q.put_ask is None:
                return False
            if band_half is not None and q.strike > chain.forward + band_half + 1e-6:
                return False
        return True

    # Analytical critical vertices: S = 0 plus every eligible option strike
    active_strikes: list[float] = []
    for q in candidate_quotes:
        if _side_eligible(q, "call") or _side_eligible(q, "put"):
            active_strikes.append(q.strike)

    vertices = np.asarray([0.0, *active_strikes], dtype=float)
    cols: list[_InstrumentColumn] = []

    for q in candidate_quotes:
        if _side_eligible(q, "call"):
            assert q.call_ask is not None and q.call_bid is not None
            g_id = f"call:{q.strike}"
            intr_grid = np.maximum(spot_grid - q.strike, 0.0)
            intr_vert = np.maximum(vertices - q.strike, 0.0)

            buy_cost = lot * q.call_ask * (1.0 + ch.option_buy_turnover_rate)
            cols.append(
                _InstrumentColumn(
                    group_id=g_id,
                    kind="call_buy",
                    strike=q.strike,
                    price=q.call_ask,
                    side="ask",
                    cost_per_lot=buy_cost,
                    right_tail_lot_delta=+1,
                    target_col=lot * intr_grid - (buy_cost if mode == "net_pnl" else 0.0),
                    pnl_vertex_col=lot * intr_vert - buy_cost,
                )
            )
            if opts.allow_short_options:
                sell_cost = lot * q.call_bid * (-1.0 + ch.option_sell_turnover_rate)
                cols.append(
                    _InstrumentColumn(
                        group_id=g_id,
                        kind="call_sell",
                        strike=q.strike,
                        price=q.call_bid,
                        side="bid",
                        cost_per_lot=sell_cost,
                        right_tail_lot_delta=-1,
                        target_col=-lot * intr_grid - (sell_cost if mode == "net_pnl" else 0.0),
                        pnl_vertex_col=-lot * intr_vert - sell_cost,
                    )
                )

        if _side_eligible(q, "put"):
            assert q.put_ask is not None and q.put_bid is not None
            g_id = f"put:{q.strike}"
            intr_grid = np.maximum(q.strike - spot_grid, 0.0)
            intr_vert = np.maximum(q.strike - vertices, 0.0)

            buy_cost = lot * q.put_ask * (1.0 + ch.option_buy_turnover_rate)
            cols.append(
                _InstrumentColumn(
                    group_id=g_id,
                    kind="put_buy",
                    strike=q.strike,
                    price=q.put_ask,
                    side="ask",
                    cost_per_lot=buy_cost,
                    right_tail_lot_delta=0,
                    target_col=lot * intr_grid - (buy_cost if mode == "net_pnl" else 0.0),
                    pnl_vertex_col=lot * intr_vert - buy_cost,
                )
            )
            if opts.allow_short_options:
                sell_cost = lot * q.put_bid * (-1.0 + ch.option_sell_turnover_rate)
                cols.append(
                    _InstrumentColumn(
                        group_id=g_id,
                        kind="put_sell",
                        strike=q.strike,
                        price=q.put_bid,
                        side="bid",
                        cost_per_lot=sell_cost,
                        right_tail_lot_delta=0,
                        target_col=-lot * intr_grid - (sell_cost if mode == "net_pnl" else 0.0),
                        pnl_vertex_col=-lot * intr_vert - sell_cost,
                    )
                )

    if opts.allow_linear_leg:
        lin_buy_cost = lot * chain.futures_ask * ch.linear_buy_turnover_rate
        cols.append(
            _InstrumentColumn(
                group_id="linear",
                kind="linear_buy",
                strike=chain.futures_ask,
                price=chain.futures_ask,
                side="ask",
                cost_per_lot=lin_buy_cost,
                right_tail_lot_delta=+1,
                target_col=lot * (spot_grid - chain.futures_ask)
                - (lin_buy_cost if mode == "net_pnl" else 0.0),
                pnl_vertex_col=lot * (vertices - chain.futures_ask) - lin_buy_cost,
            )
        )
        lin_sell_cost = lot * chain.futures_bid * ch.linear_sell_turnover_rate
        cols.append(
            _InstrumentColumn(
                group_id="linear",
                kind="linear_sell",
                strike=chain.futures_bid,
                price=chain.futures_bid,
                side="bid",
                cost_per_lot=lin_sell_cost,
                right_tail_lot_delta=-1,
                target_col=-lot * (spot_grid - chain.futures_bid)
                - (lin_sell_cost if mode == "net_pnl" else 0.0),
                pnl_vertex_col=-lot * (vertices - chain.futures_bid) - lin_sell_cost,
            )
        )

    return cols, vertices


def _solve_raw_milp(
    cols: list[_InstrumentColumn],
    vertices: np.ndarray,
    spot_grid: np.ndarray,
    y_target: np.ndarray,
    weights: np.ndarray,
    mode: DrawMode,
    opts: MILPFitOptions,
    q_max: int,
    flat_brok_per_leg: float,
    currency_scale: float,
):
    """Assemble and solve a currency-scaled sparse HiGHS MILP."""
    p = len(cols)
    m = spot_grid.size
    v_count = vertices.size
    has_cash = mode == "gross_payoff"
    n_cash = 1 if has_cash else 0
    inv_scale = 1.0 / max(currency_scale, 1.0)

    # Variables: [q_0..q_{p-1} (int), z_0..z_{p-1} (bin), (c_scaled if gross), e_scaled_0..e_{m-1}]
    idx_q = 0
    idx_z = p
    idx_c = 2 * p
    idx_e = 2 * p + n_cash
    n_vars = idx_e + m

    c_obj = np.zeros(n_vars, dtype=float)
    c_obj[idx_q : idx_q + p] = opts.lot_parsimony_penalty
    c_obj[idx_z : idx_z + p] = opts.leg_parsimony_penalty
    c_obj[idx_e : idx_e + m] = weights / float(m)

    integrality = np.zeros(n_vars, dtype=int)
    integrality[idx_q : idx_q + p] = 1
    integrality[idx_z : idx_z + p] = 1

    lb = np.zeros(n_vars, dtype=float)
    ub = np.full(n_vars, np.inf, dtype=float)
    ub[idx_q : idx_q + p] = float(q_max)
    ub[idx_z : idx_z + p] = 1.0
    if has_cash:
        lb[idx_c] = -np.inf
        ub[idx_c] = np.inf

    rows_i: list[int] = []
    cols_j: list[int] = []
    vals_v: list[float] = []
    c_lb: list[float] = []
    c_ub: list[float] = []
    r = 0

    def add_row(entries: list[tuple[int, float]], lower: float, upper: float) -> None:
        nonlocal r
        for col_idx, val in entries:
            if val != 0.0:
                rows_i.append(r)
                cols_j.append(col_idx)
                vals_v.append(val)
        c_lb.append(lower)
        c_ub.append(upper)
        r += 1

    scaled_brok = flat_brok_per_leg * inv_scale
    y_scaled = y_target * inv_scale

    # 1) L1 absolute error constraints on target grid (scaled by inv_scale)
    target_mat = (
        np.column_stack([col.target_col for col in cols]) * inv_scale
        if p > 0
        else np.zeros((m, 0))
    )
    for j in range(m):
        base_entries: list[tuple[int, float]] = []
        for k in range(p):
            val = float(target_mat[j, k])
            if val != 0.0:
                base_entries.append((idx_q + k, val))
        if mode == "net_pnl" and scaled_brok > 0.0:
            for k in range(p):
                base_entries.append((idx_z + k, -scaled_brok))
        if has_cash:
            base_entries.append((idx_c, 1.0))

        add_row(base_entries + [(idx_e + j, -1.0)], -np.inf, float(y_scaled[j]))
        neg_entries = [(ci, -cv) for ci, cv in base_entries] + [(idx_e + j, -1.0)]
        add_row(neg_entries, -np.inf, float(-y_scaled[j]))

    # 2) Linking: z_k <= q_k <= q_max * z_k
    for k in range(p):
        add_row([(idx_q + k, 1.0), (idx_z + k, -float(q_max))], -np.inf, 0.0)
        add_row([(idx_q + k, 1.0), (idx_z + k, -1.0)], 0.0, np.inf)

    # 3) Mutual exclusion per contract group (cannot buy and sell same contract)
    groups: dict[str, list[int]] = {}
    for k, col in enumerate(cols):
        groups.setdefault(col.group_id, []).append(k)
    for member_indices in groups.values():
        if len(member_indices) > 1:
            add_row([(idx_z + k, 1.0) for k in member_indices], -np.inf, 1.0)

    # 4) Cardinality bounds: min_legs <= sum(z) <= max_legs
    if p > 0:
        add_row(
            [(idx_z + k, 1.0) for k in range(p)],
            float(opts.min_legs),
            float(opts.max_legs),
        )

    # 5) Max net debit constraint
    if opts.max_net_debit is not None:
        debit_entries: list[tuple[int, float]] = [
            (idx_q + k, col.cost_per_lot * inv_scale) for k, col in enumerate(cols)
        ]
        if scaled_brok > 0.0:
            debit_entries.extend((idx_z + k, scaled_brok) for k in range(p))
        if has_cash:
            debit_entries.append((idx_c, opts.cash_discount_factor))
        add_row(debit_entries, -np.inf, float(opts.max_net_debit * inv_scale))

    # 6) Analytical max_loss / forbid_unlimited_loss on S in [0, +inf)
    if opts.max_loss is not None or opts.forbid_unlimited_loss:
        tail_entries = [
            (idx_q + k, float(col.right_tail_lot_delta))
            for k, col in enumerate(cols)
            if col.right_tail_lot_delta != 0
        ]
        if tail_entries:
            add_row(tail_entries, 0.0, np.inf)

    if opts.max_loss is not None:
        pnl_mat = (
            np.column_stack([col.pnl_vertex_col for col in cols]) * inv_scale
            if p > 0
            else np.zeros((v_count, 0))
        )
        cash_net_coeff = 1.0 - opts.cash_discount_factor
        for vi in range(v_count):
            v_entries: list[tuple[int, float]] = []
            for k in range(p):
                val = float(pnl_mat[vi, k])
                if val != 0.0:
                    v_entries.append((idx_q + k, val))
            if scaled_brok > 0.0:
                for k in range(p):
                    v_entries.append((idx_z + k, -scaled_brok))
            if has_cash and abs(cash_net_coeff) > 1e-12:
                v_entries.append((idx_c, cash_net_coeff))
            add_row(v_entries, float(-opts.max_loss * inv_scale), np.inf)

    A_sparse = csc_matrix((vals_v, (rows_i, cols_j)), shape=(r, n_vars))
    return milp(
        c=c_obj,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A_sparse, c_lb, c_ub),
        options={
            "time_limit": float(opts.time_limit_seconds),
            "mip_rel_gap": float(opts.mip_rel_gap),
        },
    )


def _greedy_feasible_seed(
    cols: list[_InstrumentColumn],
    spot_grid: np.ndarray,
    y_target: np.ndarray,
    weights: np.ndarray,
    mode: DrawMode,
    opts: MILPFitOptions,
    q_max: int,
    flat_brok_per_leg: float,
) -> tuple[np.ndarray, float] | None:
    """Ultra-fast (~10ms) greedy forward-selection + coordinate polish for a feasible integer seed.

    Only returns a candidate if EVERY constraint (legs, debit, analytical max_loss, right tail)
    is strictly satisfied. Returns (q_vec, weighted_mae) or None.
    """
    p = len(cols)
    if p == 0 or mode != "net_pnl":
        return None

    target_mat = np.column_stack([col.target_col for col in cols])
    pnl_mat = np.column_stack([col.pnl_vertex_col for col in cols])
    costs = np.asarray([col.cost_per_lot for col in cols], dtype=float)
    tails = np.asarray([col.right_tail_lot_delta for col in cols], dtype=int)
    groups = [col.group_id for col in cols]
    m = spot_grid.size

    q = np.zeros(p, dtype=int)

    def is_feasible(q_cand: np.ndarray) -> bool:
        active = q_cand > 0
        n_legs = int(np.sum(active))
        if n_legs > opts.max_legs:
            return False
        if opts.max_net_debit is not None:
            total_cost = float(costs @ q_cand) + flat_brok_per_leg * n_legs
            if total_cost > opts.max_net_debit + 1e-6:
                return False
        if opts.max_loss is not None or opts.forbid_unlimited_loss:
            if int(tails @ q_cand) < 0:
                return False
        if opts.max_loss is not None:
            v_pnl = pnl_mat @ q_cand - flat_brok_per_leg * n_legs
            if float(np.min(v_pnl)) < -opts.max_loss - 1e-5:
                return False
        return True

    def score(q_cand: np.ndarray) -> float:
        n_legs = int(np.sum(q_cand > 0))
        fitted = target_mat @ q_cand - flat_brok_per_leg * n_legs
        return float(np.sum(weights * np.abs(y_target - fitted)) / float(m))

    best_q = q.copy() if (opts.min_legs == 0 and is_feasible(q)) else None
    best_err = score(q) if best_q is not None else math.inf

    # Iterative forward additions (up to max_legs active legs, allowing multi-lot increments)
    cur_q = np.zeros(p, dtype=int)
    cur_err = score(cur_q)
    for _ in range(opts.max_legs * 2):
        active_groups = {groups[k] for k in range(p) if cur_q[k] > 0}
        n_active = int(np.sum(cur_q > 0))
        cand_best_q: np.ndarray | None = None
        cand_best_err = cur_err

        for k in range(p):
            if cur_q[k] >= q_max:
                continue
            if cur_q[k] == 0 and (n_active >= opts.max_legs or groups[k] in active_groups):
                continue
            trial = cur_q.copy()
            trial[k] += 1
            if not is_feasible(trial):
                continue
            err = score(trial)
            if err < cand_best_err - 1e-6:
                cand_best_err = err
                cand_best_q = trial

        if cand_best_q is None:
            break
        cur_q = cand_best_q
        cur_err = cand_best_err
        if int(np.sum(cur_q > 0)) >= opts.min_legs and cur_err < best_err:
            best_q = cur_q.copy()
            best_err = cur_err

    if best_q is None:
        return None
    return best_q, best_err


def _diagnose_infeasibility(
    cols: list[_InstrumentColumn],
    vertices: np.ndarray,
    spot_grid: np.ndarray,
    y_target: np.ndarray,
    weights: np.ndarray,
    mode: DrawMode,
    opts: MILPFitOptions,
    q_max: int,
    flat_brok_per_leg: float,
    currency_scale: float,
) -> str:
    """Identify which user constraint(s) caused MILP infeasibility."""
    reasons: list[str] = []

    if opts.max_net_debit is not None:
        relaxed = replace(
            opts, max_net_debit=None, time_limit_seconds=min(opts.time_limit_seconds, 0.75)
        )
        probe = _solve_raw_milp(
            cols,
            vertices,
            spot_grid,
            y_target,
            weights,
            mode,
            relaxed,
            q_max,
            flat_brok_per_leg,
            currency_scale,
        )
        if probe.x is not None:
            reasons.append(f"max_net_debit={opts.max_net_debit:,.2f} cannot be satisfied")

    if opts.max_loss is not None:
        relaxed = replace(
            opts, max_loss=None, time_limit_seconds=min(opts.time_limit_seconds, 0.75)
        )
        probe = _solve_raw_milp(
            cols,
            vertices,
            spot_grid,
            y_target,
            weights,
            mode,
            relaxed,
            q_max,
            flat_brok_per_leg,
            currency_scale,
        )
        if probe.x is not None:
            reasons.append(f"max_loss={opts.max_loss:,.2f} cannot be satisfied")

    if opts.min_legs > 0:
        relaxed = replace(
            opts, min_legs=0, time_limit_seconds=min(opts.time_limit_seconds, 0.75)
        )
        probe = _solve_raw_milp(
            cols,
            vertices,
            spot_grid,
            y_target,
            weights,
            mode,
            relaxed,
            q_max,
            flat_brok_per_leg,
            currency_scale,
        )
        if probe.x is not None:
            reasons.append(f"min_legs={opts.min_legs} conflicts with debit/loss/instrument limits")

    if reasons:
        return "No feasible integer basket: " + "; ".join(reasons) + "."

    return (
        "No feasible integer basket: the combined constraints "
        f"(max_legs={opts.max_legs}, min_legs={opts.min_legs}, "
        f"max_net_debit={opts.max_net_debit}, max_loss={opts.max_loss}, "
        f"allow_short_options={opts.allow_short_options}, allow_linear_leg={opts.allow_linear_leg}) "
        "cannot all be satisfied simultaneously on the eligible strikes."
    )


def _infeasible_result(
    *,
    reason: str,
    target: TargetCurve,
    weights: np.ndarray,
    solve_time: float,
    candidate_strike_count: int,
) -> MILPFitResult:
    return MILPFitResult(
        success=False,
        feasible=False,
        is_optimal=False,
        status_message=reason,
        infeasibility_reason=reason,
        mode=target.mode,
        basket=None,
        analysis=None,
        spot_grid=target.spot_grid,
        target_values=target.target_values,
        fitted_values=None,
        weights=tuple(float(w) for w in weights),
        weighted_mae=None,
        mae=None,
        max_abs_error=None,
        solve_time_seconds=solve_time,
        candidate_strike_count=candidate_strike_count,
    )


def fit_integer_milp(
    chain: OptionChain,
    target: TargetCurve,
    options: MILPFitOptions | None = None,
) -> MILPFitResult:
    """Fit an integer-lot option/linear basket to `target` subject to real constraints."""
    t0 = time.perf_counter()
    validate_option_chain(chain)
    validate_target_curve(target)
    opts = options or MILPFitOptions()

    spot_grid = np.asarray(target.spot_grid, dtype=float)
    y_target = np.asarray(target.target_values, dtype=float)
    weights = build_grid_weights(spot_grid, chain.spot, opts.weighting, opts.custom_weights)

    if opts.max_legs < 0:
        return _infeasible_result(
            reason=f"max_legs must be >= 0, got {opts.max_legs}.",
            target=target,
            weights=weights,
            solve_time=time.perf_counter() - t0,
            candidate_strike_count=0,
        )
    if opts.min_legs < 0 or opts.min_legs > opts.max_legs:
        return _infeasible_result(
            reason=f"min_legs ({opts.min_legs}) cannot exceed max_legs ({opts.max_legs}) or be negative.",
            target=target,
            weights=weights,
            solve_time=time.perf_counter() - t0,
            candidate_strike_count=0,
        )
    if opts.max_loss is not None and opts.max_loss < 0.0:
        return _infeasible_result(
            reason=f"max_loss ({opts.max_loss}) must be >= 0 (cannot require strictly positive guaranteed profit).",
            target=target,
            weights=weights,
            solve_time=time.perf_counter() - t0,
            candidate_strike_count=0,
        )
    if (
        opts.max_net_debit is not None
        and opts.max_net_debit < 0.0
        and not opts.allow_short_options
        and target.mode == "net_pnl"
    ):
        return _infeasible_result(
            reason=(
                f"max_net_debit ({opts.max_net_debit:,.2f}) demands a net credit, "
                "which is impossible when allow_short_options=False in net_pnl mode."
            ),
            target=target,
            weights=weights,
            solve_time=time.perf_counter() - t0,
            candidate_strike_count=0,
        )

    cols, vertices = _build_columns(chain, spot_grid, target.mode, opts)
    candidate_strike_count = max(0, vertices.size - 1)

    if len(cols) == 0 and opts.min_legs > 0:
        return _infeasible_result(
            reason="No eligible instruments remained after applying liquidity and instrument filters.",
            target=target,
            weights=weights,
            solve_time=time.perf_counter() - t0,
            candidate_strike_count=candidate_strike_count,
        )

    ch = opts.charges if opts.charges is not None else ChargesConfig.zero(chain.as_of_date)
    flat_brok_per_leg = ch.brokerage_per_leg_flat * (1.0 + ch.gst_rate_on_brokerage)
    q_max = opts.max_lots_per_leg or _auto_max_lots(target, chain.contract.lot_size)
    currency_scale = float(chain.contract.lot_size) * chain.contract.strike_step

    res = _solve_raw_milp(
        cols=cols,
        vertices=vertices,
        spot_grid=spot_grid,
        y_target=y_target,
        weights=weights,
        mode=target.mode,
        opts=opts,
        q_max=q_max,
        flat_brok_per_leg=flat_brok_per_leg,
        currency_scale=currency_scale,
    )

    p = len(cols)
    best_q: np.ndarray | None = None
    best_cash = 0.0
    is_optimal = False

    if res.x is not None:
        best_q = np.rint(res.x[:p]).astype(int)
        best_cash = float(res.x[2 * p] * currency_scale) if target.mode == "gross_payoff" else 0.0
        is_optimal = res.status == 0

    # If MILP timed out before proving optimality (or found no incumbent), also check greedy seed
    if not is_optimal and target.mode == "net_pnl":
        seed = _greedy_feasible_seed(
            cols, spot_grid, y_target, weights, target.mode, opts, q_max, flat_brok_per_leg
        )
        if seed is not None:
            seed_q, seed_wmae = seed
            if best_q is None:
                best_q = seed_q
            else:
                target_mat = np.column_stack([col.target_col for col in cols]) if p > 0 else np.zeros((spot_grid.size, 0))
                milp_fitted = target_mat @ best_q - flat_brok_per_leg * int(np.sum(best_q > 0))
                milp_wmae = float(np.mean(weights * np.abs(y_target - milp_fitted)))
                if seed_wmae < milp_wmae - 1e-6:
                    best_q = seed_q

    elapsed = time.perf_counter() - t0

    if best_q is None:
        if res.status == 1:
            reason = (
                f"Time limit ({opts.time_limit_seconds}s) reached before a feasible integer "
                "basket was found."
            )
        else:
            reason = _diagnose_infeasibility(
                cols,
                vertices,
                spot_grid,
                y_target,
                weights,
                target.mode,
                opts,
                q_max,
                flat_brok_per_leg,
                currency_scale,
            )
        return _infeasible_result(
            reason=reason,
            target=target,
            weights=weights,
            solve_time=elapsed,
            candidate_strike_count=candidate_strike_count,
        )

    opt_legs: list[OptionLeg] = []
    lin_legs: list[LinearLeg] = []
    for k, qty in enumerate(best_q):
        if qty <= 0:
            continue
        col = cols[k]
        if col.kind == "call_buy":
            opt_legs.append(OptionLeg("call", col.strike, int(qty)))
        elif col.kind == "call_sell":
            opt_legs.append(OptionLeg("call", col.strike, int(-qty)))
        elif col.kind == "put_buy":
            opt_legs.append(OptionLeg("put", col.strike, int(qty)))
        elif col.kind == "put_sell":
            opt_legs.append(OptionLeg("put", col.strike, int(-qty)))
        elif col.kind == "linear_buy":
            lin_legs.append(LinearLeg(int(qty), label=f"{chain.contract.symbol}_FUT"))
        elif col.kind == "linear_sell":
            lin_legs.append(LinearLeg(int(-qty), label=f"{chain.contract.symbol}_FUT"))

    basket = price_basket_from_chain(
        chain,
        option_legs=opt_legs,
        linear_legs=lin_legs,
        charges=ch,
        cash_offset=best_cash,
        cash_discount_factor=opts.cash_discount_factor,
        liquidity_filters=opts.liquidity_filters,
    )
    window = (float(spot_grid[0]), float(spot_grid[-1]))
    analysis = analyze_basket(basket, spot_grid=spot_grid, window=window)
    assert analysis.grid_evaluation is not None

    # Independent strict verification against Stage 1 analytical engine
    if basket.leg_count > opts.max_legs or basket.leg_count < opts.min_legs:
        raise RuntimeError(
            f"Internal MILP invariant violated: leg_count={basket.leg_count} "
            f"outside [{opts.min_legs}, {opts.max_legs}]."
        )
    if opts.max_net_debit is not None and analysis.cost.total_entry_cost > opts.max_net_debit + 1e-4:
        raise RuntimeError(
            f"Internal MILP invariant violated: cost={analysis.cost.total_entry_cost} "
            f"> max_net_debit={opts.max_net_debit}."
        )
    if opts.max_loss is not None:
        if analysis.is_max_loss_unlimited or analysis.max_loss > opts.max_loss + 1e-3:
            raise RuntimeError(
                f"Internal MILP invariant violated: max_loss={analysis.max_loss} "
                f"> limit={opts.max_loss}."
            )
    if opts.forbid_unlimited_loss and analysis.is_max_loss_unlimited:
        raise RuntimeError("Internal MILP invariant violated: unlimited loss returned.")

    fitted_tuple = (
        analysis.grid_evaluation.net_pnl
        if target.mode == "net_pnl"
        else analysis.grid_evaluation.gross_payoff
    )
    fitted_arr = np.asarray(fitted_tuple, dtype=float)
    abs_err = np.abs(y_target - fitted_arr)

    status_msg = (
        "Optimal integer basket found."
        if is_optimal
        else f"Time limit ({opts.time_limit_seconds}s) reached; returning best feasible integer basket."
    )

    return MILPFitResult(
        success=True,
        feasible=True,
        is_optimal=is_optimal,
        status_message=status_msg,
        infeasibility_reason=None,
        mode=target.mode,
        basket=basket,
        analysis=analysis,
        spot_grid=target.spot_grid,
        target_values=target.target_values,
        fitted_values=fitted_tuple,
        weights=tuple(float(w) for w in weights),
        weighted_mae=float(np.mean(weights * abs_err)),
        mae=float(np.mean(abs_err)),
        max_abs_error=float(np.max(abs_err)),
        solve_time_seconds=elapsed,
        candidate_strike_count=candidate_strike_count,
        margin_computed=False,
        margin_note=analysis.margin_note,
        disclaimer=analysis.disclaimer,
    )
