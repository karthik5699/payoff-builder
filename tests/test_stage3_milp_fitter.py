"""Stage 3 tests: integer MILP fitter with cardinality, debit, max-loss, and liquidity limits."""

from __future__ import annotations

from datetime import date
import numpy as np
import pytest

from payoff_builder import (
    ChargesConfig,
    LinearLeg,
    LiquidityFilterConfig,
    MILPFitOptions,
    OptionLeg,
    TargetCurve,
    analyze_basket,
    default_nifty50_config_path,
    fit_integer_milp,
    generate_synthetic_chain,
    load_app_config,
    price_basket_from_chain,
)


def _synthetic_nifty_chain():
    cfg = load_app_config(default_nifty50_config_path())
    return cfg, generate_synthetic_chain(cfg.contract, cfg.proposed_defaults.synthetic_chain)


def _window_grid(spot: float, window_pct: float = 0.05, n_points: int = 41) -> tuple[float, ...]:
    arr = np.linspace(spot * (1.0 - window_pct), spot * (1.0 + window_pct), n_points)
    return tuple(float(x) for x in arr)


@pytest.mark.parametrize(
    "name,opt_legs,lin_legs,max_legs",
    [
        (
            "bull_call_spread",
            [OptionLeg("call", 24400.0, +1), OptionLeg("call", 24800.0, -1)],
            [],
            4,
        ),
        (
            "iron_condor",
            [
                OptionLeg("put", 23900.0, +1),
                OptionLeg("put", 24200.0, -1),
                OptionLeg("call", 24800.0, -1),
                OptionLeg("call", 25100.0, +1),
            ],
            [],
            6,
        ),
        (
            "long_call_butterfly",
            [
                OptionLeg("call", 24200.0, +1),
                OptionLeg("call", 24500.0, -2),
                OptionLeg("call", 24800.0, +1),
            ],
            [],
            4,
        ),
        (
            "long_straddle",
            [OptionLeg("call", 24500.0, +1), OptionLeg("put", 24500.0, +1)],
            [],
            4,
        ),
    ],
)
def test_exact_integer_recovery_of_known_listed_strategies(
    name: str,
    opt_legs: list[OptionLeg],
    lin_legs: list[LinearLeg],
    max_legs: int,
) -> None:
    _, chain = _synthetic_nifty_chain()
    grid = _window_grid(chain.spot, window_pct=0.05, n_points=45)

    true_basket = price_basket_from_chain(chain, option_legs=opt_legs, linear_legs=lin_legs)
    true_eval = analyze_basket(true_basket, spot_grid=grid)
    assert true_eval.grid_evaluation is not None

    target = TargetCurve(
        spot_grid=grid,
        target_values=true_eval.grid_evaluation.net_pnl,
        mode="net_pnl",
    )
    fit = fit_integer_milp(
        chain,
        target,
        MILPFitOptions(
            max_legs=max_legs,
            weighting="uniform",
            strike_padding_steps=3,
            time_limit_seconds=5.0,
        ),
    )

    assert fit.success and fit.feasible
    assert fit.basket is not None and fit.analysis is not None
    assert fit.max_abs_error is not None and fit.max_abs_error < 1e-4, f"{name}: err={fit.max_abs_error}"
    assert fit.basket.leg_count <= max_legs
    # All quantities strictly whole integers
    for leg in fit.basket.option_legs:
        assert isinstance(leg.quantity, int) and leg.quantity != 0
    for leg in fit.basket.linear_legs:
        assert isinstance(leg.quantity, int) and leg.quantity != 0


def test_smooth_parabola_error_is_positive_and_decreases_as_max_legs_increases() -> None:
    _, chain = _synthetic_nifty_chain()
    grid = tuple(float(x) for x in np.linspace(23400.0, 25600.0, 23))
    # Multi-lot convex smooth parabola (unrepresentable with finite strikes)
    y = tuple(float(0.12 * (s - 24500.0) ** 2 - 55_000.0) for s in grid)
    target = TargetCurve(spot_grid=grid, target_values=y, mode="net_pnl")

    errs: list[float] = []
    for k in (1, 2, 4, 6):
        fit = fit_integer_milp(
            chain,
            target,
            MILPFitOptions(
                max_legs=k,
                weighting="uniform",
                strike_padding_steps=2,
                otm_band_steps=4,
                time_limit_seconds=2.5,
                mip_rel_gap=1e-3,
            ),
        )
        assert fit.success and fit.basket is not None
        assert fit.basket.leg_count <= k
        assert fit.mae is not None and fit.mae > 0.0
        errs.append(fit.mae)

    # Monotonically non-increasing error as allowed legs grow, with strict improvement overall
    for prev, nxt in zip(errs, errs[1:]):
        assert nxt <= prev + 1e-3, f"Expected non-increasing error with more legs, got {errs}"
    assert errs[-1] < errs[0], f"Expected error to strictly decrease from 1 to 6 legs, got {errs}"


def test_constraints_max_legs_max_debit_max_loss_and_tails_never_violated() -> None:
    _, chain = _synthetic_nifty_chain()
    grid = _window_grid(chain.spot, window_pct=0.05, n_points=41)
    # Short-straddle-like concave target (would naturally pick naked short call with unlimited loss!)
    y = tuple(float(14_000.0 - 55.0 * abs(s - 24500.0)) for s in grid)
    target = TargetCurve(spot_grid=grid, target_values=y, mode="net_pnl")

    max_debit = 8_000.0
    max_loss = 25_000.0
    max_legs = 4
    fit = fit_integer_milp(
        chain,
        target,
        MILPFitOptions(
            max_legs=max_legs,
            max_net_debit=max_debit,
            max_loss=max_loss,
            strike_padding_steps=4,
            time_limit_seconds=5.0,
        ),
    )

    assert fit.success and fit.feasible
    assert fit.basket is not None and fit.analysis is not None
    assert fit.basket.leg_count <= max_legs
    assert fit.analysis.cost.total_entry_cost <= max_debit + 1e-4
    # Analytically bounded everywhere on S in [0, +inf), not just inside the window!
    assert not fit.analysis.is_max_loss_unlimited
    assert fit.analysis.tails.right_tail_slope >= 0.0
    assert fit.analysis.max_loss <= max_loss + 1e-3
    assert fit.margin_computed is False
    assert "Margin not computed" in fit.margin_note


def test_infeasible_inputs_report_clear_reason() -> None:
    _, chain = _synthetic_nifty_chain()
    grid = _window_grid(chain.spot, window_pct=0.05, n_points=31)
    y = tuple(float(max(s - 24500.0, 0.0) * 65 - 15_000.0) for s in grid)
    target = TargetCurve(spot_grid=grid, target_values=y, mode="net_pnl")

    # 1) Net credit demanded while shorting is disallowed
    res1 = fit_integer_milp(
        chain,
        target,
        MILPFitOptions(allow_short_options=False, max_net_debit=-500.0),
    )
    assert not res1.success and not res1.feasible
    assert res1.infeasibility_reason is not None
    assert "allow_short_options=False" in res1.infeasibility_reason

    # 2) Requiring at least 1 long option while budget is below cheapest option premium
    res2 = fit_integer_milp(
        chain,
        target,
        MILPFitOptions(
            allow_short_options=False,
            allow_linear_leg=False,
            min_legs=1,
            max_legs=4,
            max_net_debit=1.0,
            liquidity_filters=LiquidityFilterConfig(min_open_interest=50_000),
            strike_padding_steps=2,
        ),
    )
    assert not res2.success and not res2.feasible
    assert res2.infeasibility_reason is not None
    assert "max_net_debit" in res2.infeasibility_reason or "No feasible" in res2.infeasibility_reason

    # 3) Negative max_loss
    res3 = fit_integer_milp(chain, target, MILPFitOptions(max_loss=-100.0))
    assert not res3.success and not res3.feasible
    assert res3.infeasibility_reason is not None
    assert "max_loss" in res3.infeasibility_reason

    # 4) Liquidity filter removes all strikes when min_legs >= 1
    res4 = fit_integer_milp(
        chain,
        target,
        MILPFitOptions(
            allow_linear_leg=False,
            min_legs=1,
            liquidity_filters=LiquidityFilterConfig(min_open_interest=10_000_000),
        ),
    )
    assert not res4.success and not res4.feasible
    assert res4.infeasibility_reason is not None
    assert "No eligible instruments" in res4.infeasibility_reason


def test_milp_with_nonzero_flat_charges_matches_independent_recomputation() -> None:
    _, chain = _synthetic_nifty_chain()
    grid = _window_grid(chain.spot, window_pct=0.05, n_points=35)
    y = tuple(float(max(s - 24500.0, 0.0) * 65 - 19_000.0) for s in grid)
    target = TargetCurve(spot_grid=grid, target_values=y, mode="net_pnl")

    charges = ChargesConfig(
        as_of_date=date(2026, 11, 30),
        brokerage_per_leg_flat=20.0,
        option_buy_turnover_rate=0.0005,
        option_sell_turnover_rate=0.0015,
        gst_rate_on_brokerage=0.18,
    )
    fit = fit_integer_milp(
        chain,
        target,
        MILPFitOptions(
            max_legs=4,
            charges=charges,
            strike_padding_steps=3,
            time_limit_seconds=5.0,
        ),
    )
    assert fit.success and fit.basket is not None and fit.analysis is not None
    assert fit.fitted_values is not None

    # Independently recompute leg-by-leg payoff minus cost
    recheck = analyze_basket(fit.basket, spot_grid=grid)
    assert recheck.grid_evaluation is not None
    for a, b in zip(fit.fitted_values, recheck.grid_evaluation.net_pnl):
        assert a == pytest.approx(b, abs=1e-7)
