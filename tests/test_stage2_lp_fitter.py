"""Stage 2 tests: continuous LP relaxation fitter on listed strikes."""

from __future__ import annotations

import numpy as np
import pytest

from payoff_builder import (
    LPFitOptions,
    LinearLeg,
    LiquidityFilterConfig,
    OptionLeg,
    TargetCurve,
    analyze_basket,
    default_nifty50_config_path,
    fit_continuous_lp,
    generate_synthetic_chain,
    load_app_config,
    price_basket_from_chain,
)


def _synthetic_nifty_chain():
    cfg = load_app_config(default_nifty50_config_path())
    return cfg, generate_synthetic_chain(cfg.contract, cfg.proposed_defaults.synthetic_chain)


def _window_grid(spot: float, window_pct: float = 0.05, n_points: int = 61) -> tuple[float, ...]:
    arr = np.linspace(spot * (1.0 - window_pct), spot * (1.0 + window_pct), n_points)
    return tuple(float(x) for x in arr)


@pytest.mark.parametrize(
    "name,opt_legs,lin_legs",
    [
        (
            "bull_call_spread",
            [OptionLeg("call", 24400.0, +1), OptionLeg("call", 24800.0, -1)],
            [],
        ),
        (
            "iron_condor",
            [
                OptionLeg("put", 23800.0, +1),
                OptionLeg("put", 24100.0, -1),
                OptionLeg("call", 24900.0, -1),
                OptionLeg("call", 25200.0, +1),
            ],
            [],
        ),
        (
            "long_call_butterfly",
            [
                OptionLeg("call", 24200.0, +1),
                OptionLeg("call", 24500.0, -2),
                OptionLeg("call", 24800.0, +1),
            ],
            [],
        ),
        (
            "long_straddle",
            [OptionLeg("call", 24500.0, +1), OptionLeg("put", 24500.0, +1)],
            [],
        ),
        (
            "covered_call_with_futures",
            [OptionLeg("call", 24800.0, -1)],
            [LinearLeg(+1, label="NIFTY_FUT")],
        ),
    ],
)
def test_exact_recovery_of_known_listed_strategies_net_pnl(
    name: str,
    opt_legs: list[OptionLeg],
    lin_legs: list[LinearLeg],
) -> None:
    _, chain = _synthetic_nifty_chain()
    grid = _window_grid(chain.spot, window_pct=0.05, n_points=81)

    true_basket = price_basket_from_chain(chain, option_legs=opt_legs, linear_legs=lin_legs)
    true_eval = analyze_basket(true_basket, spot_grid=grid)
    assert true_eval.grid_evaluation is not None

    target = TargetCurve(
        spot_grid=grid,
        target_values=true_eval.grid_evaluation.net_pnl,
        mode="net_pnl",
    )
    fit = fit_continuous_lp(chain, target, LPFitOptions(weighting="uniform"))

    assert fit.success, f"LP failed on {name}: {fit.status_message}"
    assert fit.is_continuous_relaxation is True
    assert fit.is_tradable is False
    assert fit.margin_computed is False
    assert fit.max_abs_error < 1e-4, f"{name}: max_abs_error={fit.max_abs_error}"
    assert fit.mae < 1e-5, f"{name}: mae={fit.mae}"
    assert fit.cash_offset == 0.0


def test_exact_recovery_in_gross_payoff_mode_reports_explicit_cash_and_cost() -> None:
    _, chain = _synthetic_nifty_chain()
    grid = _window_grid(chain.spot, window_pct=0.05, n_points=61)

    true_basket = price_basket_from_chain(
        chain,
        option_legs=[OptionLeg("call", 24300.0, +1), OptionLeg("call", 24700.0, -1)],
        cash_offset=15_000.0,
    )
    true_eval = analyze_basket(true_basket, spot_grid=grid)
    assert true_eval.grid_evaluation is not None

    target = TargetCurve(
        spot_grid=grid,
        target_values=true_eval.grid_evaluation.gross_payoff,
        mode="gross_payoff",
    )
    fit = fit_continuous_lp(chain, target, LPFitOptions(weighting="uniform"))

    assert fit.success
    assert fit.max_abs_error < 1e-4
    # A gross payoff positive everywhere requires positive upfront entry cost
    assert fit.entry_cost > 15_000.0


def test_unrepresentable_smooth_parabola_has_positive_reported_error() -> None:
    _, chain = _synthetic_nifty_chain()
    # Evaluate on a fine grid that falls strictly between the 50-point listed strikes
    grid = tuple(float(x) for x in np.linspace(23500.0, 25500.0, 201))
    # Smooth convex parabola (net P&L shifted so it is affordable/realistic)
    y = tuple(float(0.025 * (s - 24500.0) ** 2 - 12_000.0) for s in grid)
    target = TargetCurve(spot_grid=grid, target_values=y, mode="net_pnl")

    fit = fit_continuous_lp(chain, target, LPFitOptions(weighting="spot_gaussian"))
    assert fit.success
    # Piecewise-linear listed strikes cannot match a smooth parabola with zero error
    assert fit.mae > 0.0
    assert fit.max_abs_error > 0.0
    # Yet the continuous fit should still closely approximate the smooth curve
    assert fit.mae < 150.0


def test_long_only_mode_forbids_short_options() -> None:
    _, chain = _synthetic_nifty_chain()
    grid = _window_grid(chain.spot, window_pct=0.05, n_points=51)
    # Inverted V (short straddle shape) — requires selling options to match well
    true_short = price_basket_from_chain(
        chain,
        option_legs=[OptionLeg("call", 24500.0, -1), OptionLeg("put", 24500.0, -1)],
    )
    true_eval = analyze_basket(true_short, spot_grid=grid)
    assert true_eval.grid_evaluation is not None
    target = TargetCurve(spot_grid=grid, target_values=true_eval.grid_evaluation.net_pnl)

    fit_long_only = fit_continuous_lp(
        chain,
        target,
        LPFitOptions(allow_short_options=False, allow_linear_leg=False),
    )
    assert fit_long_only.success
    assert all(leg.quantity > 0 for leg in fit_long_only.option_legs)
    assert fit_long_only.linear_legs == ()
    assert fit_long_only.mae > 1000.0  # cannot replicate concave short straddle long-only


def test_lp_respects_liquidity_filters() -> None:
    _, chain = _synthetic_nifty_chain()
    grid = _window_grid(chain.spot, window_pct=0.05, n_points=51)
    y = tuple(float(max(s - 24500.0, 0.0) * 65 - 18_000.0) for s in grid)
    target = TargetCurve(spot_grid=grid, target_values=y, mode="net_pnl")

    min_oi = 100_000
    fit = fit_continuous_lp(
        chain,
        target,
        LPFitOptions(liquidity_filters=LiquidityFilterConfig(min_open_interest=min_oi)),
    )
    assert fit.success
    for leg in fit.option_legs:
        quote = chain.quote_for_strike(leg.strike)
        oi = quote.open_interest(leg.option_type)
        assert oi is not None and oi >= min_oi
