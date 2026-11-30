"""Stage 1 tests: analytical expiry payoff engine, costs, tails, break-evens, properties."""

from __future__ import annotations

from datetime import date
import math
import random

import numpy as np
import pytest

from payoff_builder import (
    ChargesConfig,
    ContractConfig,
    LinearLeg,
    LiquidityFilterConfig,
    OptionChain,
    OptionLeg,
    OptionQuote,
    PricedBasket,
    PricedLinearLeg,
    PricedOptionLeg,
    ValidationError,
    analyze_basket,
    default_nifty50_config_path,
    evaluate_gross_payoff_scalar,
    evaluate_net_pnl_scalar,
    evaluate_on_grid,
    generate_synthetic_chain,
    load_app_config,
    price_basket_from_chain,
)


def _contract(lot_size: int | None = None) -> ContractConfig:
    cfg = load_app_config(default_nifty50_config_path())
    if lot_size is None:
        return cfg.contract
    return cfg.contract.with_overrides(lot_size=lot_size)


def _hand_chain(contract: ContractConfig | None = None) -> OptionChain:
    """Clean chain with explicit bid/ask spreads for hand-computed tests."""
    c = contract or _contract()
    return OptionChain(
        contract=c,
        spot=24500.0,
        forward=24550.0,
        futures_bid=24548.0,
        futures_ask=24552.0,
        expiry_date=date(2026, 12, 14),
        as_of_date=date(2026, 11, 30),
        quotes=(
            OptionQuote(24000.0, 620.0, 625.0, 60.0, 64.0, call_oi=40000, put_oi=80000),
            OptionQuote(24200.0, 450.0, 455.0, 95.0, 100.0, call_oi=50000, put_oi=90000),
            OptionQuote(24400.0, 300.0, 305.0, 145.0, 150.0, call_oi=70000, put_oi=95000),
            OptionQuote(24500.0, 235.0, 240.0, 185.0, 190.0, call_oi=120000, put_oi=130000),
            OptionQuote(24600.0, 180.0, 185.0, 230.0, 235.0, call_oi=110000, put_oi=85000),
            OptionQuote(24800.0, 100.0, 105.0, 350.0, 355.0, call_oi=95000, put_oi=45000),
            OptionQuote(25000.0, 50.0, 54.0, 500.0, 506.0, call_oi=85000, put_oi=30000),
        ),
        is_synthetic=True,
    )


def test_single_leg_long_call() -> None:
    chain = _hand_chain()
    lot = chain.contract.lot_size
    basket = price_basket_from_chain(chain, option_legs=[OptionLeg("call", 24500.0, +1)])
    assert basket.option_legs[0].quote_side == "ask"
    assert basket.option_legs[0].entry_price == 240.0  # ask, not bid or mid

    res = analyze_basket(basket)
    assert res.cost.total_entry_cost == pytest.approx(lot * 240.0)
    assert evaluate_gross_payoff_scalar(basket, 24000.0) == pytest.approx(0.0)
    assert evaluate_gross_payoff_scalar(basket, 24500.0) == pytest.approx(0.0)
    assert evaluate_gross_payoff_scalar(basket, 25000.0) == pytest.approx(lot * 500.0)
    assert evaluate_net_pnl_scalar(basket, 25000.0) == pytest.approx(lot * (500.0 - 240.0))

    assert res.tails.left_tail_slope == pytest.approx(0.0)
    assert res.tails.right_tail_slope == pytest.approx(float(lot))
    assert not res.is_max_loss_unlimited
    assert res.max_loss == pytest.approx(lot * 240.0)
    assert res.is_max_profit_unlimited
    assert math.isinf(res.max_profit)
    assert res.break_evens == pytest.approx((24740.0,))
    assert len(res.kinks) == 1
    assert res.kinks[0].strike == 24500.0
    assert res.margin_computed is False
    assert "Margin not computed" in res.margin_note


def test_single_leg_long_put() -> None:
    chain = _hand_chain()
    lot = chain.contract.lot_size
    basket = price_basket_from_chain(chain, option_legs=[OptionLeg("put", 24500.0, +1)])
    assert basket.option_legs[0].entry_price == 190.0  # ask

    res = analyze_basket(basket)
    assert evaluate_gross_payoff_scalar(basket, 24000.0) == pytest.approx(lot * 500.0)
    assert evaluate_gross_payoff_scalar(basket, 24500.0) == pytest.approx(0.0)
    assert evaluate_gross_payoff_scalar(basket, 25000.0) == pytest.approx(0.0)

    assert res.tails.left_tail_slope == pytest.approx(-float(lot))
    assert res.tails.right_tail_slope == pytest.approx(0.0)
    assert not res.is_max_loss_unlimited
    assert not res.is_max_profit_unlimited
    assert res.max_loss == pytest.approx(lot * 190.0)
    assert res.max_profit == pytest.approx(lot * (24500.0 - 190.0))
    assert res.tails.net_pnl_at_zero == pytest.approx(lot * (24500.0 - 190.0))
    assert res.break_evens == pytest.approx((24310.0,))


def test_single_leg_short_call_reports_unbounded_loss() -> None:
    chain = _hand_chain()
    lot = chain.contract.lot_size
    basket = price_basket_from_chain(chain, option_legs=[OptionLeg("call", 24500.0, -1)])
    assert basket.option_legs[0].quote_side == "bid"
    assert basket.option_legs[0].entry_price == 235.0  # bid

    res = analyze_basket(basket, window=(22000.0, 27000.0))
    assert res.cost.total_entry_cost == pytest.approx(-lot * 235.0)
    assert evaluate_net_pnl_scalar(basket, 24000.0) == pytest.approx(lot * 235.0)
    assert evaluate_net_pnl_scalar(basket, 24500.0) == pytest.approx(lot * 235.0)
    assert evaluate_net_pnl_scalar(basket, 25000.0) == pytest.approx(lot * (235.0 - 500.0))

    assert res.tails.right_tail_slope == pytest.approx(-float(lot))
    assert res.tails.right_tail_unbounded_loss is True
    assert res.is_max_loss_unlimited is True
    assert math.isinf(res.max_loss)
    assert res.min_net_pnl == -math.inf
    assert res.max_profit == pytest.approx(lot * 235.0)
    assert res.break_evens == pytest.approx((24735.0,))
    assert any("Unlimited loss" in w for w in res.tails.warnings)
    assert res.window_summary is not None
    assert res.window_summary.global_loss_exceeds_window is True
    assert "UNLIMITED loss" in res.window_summary.note
    assert res.basket.requires_margin is True
    assert "Margin not computed" in res.margin_note


def test_single_leg_short_put_checks_left_tail_and_s_zero() -> None:
    chain = _hand_chain()
    lot = chain.contract.lot_size
    basket = price_basket_from_chain(chain, option_legs=[OptionLeg("put", 24500.0, -1)])
    assert basket.option_legs[0].entry_price == 185.0  # bid

    res = analyze_basket(basket, window=(23000.0, 26000.0))
    assert res.tails.left_tail_slope == pytest.approx(float(lot))
    assert res.tails.left_tail_adverse is True
    assert res.tails.right_tail_slope == pytest.approx(0.0)
    assert not res.is_max_loss_unlimited  # S >= 0 bounds equity index downside
    assert res.tails.net_pnl_at_zero == pytest.approx(-lot * (24500.0 - 185.0))
    assert res.max_loss == pytest.approx(lot * (24500.0 - 185.0))
    assert res.max_profit == pytest.approx(lot * 185.0)
    assert res.break_evens == pytest.approx((24315.0,))
    assert any("Adverse left-tail slope" in w for w in res.tails.warnings)
    assert res.window_summary is not None
    assert res.window_summary.global_loss_exceeds_window is True


def test_single_linear_leg_long_and_short() -> None:
    chain = _hand_chain()
    lot = chain.contract.lot_size

    # Long 1 lot futures -> priced at futures_ask (24552.0)
    long_fut = price_basket_from_chain(chain, linear_legs=[LinearLeg(+1, label="NIFTY_FUT")])
    assert long_fut.linear_legs[0].entry_price == 24552.0
    assert long_fut.linear_legs[0].quote_side == "ask"
    res_l = analyze_basket(long_fut)
    assert evaluate_net_pnl_scalar(long_fut, 24000.0) == pytest.approx(lot * (24000.0 - 24552.0))
    assert evaluate_net_pnl_scalar(long_fut, 24552.0) == pytest.approx(0.0)
    assert evaluate_net_pnl_scalar(long_fut, 25000.0) == pytest.approx(lot * (25000.0 - 24552.0))
    assert res_l.tails.left_tail_slope == pytest.approx(float(lot))
    assert res_l.tails.right_tail_slope == pytest.approx(float(lot))
    assert res_l.max_loss == pytest.approx(lot * 24552.0)  # at S = 0
    assert res_l.is_max_profit_unlimited is True
    assert res_l.break_evens == pytest.approx((24552.0,))
    assert res_l.kinks == ()

    # Short 1 lot futures -> priced at futures_bid (24548.0), unbounded right-tail loss
    short_fut = price_basket_from_chain(chain, linear_legs=[LinearLeg(-1, label="NIFTY_FUT")])
    assert short_fut.linear_legs[0].entry_price == 24548.0
    assert short_fut.linear_legs[0].quote_side == "bid"
    res_s = analyze_basket(short_fut)
    assert res_s.tails.right_tail_slope == pytest.approx(-float(lot))
    assert res_s.is_max_loss_unlimited is True
    assert res_s.max_profit == pytest.approx(lot * 24548.0)  # at S = 0
    assert res_s.break_evens == pytest.approx((24548.0,))


def test_bull_call_spread_matches_hand_calculation() -> None:
    chain = _hand_chain()
    lot = chain.contract.lot_size
    # Long 24400C @ ask 305, Short 24800C @ bid 100 -> debit = 205, width = 400
    basket = price_basket_from_chain(
        chain,
        option_legs=[
            OptionLeg("call", 24400.0, +1),
            OptionLeg("call", 24800.0, -1),
        ],
    )
    res = analyze_basket(basket)
    assert res.cost.total_entry_cost == pytest.approx(lot * 205.0)
    assert res.tails.left_tail_slope == pytest.approx(0.0)
    assert res.tails.right_tail_slope == pytest.approx(0.0)
    assert not res.is_max_loss_unlimited
    assert not res.is_max_profit_unlimited
    assert res.max_loss == pytest.approx(lot * 205.0)
    assert res.max_profit == pytest.approx(lot * (400.0 - 205.0))
    assert res.break_evens == pytest.approx((24400.0 + 205.0,))
    assert [k.strike for k in res.kinks] == [24400.0, 24800.0]


def test_covered_call_spread_vs_naked_short_call() -> None:
    """Short call covered by higher long call has finite max loss; uncovered has infinite."""
    chain = _hand_chain()
    lot = chain.contract.lot_size
    # Bear call credit spread: Short 24600C @ bid 180, Long 24800C @ ask 105 -> credit = 75
    covered = price_basket_from_chain(
        chain,
        option_legs=[
            OptionLeg("call", 24600.0, -1),
            OptionLeg("call", 24800.0, +1),
        ],
    )
    res = analyze_basket(covered)
    assert not res.is_max_loss_unlimited
    assert res.tails.right_tail_slope == pytest.approx(0.0)
    assert res.max_profit == pytest.approx(lot * 75.0)
    assert res.max_loss == pytest.approx(lot * (200.0 - 75.0))
    assert res.break_evens == pytest.approx((24675.0,))


def test_long_straddle_matches_hand_calculation() -> None:
    chain = _hand_chain()
    lot = chain.contract.lot_size
    # Long 24500C @ ask 240, Long 24500P @ ask 190 -> total debit = 430
    basket = price_basket_from_chain(
        chain,
        option_legs=[
            OptionLeg("call", 24500.0, +1),
            OptionLeg("put", 24500.0, +1),
        ],
    )
    res = analyze_basket(basket)
    assert res.cost.total_entry_cost == pytest.approx(lot * 430.0)
    assert res.max_loss == pytest.approx(lot * 430.0)
    assert res.is_max_profit_unlimited is True
    assert res.tails.left_tail_slope == pytest.approx(-float(lot))
    assert res.tails.right_tail_slope == pytest.approx(float(lot))
    assert res.break_evens == pytest.approx((24500.0 - 430.0, 24500.0 + 430.0))
    assert len(res.kinks) == 1
    assert res.kinks[0].slope_change == pytest.approx(2.0 * lot)


def test_iron_condor_matches_hand_calculation() -> None:
    chain = _hand_chain()
    lot = chain.contract.lot_size
    # Long 24000P @ ask 64, Short 24200P @ bid 95
    # Short 24800C @ bid 100, Long 25000C @ ask 54
    # Net credit = (95 + 100) - (64 + 54) = 77; wing width = 200
    basket = price_basket_from_chain(
        chain,
        option_legs=[
            OptionLeg("put", 24000.0, +1),
            OptionLeg("put", 24200.0, -1),
            OptionLeg("call", 24800.0, -1),
            OptionLeg("call", 25000.0, +1),
        ],
    )
    res = analyze_basket(basket)
    assert res.cost.total_entry_cost == pytest.approx(-lot * 77.0)
    assert res.tails.left_tail_slope == pytest.approx(0.0)
    assert res.tails.right_tail_slope == pytest.approx(0.0)
    assert not res.is_max_loss_unlimited
    assert not res.is_max_profit_unlimited
    assert res.max_profit == pytest.approx(lot * 77.0)
    assert res.max_loss == pytest.approx(lot * (200.0 - 77.0))
    assert res.break_evens == pytest.approx((24200.0 - 77.0, 24800.0 + 77.0))
    assert [k.strike for k in res.kinks] == [24000.0, 24200.0, 24800.0, 25000.0]


def test_long_call_butterfly_matches_hand_calculation() -> None:
    chain = _hand_chain()
    lot = chain.contract.lot_size
    # Long 1x 24200C @ ask 455, Short 2x 24500C @ bid 235, Long 1x 24800C @ ask 105
    # Net debit = 455 - 2*235 + 105 = 90; wing width = 300
    basket = price_basket_from_chain(
        chain,
        option_legs=[
            OptionLeg("call", 24200.0, +1),
            OptionLeg("call", 24500.0, -2),
            OptionLeg("call", 24800.0, +1),
        ],
    )
    res = analyze_basket(basket)
    assert res.cost.total_entry_cost == pytest.approx(lot * 90.0)
    assert res.tails.left_tail_slope == pytest.approx(0.0)
    assert res.tails.right_tail_slope == pytest.approx(0.0)
    assert res.max_loss == pytest.approx(lot * 90.0)
    assert res.max_profit == pytest.approx(lot * (300.0 - 90.0))
    assert res.break_evens == pytest.approx((24200.0 + 90.0, 24800.0 - 90.0))
    assert [k.strike for k in res.kinks] == [24200.0, 24500.0, 24800.0]


def test_round_trip_at_nonzero_spread_has_negative_net_value() -> None:
    chain = _hand_chain()
    lot = chain.contract.lot_size

    # Option round trip: buy 1 lot 24500C @ ask (240) and sell 1 lot 24500C @ bid (235)
    opt_rt = price_basket_from_chain(
        chain,
        option_legs=[
            OptionLeg("call", 24500.0, +1),
            OptionLeg("call", 24500.0, -1),
        ],
    )
    res_opt = analyze_basket(opt_rt, spot_grid=[22000.0, 24500.0, 27000.0])
    expected_spread_loss = -lot * (240.0 - 235.0)
    assert res_opt.cost.total_entry_cost == pytest.approx(-expected_spread_loss)
    assert res_opt.kinks == ()
    assert res_opt.break_evens == ()
    assert res_opt.grid_evaluation is not None
    for val in res_opt.grid_evaluation.net_pnl:
        assert val == pytest.approx(expected_spread_loss)
        assert val < 0.0

    # Futures round trip: buy 1 lot @ futures_ask (24552) and sell 1 lot @ futures_bid (24548)
    fut_rt = price_basket_from_chain(
        chain,
        linear_legs=[LinearLeg(+1), LinearLeg(-1)],
    )
    res_fut = analyze_basket(fut_rt, spot_grid=[22000.0, 24550.0, 27000.0])
    expected_fut_loss = -lot * (24552.0 - 24548.0)
    assert res_fut.grid_evaluation is not None
    for val in res_fut.grid_evaluation.net_pnl:
        assert val == pytest.approx(expected_fut_loss)
        assert val < 0.0


def test_configurable_charges_and_explicit_cash_offset() -> None:
    cfg = load_app_config(default_nifty50_config_path())
    chain = _hand_chain(cfg.contract)
    lot = cfg.contract.lot_size

    # Default config keeps charges at 0 (user preference: keep simple)
    assert cfg.proposed_defaults.charges.brokerage_per_leg_flat == 0.0
    assert cfg.proposed_defaults.window_pct_around_spot == 0.05

    # Explicit non-zero configurable charges schedule still works accurately
    charges = ChargesConfig(
        as_of_date=date(2026, 11, 30),
        brokerage_per_leg_flat=20.0,
        option_buy_turnover_rate=0.0005,
        option_sell_turnover_rate=0.0015,
        linear_buy_turnover_rate=0.0001,
        linear_sell_turnover_rate=0.0002,
        gst_rate_on_brokerage=0.18,
    )
    basket = price_basket_from_chain(
        chain,
        option_legs=[OptionLeg("call", 24500.0, +1)],
        charges=charges,
    )
    res = analyze_basket(basket)
    expected_charge = (
        charges.brokerage_per_leg_flat * (1.0 + charges.gst_rate_on_brokerage)
        + lot * 240.0 * charges.option_buy_turnover_rate
    )
    assert res.cost.estimated_charges == pytest.approx(expected_charge)
    assert res.cost.total_entry_cost == pytest.approx(lot * 240.0 + expected_charge)
    assert res.max_loss == pytest.approx(lot * 240.0 + expected_charge)
    assert res.break_evens == pytest.approx((24500.0 + 240.0 + expected_charge / lot,))

    # Explicit cash offset (undiscounted df=1.0): shifts gross payoff and cost equally, net P&L unchanged
    with_cash = price_basket_from_chain(
        chain,
        option_legs=[OptionLeg("call", 24500.0, +1)],
        cash_offset=10_000.0,
        cash_discount_factor=1.0,
    )
    without_cash = price_basket_from_chain(
        chain,
        option_legs=[OptionLeg("call", 24500.0, +1)],
    )
    res_c = analyze_basket(with_cash)
    res_nc = analyze_basket(without_cash)
    assert res_c.cost.cash_offset_cost == pytest.approx(10_000.0)
    assert evaluate_gross_payoff_scalar(with_cash, 24500.0) == pytest.approx(10_000.0)
    assert evaluate_net_pnl_scalar(with_cash, 24500.0) == pytest.approx(
        evaluate_net_pnl_scalar(without_cash, 24500.0)
    )
    assert res_c.break_evens == pytest.approx(res_nc.break_evens)


def test_lot_size_comes_from_config_and_scales_outputs() -> None:
    c_65 = _contract(lot_size=65)
    c_130 = _contract(lot_size=130)

    legs = [OptionLeg("call", 24400.0, +1), OptionLeg("call", 24800.0, -1)]
    b_65 = price_basket_from_chain(_hand_chain(c_65), option_legs=legs)
    b_130 = price_basket_from_chain(_hand_chain(c_130), option_legs=legs)

    r_65 = analyze_basket(b_65)
    r_130 = analyze_basket(b_130)

    assert r_130.cost.total_entry_cost == pytest.approx(2.0 * r_65.cost.total_entry_cost)
    assert r_130.max_loss == pytest.approx(2.0 * r_65.max_loss)
    assert r_130.max_profit == pytest.approx(2.0 * r_65.max_profit)
    assert r_130.kinks[0].slope_right == pytest.approx(2.0 * r_65.kinks[0].slope_right)
    assert r_130.break_evens == pytest.approx(r_65.break_evens)


def test_integer_lots_enforced_no_fractional_quantities() -> None:
    with pytest.raises(ValueError, match="integer"):
        OptionLeg("call", 24500.0, 1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="integer"):
        OptionLeg("call", 24500.0, 0)
    with pytest.raises(ValueError, match="integer"):
        OptionLeg("call", 24500.0, True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="integer"):
        LinearLeg(-0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="integer"):
        PricedOptionLeg("put", 24500.0, 2.0, 150.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="integer"):
        PricedLinearLeg(0, 24500.0)

    # Quote side mismatch is also rejected
    with pytest.raises(ValueError, match="quote_side"):
        PricedOptionLeg("call", 24500.0, +1, 240.0, quote_side="bid")
    with pytest.raises(ValueError, match="quote_side"):
        PricedOptionLeg("call", 24500.0, -1, 235.0, quote_side="ask")


def test_liquidity_filter_enforced_during_pricing() -> None:
    chain = _hand_chain()
    with pytest.raises(ValidationError, match="failed liquidity filters"):
        price_basket_from_chain(
            chain,
            option_legs=[OptionLeg("put", 25000.0, +1)],  # put_oi=30000
            liquidity_filters=LiquidityFilterConfig(min_open_interest=50000),
        )


def test_property_check_net_pnl_equals_independent_sum_of_legs_minus_cost() -> None:
    """Property check: grid net P&L equals independent leg-by-leg payoff sum minus cost."""
    cfg = load_app_config(default_nifty50_config_path())
    chain = generate_synthetic_chain(cfg.contract, cfg.proposed_defaults.synthetic_chain)
    charges = ChargesConfig(
        as_of_date=date(2026, 11, 30),
        brokerage_per_leg_flat=20.0,
        option_buy_turnover_rate=0.0005,
        option_sell_turnover_rate=0.0015,
        linear_buy_turnover_rate=0.0001,
        linear_sell_turnover_rate=0.0002,
        gst_rate_on_brokerage=0.18,
    )
    rng = random.Random(20261130)
    strikes = list(chain.strikes)
    grid = np.linspace(0.0, chain.spot * 1.4, 71)

    for _ in range(25):
        n_opt = rng.randint(1, 6)
        opt_legs = [
            OptionLeg(
                option_type=rng.choice(("call", "put")),
                strike=rng.choice(strikes),
                quantity=rng.choice((-3, -2, -1, 1, 2, 3)),
            )
            for _ in range(n_opt)
        ]
        lin_legs = [LinearLeg(rng.choice((-2, -1, 1, 2)))] if rng.random() < 0.5 else []
        cash_offset = rng.uniform(-5000.0, 5000.0)

        basket = price_basket_from_chain(
            chain,
            option_legs=opt_legs,
            linear_legs=lin_legs,
            charges=charges,
            cash_offset=cash_offset,
        )
        analysis = analyze_basket(basket, spot_grid=grid)
        assert analysis.grid_evaluation is not None

        # Independently recompute cost and payoff at every grid point
        lot = basket.contract.lot_size
        brok = charges.brokerage_per_leg_flat * (1.0 + charges.gst_rate_on_brokerage)
        indep_cost = cash_offset * basket.cash_discount_factor
        for leg in basket.option_legs:
            indep_cost += lot * leg.quantity * leg.entry_price
            rate = (
                charges.option_buy_turnover_rate
                if leg.quantity > 0
                else charges.option_sell_turnover_rate
            )
            indep_cost += brok + abs(leg.quantity) * lot * leg.entry_price * rate
        for leg in basket.linear_legs:
            rate = (
                charges.linear_buy_turnover_rate
                if leg.quantity > 0
                else charges.linear_sell_turnover_rate
            )
            indep_cost += brok + abs(leg.quantity) * lot * leg.entry_price * rate

        assert analysis.cost.total_entry_cost == pytest.approx(indep_cost, abs=1e-7)

        for idx, s in enumerate(grid):
            indep_gross = cash_offset
            for leg in basket.option_legs:
                if leg.option_type == "call":
                    indep_gross += lot * leg.quantity * max(float(s) - leg.strike, 0.0)
                else:
                    indep_gross += lot * leg.quantity * max(leg.strike - float(s), 0.0)
            for leg in basket.linear_legs:
                indep_gross += lot * leg.quantity * (float(s) - leg.entry_price)

            indep_net = indep_gross - indep_cost
            assert analysis.grid_evaluation.gross_payoff[idx] == pytest.approx(indep_gross, abs=1e-6)
            assert analysis.grid_evaluation.net_pnl[idx] == pytest.approx(indep_net, abs=1e-6)

        # Every reported point break-even must evaluate to net P&L == 0
        for be in analysis.break_evens:
            assert be >= 0.0
            assert evaluate_net_pnl_scalar(basket, be, analysis.cost) == pytest.approx(0.0, abs=1e-5)

        # Analytical min/max must bound every grid point
        if not analysis.is_max_loss_unlimited:
            assert analysis.min_net_pnl <= min(analysis.grid_evaluation.net_pnl) + 1e-6
        if not analysis.is_max_profit_unlimited:
            assert analysis.max_net_pnl >= max(analysis.grid_evaluation.net_pnl) - 1e-6


def test_covered_call_with_linear_leg_and_synthetic_forward_kink_cancellation() -> None:
    chain = _hand_chain()
    lot = chain.contract.lot_size

    # Covered call: Long 1 futures @ ask (24552) + Short 1 24800C @ bid (100)
    cc = price_basket_from_chain(
        chain,
        option_legs=[OptionLeg("call", 24800.0, -1)],
        linear_legs=[LinearLeg(+1, label="NIFTY_FUT")],
    )
    res_cc = analyze_basket(cc)
    assert res_cc.tails.left_tail_slope == pytest.approx(float(lot))
    assert res_cc.tails.right_tail_slope == pytest.approx(0.0)
    assert not res_cc.is_max_loss_unlimited
    assert not res_cc.is_max_profit_unlimited
    assert res_cc.max_profit == pytest.approx(lot * ((24800.0 - 24552.0) + 100.0))
    assert res_cc.max_loss == pytest.approx(lot * (24552.0 - 100.0))
    assert res_cc.break_evens == pytest.approx((24452.0,))

    # Synthetic forward: Long 1 24500C @ ask (240) + Short 1 24500P @ bid (185) -> net debit 55
    # Slope is +lot both below and above 24500, so zero kink at 24500!
    synth_fwd = price_basket_from_chain(
        chain,
        option_legs=[
            OptionLeg("call", 24500.0, +1),
            OptionLeg("put", 24500.0, -1),
        ],
    )
    res_sf = analyze_basket(synth_fwd)
    assert res_sf.kinks == ()
    assert res_sf.tails.left_tail_slope == pytest.approx(float(lot))
    assert res_sf.tails.right_tail_slope == pytest.approx(float(lot))
    assert res_sf.break_evens == pytest.approx((24555.0,))


def test_empty_basket_and_breakeven_on_kink() -> None:
    contract = _contract()
    lot = contract.lot_size

    # Empty basket: flat zero everywhere on [0, +inf)
    empty = PricedBasket(contract=contract)
    res_empty = analyze_basket(empty)
    assert res_empty.max_loss == pytest.approx(0.0)
    assert res_empty.max_profit == pytest.approx(0.0)
    assert res_empty.break_evens == ()
    assert res_empty.flat_zero_intervals == ((0.0, None),)

    # Break-even landing exactly on a kink (Short 24500C @ 100, Long 24600C @ 0 -> flat +100 below 24500, hits 0 at 24600, flat 0 above 24600)
    flat_right_zero = PricedBasket(
        contract=contract,
        option_legs=(
            PricedOptionLeg("call", 24500.0, -1, 100.0, quote_side="bid"),
            PricedOptionLeg("call", 24600.0, +1, 0.0, quote_side="ask"),
        ),
    )
    res_frz = analyze_basket(flat_right_zero)
    assert res_frz.max_profit == pytest.approx(lot * 100.0)
    assert res_frz.max_loss == pytest.approx(0.0)
    assert res_frz.flat_zero_intervals == ((24600.0, None),)
    assert res_frz.break_evens == ()

