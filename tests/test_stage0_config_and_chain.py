"""Stage 0 tests: configuration, synthetic option chain, CSV round-trip, and validation."""

from __future__ import annotations

from datetime import date, timedelta
import math
from pathlib import Path

import pytest

from payoff_builder import (
    ContractConfig,
    LiquidityFilterConfig,
    OptionChain,
    OptionQuote,
    TargetCurve,
    ValidationError,
    black_scholes_european,
    default_nifty50_config_path,
    filter_chain_by_liquidity,
    generate_synthetic_chain,
    inspect_option_chain,
    load_app_config,
    read_chain_csv,
    validate_option_chain,
    validate_target_curve,
    write_chain_csv,
)


def test_load_nifty50_config_and_overrides() -> None:
    cfg = load_app_config(default_nifty50_config_path())
    assert cfg.contract.symbol == "NIFTY"
    assert cfg.contract.display_name == "NIFTY 50"
    assert cfg.contract.exchange == "NSE"
    assert cfg.contract.currency == "INR"
    assert cfg.contract.exercise_style == "european"
    assert cfg.contract.lot_size == 65
    assert cfg.contract.strike_step == 50.0
    assert cfg.contract.tick_size == 0.05
    assert cfg.contract.as_of_date == date(2026, 11, 30)

    # Proposed defaults are explicitly marked as proposed and configurable
    assert "proposed" in cfg.proposed_defaults.status
    assert cfg.proposed_defaults.max_legs == 6
    assert cfg.proposed_defaults.draw_mode == "net_pnl"

    # Runtime override works cleanly without mutating original
    overridden = cfg.contract.with_overrides(
        lot_size=75,
        strike_step=100.0,
        tick_size=0.10,
        as_of_date="2027-01-01",
    )
    assert overridden.lot_size == 75
    assert overridden.strike_step == 100.0
    assert overridden.tick_size == 0.10
    assert overridden.as_of_date == date(2027, 1, 1)
    assert cfg.contract.lot_size == 65


def test_contract_config_requires_valid_as_of_date_and_positive_params() -> None:
    with pytest.raises(ValueError, match="as_of_date"):
        ContractConfig(
            symbol="NIFTY",
            display_name="NIFTY 50",
            exchange="NSE",
            currency="INR",
            exercise_style="european",
            lot_size=65,
            strike_step=50.0,
            tick_size=0.05,
            as_of_date="not-a-date",  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="lot_size"):
        ContractConfig(
            symbol="NIFTY",
            display_name="NIFTY 50",
            exchange="NSE",
            currency="INR",
            exercise_style="european",
            lot_size=0,
            strike_step=50.0,
            tick_size=0.05,
            as_of_date=date(2026, 11, 30),
        )


def test_no_hardcoded_nifty_lot_size_in_source() -> None:
    """Guardrail: contract parameters such as lot_size=65 must come from config, not source."""
    src_dir = Path(__file__).resolve().parents[1] / "src" / "payoff_builder"
    for py_file in src_dir.glob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "lot_size = 65" not in text, f"Hardcoded lot_size found in {py_file.name}"
        assert "lot_size: int = 65" not in text, f"Hardcoded default lot_size in {py_file.name}"
        assert "strike_step = 50" not in text, f"Hardcoded strike_step found in {py_file.name}"
        assert "tick_size = 0.05" not in text, f"Hardcoded tick_size found in {py_file.name}"


def test_black_scholes_put_call_parity_and_expiry_limit() -> None:
    spot = 24500.0
    strike = 24600.0
    t = 14 / 365.0
    r = 0.065
    q = 0.012
    iv = 0.14

    call_px, put_px = black_scholes_european(
        spot=spot,
        strike=strike,
        time_to_expiry_years=t,
        risk_free_rate=r,
        dividend_yield=q,
        volatility=iv,
    )
    forward = spot * math.exp((r - q) * t)
    expected_diff = math.exp(-r * t) * (forward - strike)
    assert math.isclose(call_px - put_px, expected_diff, abs_tol=1e-8)

    # At T = 0, equals exact intrinsic value
    c0, p0 = black_scholes_european(
        spot=24700.0,
        strike=24500.0,
        time_to_expiry_years=0.0,
        risk_free_rate=r,
        dividend_yield=q,
        volatility=iv,
    )
    assert c0 == 200.0
    assert p0 == 0.0


def test_synthetic_chain_generation_and_properties() -> None:
    cfg = load_app_config(default_nifty50_config_path())
    chain = generate_synthetic_chain(cfg.contract, cfg.proposed_defaults.synthetic_chain)

    report = validate_option_chain(chain, strict_strike_step=True, strict_tick_size=True)
    assert report.is_valid
    assert chain.is_synthetic is True
    assert len(chain.quotes) > 40
    assert chain.futures_bid <= chain.futures_ask

    # Strikes strictly increasing by contract.strike_step
    strikes = chain.strikes
    for a, b in zip(strikes, strikes[1:]):
        assert math.isclose(b - a, cfg.contract.strike_step, abs_tol=1e-6)

    # Bid <= Ask, non-negative, and monotonic option mid prices across strikes
    call_mids = []
    put_mids = []
    for q in chain.quotes:
        assert q.call_bid is not None and q.call_ask is not None
        assert q.put_bid is not None and q.put_ask is not None
        assert 0.0 <= q.call_bid <= q.call_ask
        assert 0.0 <= q.put_bid <= q.put_ask
        call_mids.append(q.mid("call"))
        put_mids.append(q.mid("put"))

    for a, b in zip(call_mids, call_mids[1:]):
        assert b <= a + cfg.contract.tick_size  # calls decrease as strike increases
    for a, b in zip(put_mids, put_mids[1:]):
        assert b >= a - cfg.contract.tick_size  # puts increase as strike increases

    # Changing contract.strike_step and tick_size dynamically changes generated chain
    alt_contract = cfg.contract.with_overrides(strike_step=100.0, tick_size=0.25)
    alt_chain = generate_synthetic_chain(alt_contract, cfg.proposed_defaults.synthetic_chain)
    for a, b in zip(alt_chain.strikes, alt_chain.strikes[1:]):
        assert math.isclose(b - a, 100.0, abs_tol=1e-6)
    for q in alt_chain.quotes:
        assert math.isclose(q.call_ask / 0.25, round(q.call_ask / 0.25), abs_tol=1e-6)


def test_sample_csv_exists_and_round_trips(tmp_path: Path) -> None:
    cfg = load_app_config(default_nifty50_config_path())
    chain = generate_synthetic_chain(cfg.contract, cfg.proposed_defaults.synthetic_chain)

    csv_path = tmp_path / "roundtrip_chain.csv"
    write_chain_csv(chain, csv_path)
    loaded = read_chain_csv(csv_path)

    assert loaded.contract.symbol == chain.contract.symbol
    assert loaded.contract.lot_size == chain.contract.lot_size
    assert loaded.spot == chain.spot
    assert loaded.futures_bid == chain.futures_bid
    assert loaded.futures_ask == chain.futures_ask
    assert loaded.expiry_date == chain.expiry_date
    assert loaded.quotes == chain.quotes

    # Explicit ContractConfig override when reading CSV
    custom_contract = cfg.contract.with_overrides(lot_size=25)
    loaded_override = read_chain_csv(csv_path, contract=custom_contract)
    assert loaded_override.contract.lot_size == 25

    # Bundled sample CSV in data/ loads and validates cleanly
    sample_csv = Path(__file__).resolve().parents[1] / "data" / "sample_nifty50_chain.csv"
    assert sample_csv.exists(), "Sample synthetic NIFTY 50 CSV should exist in data/"
    sample_chain = read_chain_csv(sample_csv)
    assert validate_option_chain(sample_chain, strict_strike_step=True, strict_tick_size=True).is_valid


def _make_valid_chain() -> OptionChain:
    cfg = load_app_config(default_nifty50_config_path())
    return OptionChain(
        contract=cfg.contract,
        spot=24500.0,
        forward=24550.0,
        futures_bid=24549.0,
        futures_ask=24551.0,
        expiry_date=date(2026, 12, 14),
        as_of_date=date(2026, 11, 30),
        quotes=(
            OptionQuote(24400.0, 290.0, 292.0, 140.0, 142.0, call_oi=50000, put_oi=60000),
            OptionQuote(24500.0, 220.0, 222.0, 170.0, 172.0, call_oi=80000, put_oi=90000),
            OptionQuote(24600.0, 160.0, 162.0, 210.0, 212.0, call_oi=0, put_oi=0),
        ),
        is_synthetic=True,
    )


def test_validation_rejects_unsorted_missing_inverted_and_negative_quotes() -> None:
    base = _make_valid_chain()

    # Unsorted strikes
    unsorted = OptionChain(**{**base.__dict__, "quotes": (base.quotes[1], base.quotes[0])})
    with pytest.raises(ValidationError, match="unsorted"):
        validate_option_chain(unsorted)

    # Duplicate strikes
    dup = OptionChain(**{**base.__dict__, "quotes": (base.quotes[0], base.quotes[0])})
    with pytest.raises(ValidationError, match="duplicate"):
        validate_option_chain(dup)

    # Missing bid or ask
    missing = OptionChain(
        **{
            **base.__dict__,
            "quotes": (OptionQuote(24500.0, None, 222.0, 170.0, 172.0),),
        }
    )
    with pytest.raises(ValidationError, match="missing bid or ask"):
        validate_option_chain(missing)

    # Bid greater than ask
    inverted = OptionChain(
        **{
            **base.__dict__,
            "quotes": (OptionQuote(24500.0, 225.0, 220.0, 170.0, 172.0),),
        }
    )
    with pytest.raises(ValidationError, match="greater than ask"):
        validate_option_chain(inverted)

    # Negative price
    negative = OptionChain(
        **{
            **base.__dict__,
            "quotes": (OptionQuote(24500.0, -1.0, 220.0, 170.0, 172.0),),
        }
    )
    with pytest.raises(ValidationError, match="negative price"):
        validate_option_chain(negative)

    # Expiry before as_of_date
    expired = OptionChain(**{**base.__dict__, "expiry_date": base.as_of_date - timedelta(days=1)})
    with pytest.raises(ValidationError, match="precedes"):
        validate_option_chain(expired)


def test_zero_liquidity_warning_and_liquidity_filter() -> None:
    chain = _make_valid_chain()
    report = inspect_option_chain(chain)
    assert report.is_valid
    assert any("zero open interest" in w for w in report.warnings)

    filtered, removed = filter_chain_by_liquidity(
        chain,
        LiquidityFilterConfig(min_open_interest=1000, max_spread_abs=5.0),
    )
    assert removed == [24600.0]
    assert filtered.strikes == (24400.0, 24500.0)

    # Overly strict filter leaves zero strikes and reports clearly
    with pytest.raises(ValidationError, match="No strikes remained"):
        filter_chain_by_liquidity(chain, LiquidityFilterConfig(min_open_interest=1_000_000))


def test_target_curve_validation_catches_gaps_unsorted_and_vertical_jumps() -> None:
    # Valid smooth curve
    valid = TargetCurve(
        spot_grid=(23000.0, 23500.0, 24000.0, 24500.0, 25000.0),
        target_values=(-2000.0, -1000.0, 1000.0, 3000.0, 1000.0),
    )
    assert validate_target_curve(valid).is_valid

    # Vertical jump (same S, different target value)
    vertical_jump = TargetCurve(
        spot_grid=(23500.0, 24000.0, 24000.0, 24500.0),
        target_values=(-1000.0, -1000.0, 5000.0, 5000.0),
    )
    with pytest.raises(ValidationError, match="vertical jump"):
        validate_target_curve(vertical_jump)

    # Near-vertical jump (tiny dx, big dy)
    near_vertical = TargetCurve(
        spot_grid=(23500.0, 24000.0, 24000.0 + 1e-8, 24500.0),
        target_values=(-1000.0, -1000.0, 5000.0, 5000.0),
    )
    with pytest.raises(ValidationError, match="vertical jump"):
        validate_target_curve(near_vertical)

    # Gap in drawn curve
    gapped = TargetCurve(
        spot_grid=(23000.0, 23100.0, 23200.0, 24800.0, 24900.0),
        target_values=(0.0, 100.0, 200.0, 300.0, 400.0),
    )
    with pytest.raises(ValidationError, match="gap"):
        validate_target_curve(gapped)

    # Unsorted S
    unsorted = TargetCurve(
        spot_grid=(23000.0, 24000.0, 23500.0),
        target_values=(0.0, 100.0, 200.0),
    )
    with pytest.raises(ValidationError, match="unsorted"):
        validate_target_curve(unsorted)
