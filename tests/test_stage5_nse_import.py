"""Stage 5 tests: real NSE Option Chain CSV importer, messy-row cleaning, CLI, and chain.json."""

from __future__ import annotations

from datetime import date
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from payoff_builder import (
    ContractConfig,
    MILPFitOptions,
    OptionChain,
    OptionLeg,
    OptionQuote,
    TargetCurve,
    ValidationError,
    analyze_basket,
    default_nifty50_config_path,
    fit_integer_milp,
    import_nse_option_chain_csv,
    load_app_config,
    parse_indian_float,
    parse_indian_int,
    price_basket_from_chain,
    validate_option_chain,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_NSE_CSV = REPO_ROOT / "data" / "nse_nifty50_chain.csv"
GENERATED_CHAIN_JSON = REPO_ROOT / "web" / "public" / "chain.json"
IMPORT_SCRIPT = REPO_ROOT / "scripts" / "import_nse_csv.py"

NSE_HEADER_LINE_1 = "CALLS,NO TEXT,PUTS"
NSE_HEADER_LINE_2 = (
    "NO TEXT,OI,CHNG IN OI,VOLUME,IV,LTP,CHNG,BID QTY,BID,ASK,ASK QTY,"
    "STRIKE,BID QTY,BID,ASK,ASK QTY,CHNG,LTP,IV,VOLUME,CHNG IN OI,OI,NO TEXT"
)


def _nse_row(
    *,
    strike: str,
    c_bid: str,
    c_ask: str,
    p_bid: str,
    p_ask: str,
    c_oi: str = '"10,000"',
    c_vol: str = '"1,500"',
    c_iv: str = "14.10",
    p_iv: str = "14.70",
    p_vol: str = '"1,800"',
    p_oi: str = '"12,000"',
) -> str:
    return (
        f",{c_oi},-,{c_vol},{c_iv},-,0,65,{c_bid},{c_ask},65,"
        f"{strike},65,{p_bid},{p_ask},65,0,-,{p_iv},{p_vol},-,{p_oi},"
    )


def test_parse_indian_number_formats_and_missing_tokens() -> None:
    assert parse_indian_int('"1,12,652"'.strip('"')) == 112652
    assert parse_indian_int("1,05,890") == 105890
    assert parse_indian_int("-1,084") == -1084
    assert parse_indian_float("25,700.00") == 25700.0
    assert parse_indian_float("9,947.05") == 9947.05
    assert parse_indian_float(" 12,34,567.85 ") == 1234567.85

    for missing in (None, "", "   ", "-", "--", "N/A"):
        assert parse_indian_float(missing) is None
        assert parse_indian_int(missing) is None

    with pytest.raises(ValueError):
        parse_indian_float("not-a-number")
    with pytest.raises(ValueError):
        parse_indian_float("NaN")
    with pytest.raises(ValueError):
        parse_indian_int("12.5")


def test_import_real_nse_nifty50_csv() -> None:
    assert REAL_NSE_CSV.exists(), "Real NSE NIFTY 50 CSV must exist in data/"
    cfg = load_app_config(default_nifty50_config_path())

    result = import_nse_option_chain_csv(
        REAL_NSE_CSV,
        cfg.contract,
        as_of_date=date(2026, 12, 3),
        strict_strike_step=True,
        strict_tick_size=True,
    )
    chain = result.chain

    # Counts & dropped edge rows with missing quotes
    assert result.total_data_rows == 191
    assert result.kept_rows == 184
    assert result.dropped_rows == 7
    assert len(chain.quotes) == 184

    dropped_strikes = [n.strike for n in result.dropped_notes]
    assert dropped_strikes == [12000.0, 13000.0, 14000.0, 17000.0, 19500.0, 31000.0, 34500.0]
    assert all(n.code == "missing_quote" for n in result.dropped_notes)
    assert all(n.row_number is not None and "dropped" in n.message for n in result.dropped_notes)
    assert any("19500" in m and "call_ask" in m for m in result.messages)
    assert any("31000" in m and "put_bid" in m for m in result.messages)

    # Indian comma-grouped numbers parsed accurately
    q_26000 = chain.quote_for_strike(26000.0)
    assert q_26000.call_oi == 112652
    assert q_26000.call_volume == 62396
    assert q_26000.call_bid == 266.25
    assert q_26000.call_ask == 266.85
    assert q_26000.put_bid == 563.90
    assert q_26000.put_ask == 564.70
    assert q_26000.put_oi == 82520
    assert q_26000.put_volume == 39863

    q_25500 = chain.quote_for_strike(25500.0)
    assert q_25500.put_oi == 105890
    q_25000 = chain.quote_for_strike(25000.0)
    assert q_25000.put_oi == 100733
    q_15000 = chain.quote_for_strike(15000.0)
    assert q_15000.call_bid == 9947.05
    assert q_15000.call_ask == 11346.55

    # ATM put-call parity forward & spot derivation
    assert math.isclose(chain.forward, 25697.45, abs_tol=1e-6)
    assert math.isclose(chain.spot, 25697.45, abs_tol=1e-6)
    assert math.isclose(chain.futures_bid, 25697.40, abs_tol=1e-6)
    assert math.isclose(chain.futures_ask, 25697.50, abs_tol=1e-6)

    # Inferred expiry_date consistent with ~28 DTE monthly expiry
    assert chain.as_of_date == date(2026, 12, 3)
    assert chain.expiry_date == date(2026, 12, 31)
    assert result.inferred_expiry_date is True
    assert result.implied_dte_days is not None
    assert 24.0 <= result.implied_dte_days <= 30.0
    assert chain.is_synthetic is False

    # Every kept quote satisfies 0 < bid <= ask and strictly ascending strikes
    strikes = chain.strikes
    assert strikes[0] == 15000.0
    assert strikes[-1] == 33000.0
    assert all(a < b for a, b in zip(strikes, strikes[1:]))
    for q in chain.quotes:
        assert q.call_bid is not None and q.call_ask is not None
        assert q.put_bid is not None and q.put_ask is not None
        assert 0.0 < q.call_bid <= q.call_ask
        assert 0.0 < q.put_bid <= q.put_ask
        assert isinstance(q.call_oi, int) and q.call_oi >= 0
        assert isinstance(q.call_volume, int) and q.call_volume >= 0
        assert isinstance(q.put_oi, int) and q.put_oi >= 0
        assert isinstance(q.put_volume, int) and q.put_volume >= 0

    report = validate_option_chain(chain, strict_strike_step=True, strict_tick_size=True)
    assert report.is_valid


def test_messy_rows_cleaned_with_visible_messages(tmp_path: Path) -> None:
    cfg = load_app_config(default_nifty50_config_path())
    csv_text = "\n".join(
        [
            NSE_HEADER_LINE_1,
            NSE_HEADER_LINE_2,
            # Valid row placed out of order (25800 before 25700) to verify sorting
            _nse_row(strike='"25,800.00"', c_bid="349.45", c_ask="350.45", p_bid="451.40", p_ask="452.75"),
            # Missing call ask ("-")
            _nse_row(strike='"25,500.00"', c_bid="511.05", c_ask="-", p_bid="313.60", p_ask="314.60"),
            # Inverted call bid > ask
            _nse_row(strike='"25,550.00"', c_bid="490.00", c_ask="480.00", p_bid="332.10", p_ask="333.75"),
            # Negative put bid
            _nse_row(strike='"25,600.00"', c_bid="453.40", c_ask="454.00", p_bid="-2.50", p_ask="356.50"),
            # Zero ask (would create free option)
            _nse_row(strike='"25,650.00"', c_bid="0.00", c_ask="0.00", p_bid="375.85", p_ask="377.35"),
            # Zero bid on put (violates 0 < bid <= ask)
            _nse_row(strike='"25,750.00"', c_bid="373.55", c_ask="374.55", p_bid="0.00", p_ask="427.25"),
            # Unparseable quote string
            _nse_row(strike='"25,850.00"', c_bid="BAD", c_ask="329.05", p_bid="477.80", p_ask="479.60"),
            # Valid ATM row with negative OI (cleaned to 0 with warning)
            _nse_row(
                strike='"25,700.00"',
                c_bid="398.25",
                c_ask="399.20",
                p_bid="401.30",
                p_ask="402.50",
                c_oi="-50",
            ),
            # Duplicate strike 25700
            _nse_row(strike='"25,700.00"', c_bid="398.00", c_ask="399.50", p_bid="401.00", p_ask="402.80"),
            # Valid lower row
            _nse_row(strike='"25,600.00"', c_bid="453.40", c_ask="454.00", p_bid="356.00", p_ask="356.50"),
        ]
    )
    messy_csv = tmp_path / "messy_nse.csv"
    messy_csv.write_text(csv_text + "\n", encoding="utf-8")

    result = import_nse_option_chain_csv(
        messy_csv,
        cfg.contract,
        as_of_date=date(2026, 12, 3),
        expiry_date=date(2026, 12, 31),
    )

    assert result.kept_rows == 3
    assert result.dropped_rows == 7
    assert result.chain.strikes == (25600.0, 25700.0, 25800.0)
    assert result.inferred_expiry_date is False

    dropped_codes = {n.code for n in result.dropped_notes}
    assert dropped_codes == {
        "missing_quote",
        "inverted_quote",
        "negative_price",
        "non_positive_ask",
        "non_positive_bid",
        "unparseable_quote",
        "duplicate_strike",
    }

    warning_codes = {n.code for n in result.warning_notes}
    assert "resorted_strikes" in warning_codes
    assert "cleaned_negative_liquidity" in warning_codes
    assert result.chain.quote_for_strike(25700.0).call_oi == 0

    # All-invalid CSV raises ValidationError with clear explanation
    bad_only_csv = tmp_path / "bad_only.csv"
    bad_only_csv.write_text(
        "\n".join(
            [
                NSE_HEADER_LINE_1,
                NSE_HEADER_LINE_2,
                _nse_row(strike='"25,700.00"', c_bid="400.00", c_ask="390.00", p_bid="401.30", p_ask="402.50"),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="No valid two-sided option quotes remained"):
        import_nse_option_chain_csv(bad_only_csv, cfg.contract)


def test_dynamic_contract_parameters_from_config_not_hardcoded() -> None:
    cfg = load_app_config(default_nifty50_config_path())
    alt_contract = cfg.contract.with_overrides(
        lot_size=75,
        strike_step=100.0,
        tick_size=0.25,
    )

    result = import_nse_option_chain_csv(
        REAL_NSE_CSV,
        alt_contract,
        as_of_date=date(2026, 12, 3),
    )
    chain = result.chain
    assert chain.contract.lot_size == 75
    assert chain.contract.strike_step == 100.0
    assert chain.contract.tick_size == 0.25

    # Forward and futures bid/ask dynamically use alt_contract.tick_size (0.25)
    assert math.isclose(chain.forward / 0.25, round(chain.forward / 0.25), abs_tol=1e-6)
    assert math.isclose(chain.futures_ask - chain.futures_bid, 0.50, abs_tol=1e-6)

    # 50-pt strikes are dynamically flagged against strike_step=100.0
    assert any(n.code == "strike_step_misaligned" for n in result.warning_notes)

    # Pricing uses dynamic lot_size=75
    basket = price_basket_from_chain(
        chain,
        option_legs=[OptionLeg("call", 25700.0, 1), OptionLeg("call", 26000.0, -1)],
    )
    analysis = analyze_basket(basket)
    expected_net_debit = 75 * (
        chain.quote_for_strike(25700.0).call_ask - chain.quote_for_strike(26000.0).call_bid  # type: ignore[operator]
    )
    assert math.isclose(analysis.cost.option_premium_net, expected_net_debit, abs_tol=1e-6)


def test_cli_script_and_generated_web_public_chain_json(tmp_path: Path) -> None:
    # CLI script works cleanly with overrides to a temp output path
    tmp_out = tmp_path / "chain.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(IMPORT_SCRIPT),
            "--csv",
            str(REAL_NSE_CSV),
            "--out",
            str(tmp_out),
            "--expiry-date",
            "2026-12-31",
            "--lot-size",
            "75",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Imported NSE CSV:" in proc.stdout
    assert "kept=184, dropped=7" in proc.stdout
    tmp_payload = json.loads(tmp_out.read_text(encoding="utf-8"))
    assert tmp_payload["contract"]["lot_size"] == 75
    assert tmp_payload["expiry_date"] == "2026-12-31"

    # Validate the committed web/public/chain.json artifact
    assert GENERATED_CHAIN_JSON.exists(), "web/public/chain.json must be generated"
    raw = json.loads(GENERATED_CHAIN_JSON.read_text(encoding="utf-8"))
    cfg = load_app_config(default_nifty50_config_path())

    assert raw["schema_version"] == "1.1"
    assert raw["updated_at"] == "2026-12-03T10:51:00+05:30"
    assert raw["data_mode"] == "nse_snapshot"
    assert raw["is_synthetic"] is False
    assert raw["source_note"] == "NSE NIFTY 50 option chain snapshot (ask/bid quotes)"
    assert raw["as_of_date"] == "2026-12-03"
    assert raw["expiry_date"] == "2026-12-31"
    assert raw["contract"]["lot_size"] == cfg.contract.lot_size
    assert raw["contract"]["strike_step"] == cfg.contract.strike_step
    assert raw["contract"]["tick_size"] == cfg.contract.tick_size

    contract = ContractConfig(
        symbol=raw["contract"]["symbol"],
        display_name=raw["contract"]["display_name"],
        exchange=raw["contract"]["exchange"],
        currency=raw["contract"]["currency"],
        exercise_style=raw["contract"]["exercise_style"],
        lot_size=raw["contract"]["lot_size"],
        strike_step=raw["contract"]["strike_step"],
        tick_size=raw["contract"]["tick_size"],
        as_of_date=date.fromisoformat(raw["contract"]["as_of_date"]),
        notes=raw["contract"].get("notes", ""),
    )
    quotes = tuple(
        OptionQuote(
            strike=q["strike"],
            call_bid=q["call_bid"],
            call_ask=q["call_ask"],
            put_bid=q["put_bid"],
            put_ask=q["put_ask"],
            call_oi=q["call_oi"],
            call_volume=q["call_volume"],
            put_oi=q["put_oi"],
            put_volume=q["put_volume"],
        )
        for q in raw["quotes"]
    )
    chain = OptionChain(
        contract=contract,
        spot=raw["spot"],
        forward=raw["forward"],
        futures_bid=raw["futures_bid"],
        futures_ask=raw["futures_ask"],
        expiry_date=date.fromisoformat(raw["expiry_date"]),
        as_of_date=date.fromisoformat(raw["as_of_date"]),
        quotes=quotes,
        is_synthetic=raw["is_synthetic"],
        source_note=raw["source_note"],
    )

    report = validate_option_chain(chain, strict_strike_step=True, strict_tick_size=True)
    assert report.is_valid
    assert len(chain.quotes) == 184

    # Continuous 50-pt strike coverage across +-5% window around spot (~24400..27000)
    strike_set = set(chain.strikes)
    for k in range(24400, 27050, int(cfg.contract.strike_step)):
        assert float(k) in strike_set

    # Real chain works end-to-end with Stage 3 MILP fitter
    bull_basket = price_basket_from_chain(
        chain,
        option_legs=[OptionLeg("call", 25700.0, 1), OptionLeg("call", 26550.0, -1)],
    )
    grid = tuple(float(s) for s in range(24400, 27050, 100))
    bull_analysis = analyze_basket(bull_basket, spot_grid=grid)
    assert bull_analysis.grid_evaluation is not None
    fit = fit_integer_milp(
        chain,
        TargetCurve(spot_grid=grid, target_values=bull_analysis.grid_evaluation.net_pnl),
        MILPFitOptions(max_legs=4, allow_linear_leg=False),
    )
    assert fit.success and fit.feasible
    assert fit.mae is not None and fit.mae < 1e-3
