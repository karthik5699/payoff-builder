#!/usr/bin/env python3
"""CLI utility to import an official NSE NIFTY 50 Option Chain CSV into `web/public/chain.json`.

Usage:
    python3 scripts/import_nse_csv.py
    python3 scripts/import_nse_csv.py --csv data/nse_nifty50_chain.csv --out web/public/chain.json
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from payoff_builder.config import default_nifty50_config_path, load_app_config  # noqa: E402
from payoff_builder.importers import (  # noqa: E402
    DEFAULT_NSE_SOURCE_NOTE,
    import_nse_option_chain_csv,
    write_chain_json,
)
from payoff_builder.validation import validate_option_chain  # noqa: E402

DEFAULT_CSV_PATH = REPO_ROOT / "data" / "nse_nifty50_chain.csv"
DEFAULT_OUT_PATH = REPO_ROOT / "web" / "public" / "chain.json"
DEFAULT_AS_OF_DATE = "2026-12-03"
DEFAULT_UPDATED_AT = "2026-12-03T10:51:00+05:30"
DEFAULT_SCHEMA_VERSION = "1.1"
DEFAULT_DATA_MODE = "nse_snapshot"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Import an NSE Option Chain CSV snapshot into validated chain.json."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_CSV_PATH,
        help="Path to the NSE Option Chain CSV file.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=default_nifty50_config_path(),
        help="Path to contract config JSON (provides lot_size, strike_step, tick_size).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help="Destination path for generated chain.json.",
    )
    parser.add_argument(
        "--as-of-date",
        type=str,
        default=DEFAULT_AS_OF_DATE,
        help="Snapshot as-of date in ISO YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--expiry-date",
        type=str,
        default=None,
        help="Optional explicit expiry date (YYYY-MM-DD). If omitted, inferred from ATM straddle/IV.",
    )
    parser.add_argument(
        "--spot",
        type=float,
        default=None,
        help="Optional explicit spot level. If omitted, inferred from ATM put-call parity forward.",
    )
    parser.add_argument(
        "--updated-at",
        type=str,
        default=DEFAULT_UPDATED_AT,
        help="ISO-8601 timestamp stored in chain.json `updated_at`.",
    )
    parser.add_argument(
        "--schema-version",
        type=str,
        default=DEFAULT_SCHEMA_VERSION,
        help="Schema version stored in chain.json.",
    )
    parser.add_argument(
        "--data-mode",
        type=str,
        default=DEFAULT_DATA_MODE,
        help="Data mode tag stored in chain.json.",
    )
    parser.add_argument(
        "--source-note",
        type=str,
        default=DEFAULT_NSE_SOURCE_NOTE,
        help="Source note stored in chain.json.",
    )
    parser.add_argument(
        "--lot-size",
        type=int,
        default=None,
        help="Optional runtime override for contract lot_size.",
    )
    parser.add_argument(
        "--strike-step",
        type=float,
        default=None,
        help="Optional runtime override for contract strike_step.",
    )
    parser.add_argument(
        "--tick-size",
        type=float,
        default=None,
        help="Optional runtime override for contract tick_size.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if any kept strike/quote is not aligned to strike_step or tick_size.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    app_config = load_app_config(args.config)
    contract = app_config.contract.with_overrides(
        lot_size=args.lot_size,
        strike_step=args.strike_step,
        tick_size=args.tick_size,
    )

    as_of = date.fromisoformat(args.as_of_date)
    expiry = date.fromisoformat(args.expiry_date) if args.expiry_date else None

    result = import_nse_option_chain_csv(
        args.csv,
        contract,
        as_of_date=as_of,
        expiry_date=expiry,
        spot=args.spot,
        source_note=args.source_note,
        strict_strike_step=args.strict,
        strict_tick_size=args.strict,
    )

    report = validate_option_chain(
        result.chain,
        strict_strike_step=args.strict,
        strict_tick_size=args.strict,
    )
    out_path = write_chain_json(
        result.chain,
        args.out,
        schema_version=args.schema_version,
        updated_at=args.updated_at,
        data_mode=args.data_mode,
    )

    strikes = result.chain.strikes
    print(f"Imported NSE CSV: {args.csv}")
    print(
        f"Contract: {contract.display_name} ({contract.symbol}) | "
        f"lot_size={contract.lot_size} | strike_step={contract.strike_step} | tick_size={contract.tick_size}"
    )
    print(
        f"Spot: {result.chain.spot:.2f} | Forward: {result.chain.forward:.2f} | "
        f"Futures bid/ask: {result.chain.futures_bid:.2f} / {result.chain.futures_ask:.2f}"
    )
    print(
        f"As-of: {result.chain.as_of_date.isoformat()} | "
        f"Expiry: {result.chain.expiry_date.isoformat()} "
        f"({'inferred' if result.inferred_expiry_date else 'explicit'})"
    )
    print(
        f"Rows: total={result.total_data_rows}, kept={result.kept_rows}, dropped={result.dropped_rows} | "
        f"Strike range: {strikes[0]:g} .. {strikes[-1]:g}"
    )
    print(
        f"Validation: valid={report.is_valid}, errors={len(report.errors)}, warnings={len(report.warnings)}"
    )
    if result.notes:
        print("Cleaning & inference notes:")
        for note in result.notes:
            print(f"  [{note.level.upper()}] ({note.code}) {note.message}")
    print(f"Wrote: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
