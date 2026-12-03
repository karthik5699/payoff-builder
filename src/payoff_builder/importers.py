"""Stage 5 importer for real NSE Option Chain CSV snapshots.

Parses official NSE Option Chain two-row header CSV exports (with Indian
comma-grouped numbers and `-` missing placeholders), cleans messy or incomplete
rows with explicit structured messages, infers parity forward/spot and expiry
when absent from the CSV, validates via `validate_option_chain`, and serializes
to the `chain.json` schema.

All contract parameters (`lot_size`, `strike_step`, `tick_size`) are taken
strictly from `ContractConfig` and are never hardcoded.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from datetime import date, timedelta
import json
import math
import os
from pathlib import Path
from statistics import median
from typing import Any, Literal

from payoff_builder.config import ContractConfig
from payoff_builder.models import OptionChain, OptionQuote
from payoff_builder.validation import ValidationError, validate_option_chain

ImportNoteLevel = Literal["info", "warning", "dropped"]

DEFAULT_NSE_SOURCE_NOTE = "NSE NIFTY 50 option chain snapshot (ask/bid quotes)"

_MISSING_TOKENS = frozenset({"", "-", "--", "na", "n/a", "null", "none"})


@dataclass(frozen=True)
class ImportNote:
    """Structured record of a row dropped, cleaned, or inferred during import."""

    level: ImportNoteLevel
    row_number: int | None
    strike: float | None
    code: str
    message: str


@dataclass(frozen=True)
class NSEImportResult:
    """Validated OptionChain paired with full cleaning and inference diagnostics."""

    chain: OptionChain
    notes: tuple[ImportNote, ...]
    total_data_rows: int
    kept_rows: int
    dropped_rows: int
    inferred_forward: float
    inferred_spot: float
    inferred_expiry_date: bool
    implied_dte_days: float | None

    @property
    def messages(self) -> tuple[str, ...]:
        return tuple(note.message for note in self.notes)

    @property
    def dropped_notes(self) -> tuple[ImportNote, ...]:
        return tuple(note for note in self.notes if note.level == "dropped")

    @property
    def warning_notes(self) -> tuple[ImportNote, ...]:
        return tuple(note for note in self.notes if note.level == "warning")


@dataclass(frozen=True)
class _ParsedRow:
    row_number: int
    quote: OptionQuote
    call_iv: float | None
    put_iv: float | None


def is_missing_token(raw: str | None) -> bool:
    """Return True if a CSV cell represents a missing NSE value (`-`, blank, etc.)."""
    if raw is None:
        return True
    return raw.strip().lower() in _MISSING_TOKENS


def parse_indian_float(raw: str | None) -> float | None:
    """Parse an Indian or standard comma-grouped number string, returning None if missing.

    Examples:
        "1,12,652" -> 112652.0
        "25,700.00" -> 25700.0
        "-1,084" -> -1084.0
        "-" or "" -> None
    """
    if is_missing_token(raw):
        return None
    assert raw is not None
    cleaned = raw.strip().replace(",", "").replace(" ", "")
    try:
        value = float(cleaned)
    except ValueError as exc:
        raise ValueError(f"Unparseable numeric value {raw!r}.") from exc
    if not math.isfinite(value):
        raise ValueError(f"Non-finite numeric value {raw!r}.")
    return value


def parse_indian_int(raw: str | None) -> int | None:
    """Parse an Indian comma-grouped integer string, returning None if missing."""
    value = parse_indian_float(raw)
    if value is None:
        return None
    rounded = round(value)
    if abs(value - rounded) > 1e-6:
        raise ValueError(f"Expected integer value, got {raw!r}.")
    return int(rounded)


def _round_nearest_tick(price: float, tick_size: float) -> float:
    ticks = round(price / tick_size)
    return round(max(0, ticks) * tick_size, 6)


def _round_down_tick(price: float, tick_size: float) -> float:
    ticks = math.floor(price / tick_size + 1e-12)
    return round(max(0, ticks) * tick_size, 6)


def _round_up_tick(price: float, tick_size: float) -> float:
    ticks = math.ceil(price / tick_size - 1e-12)
    return round(max(0, ticks) * tick_size, 6)


def _is_multiple_of(value: float, step: float, tol: float = 1e-6) -> bool:
    if step <= 0.0:
        return False
    ratio = value / step
    return abs(ratio - round(ratio)) <= tol


def _normalize_header_cell(cell: str) -> str:
    return " ".join(cell.strip().upper().split())


def _locate_nse_columns(rows: list[list[str]]) -> tuple[int, dict[str, int | None]]:
    """Detect NSE Option Chain header row(s) and return (data_start_index, column_map)."""
    idx = 0
    while idx < len(rows) and all(not c.strip() for c in rows[idx]):
        idx += 1
    if idx >= len(rows):
        raise ValueError("NSE CSV is empty.")

    first_norm = [_normalize_header_cell(c) for c in rows[idx]]
    if "CALLS" in first_norm and "PUTS" in first_norm and "STRIKE" not in first_norm:
        idx += 1
        while idx < len(rows) and all(not c.strip() for c in rows[idx]):
            idx += 1
        if idx >= len(rows):
            raise ValueError("NSE CSV contains section header (CALLS/PUTS) but no column header row.")

    col_header = [_normalize_header_cell(c) for c in rows[idx]]
    try:
        strike_idx = col_header.index("STRIKE")
    except ValueError as exc:
        raise ValueError(
            f"NSE CSV column header row {idx + 1} is missing required 'STRIKE' column."
        ) from exc

    def _find_col(name: str, start: int, end: int) -> int | None:
        for pos in range(start, end):
            if col_header[pos] == name:
                return pos
        return None

    col_map: dict[str, int | None] = {
        "strike": strike_idx,
        "call_oi": _find_col("OI", 0, strike_idx),
        "call_volume": _find_col("VOLUME", 0, strike_idx),
        "call_iv": _find_col("IV", 0, strike_idx),
        "call_ltp": _find_col("LTP", 0, strike_idx),
        "call_bid": _find_col("BID", 0, strike_idx),
        "call_ask": _find_col("ASK", 0, strike_idx),
        "put_bid": _find_col("BID", strike_idx + 1, len(col_header)),
        "put_ask": _find_col("ASK", strike_idx + 1, len(col_header)),
        "put_ltp": _find_col("LTP", strike_idx + 1, len(col_header)),
        "put_iv": _find_col("IV", strike_idx + 1, len(col_header)),
        "put_volume": _find_col("VOLUME", strike_idx + 1, len(col_header)),
        "put_oi": _find_col("OI", strike_idx + 1, len(col_header)),
    }

    missing_required = [
        k for k in ("call_bid", "call_ask", "put_bid", "put_ask") if col_map[k] is None
    ]
    if missing_required:
        raise ValueError(
            f"NSE CSV column header row {idx + 1} is missing required quote columns: {missing_required}."
        )

    return idx + 1, col_map


def _cell(row: list[str], index: int | None) -> str | None:
    if index is None or index >= len(row):
        return None
    return row[index]


def _derive_atm_parity_forward(
    rows: list[_ParsedRow],
    tick_size: float,
) -> tuple[float, list[float]]:
    """Derive implied forward via ATM put-call parity across the 3 tightest liquid ATM strikes.

    Uses F(K) = K + (C_mid - P_mid), selecting up to 3 strikes with the tightest
    combined bid-ask spread among the nearest ATM neighborhood.
    """
    scored: list[tuple[float, float, bool, float, float]] = []
    for item in rows:
        q = item.quote
        c_mid = q.mid("call")
        p_mid = q.mid("put")
        c_spr = q.spread("call")
        p_spr = q.spread("put")
        if c_mid is None or p_mid is None or c_spr is None or p_spr is None:
            continue
        atm_dist = abs(c_mid - p_mid)
        total_spread = c_spr + p_spr
        is_liquid = (q.call_oi or 0) > 0 and (q.put_oi or 0) > 0
        parity_fwd = q.strike + (c_mid - p_mid)
        scored.append((atm_dist, total_spread, is_liquid, q.strike, parity_fwd))

    if not scored:
        raise ValidationError(["Cannot infer ATM parity forward: no valid two-sided quotes."])

    scored.sort(key=lambda t: (t[0], t[1]))
    neighborhood = scored[: min(5, len(scored))]
    liquid_neighborhood = [entry for entry in neighborhood if entry[2]]
    pool = (
        liquid_neighborhood
        if len(liquid_neighborhood) >= min(3, len(neighborhood))
        else neighborhood
    )
    pool.sort(key=lambda t: (t[1], t[0]))
    chosen = pool[: min(3, len(pool))]

    raw_median = median(entry[4] for entry in chosen)
    forward = _round_nearest_tick(raw_median, tick_size)
    if forward <= 0.0:
        raise ValidationError([f"Derived ATM parity forward must be > 0, got {forward}."])
    used_strikes = sorted(entry[3] for entry in chosen)
    return forward, used_strikes


def _estimate_implied_dte_days(
    rows: list[_ParsedRow],
    forward: float,
) -> tuple[float | None, float | None, float | None]:
    """Estimate implied days to expiry from the ATM straddle and ATM IV.

    Uses the Brenner-Subrahmanyam ATM straddle relation:
        C_mid + P_mid ~= sqrt(2 / pi) * F * sigma * sqrt(T)
    Returns (implied_dte_days, atm_straddle, atm_iv_pct).
    """
    closest = min(rows, key=lambda r: abs(r.quote.strike - forward))
    c_mid = closest.quote.mid("call")
    p_mid = closest.quote.mid("put")
    if c_mid is None or p_mid is None:
        return None, None, None
    straddle = c_mid + p_mid

    ivs = [iv for iv in (closest.call_iv, closest.put_iv) if iv is not None and iv > 0.0]
    if not ivs or straddle <= 0.0 or forward <= 0.0:
        return None, straddle, None

    avg_iv_pct = sum(ivs) / len(ivs)
    sigma = avg_iv_pct / 100.0
    denom = math.sqrt(2.0 / math.pi) * forward * sigma
    if denom <= 0.0:
        return None, straddle, avg_iv_pct

    t_years = (straddle / denom) ** 2
    dte_days = t_years * 365.0
    if not math.isfinite(dte_days) or dte_days <= 0.0:
        return None, straddle, avg_iv_pct
    return dte_days, straddle, avg_iv_pct


def _nearest_thursday_on_or_after(target: date, minimum_date: date) -> date:
    """Snap `target` to the nearest Thursday (NSE expiry convention) not earlier than `minimum_date`."""
    # Monday=0 .. Thursday=3 .. Sunday=6
    delta = (3 - target.weekday()) % 7
    next_thu = target + timedelta(days=delta)
    prev_thu = next_thu - timedelta(days=7)

    if prev_thu >= minimum_date and abs((target - prev_thu).days) < abs((next_thu - target).days):
        return prev_thu
    if next_thu >= minimum_date:
        return next_thu
    # Fallback: first Thursday on or after minimum_date
    min_delta = (3 - minimum_date.weekday()) % 7
    return minimum_date + timedelta(days=min_delta)


def import_nse_option_chain_csv(
    path: str | Path,
    contract: ContractConfig,
    *,
    as_of_date: date | None = None,
    expiry_date: date | None = None,
    spot: float | None = None,
    forward: float | None = None,
    futures_bid: float | None = None,
    futures_ask: float | None = None,
    source_note: str | None = None,
    require_positive_bid: bool = True,
    strict_strike_step: bool = False,
    strict_tick_size: bool = False,
) -> NSEImportResult:
    """Parse and clean an official NSE Option Chain CSV into a validated OptionChain.

    Contract parameters (`lot_size`, `strike_step`, `tick_size`) are taken strictly
    from `contract`. Rows with missing, negative, zero, or inverted bid/ask quotes
    are dropped with explicit `ImportNote` entries rather than silently corrupted.
    """
    csv_path = Path(path)
    text = csv_path.read_text(encoding="utf-8-sig")
    raw_rows = list(csv.reader(text.splitlines()))
    data_start, col_map = _locate_nse_columns(raw_rows)

    notes: list[ImportNote] = []
    parsed_rows: list[_ParsedRow] = []
    seen_strikes: set[float] = set()
    total_data_rows = 0
    dropped_rows = 0

    for offset, row in enumerate(raw_rows[data_start:], start=data_start):
        row_num = offset + 1
        if all(not cell.strip() for cell in row):
            continue
        total_data_rows += 1

        raw_strike = _cell(row, col_map["strike"])
        try:
            strike_val = parse_indian_float(raw_strike)
        except ValueError as exc:
            dropped_rows += 1
            notes.append(
                ImportNote(
                    level="dropped",
                    row_number=row_num,
                    strike=None,
                    code="invalid_strike",
                    message=f"Row {row_num}: dropped — invalid strike {raw_strike!r} ({exc}).",
                )
            )
            continue

        if strike_val is None or strike_val <= 0.0:
            dropped_rows += 1
            notes.append(
                ImportNote(
                    level="dropped",
                    row_number=row_num,
                    strike=strike_val,
                    code="invalid_strike",
                    message=f"Row {row_num}: dropped — missing or non-positive strike ({raw_strike!r}).",
                )
            )
            continue

        strike = round(strike_val, 6)
        if strike in seen_strikes:
            dropped_rows += 1
            notes.append(
                ImportNote(
                    level="dropped",
                    row_number=row_num,
                    strike=strike,
                    code="duplicate_strike",
                    message=f"Row {row_num} (strike {strike:g}): dropped — duplicate strike.",
                )
            )
            continue

        quote_fields = ("call_bid", "call_ask", "put_bid", "put_ask")
        parsed_prices: dict[str, float | None] = {}
        parse_errors: list[str] = []
        missing_fields: list[str] = []

        for field_name in quote_fields:
            raw_val = _cell(row, col_map[field_name])
            try:
                val = parse_indian_float(raw_val)
            except ValueError:
                parse_errors.append(f"{field_name}={raw_val!r}")
                val = None
            else:
                if val is None:
                    missing_fields.append(field_name)
            parsed_prices[field_name] = None if val is None else round(val, 6)

        if parse_errors:
            dropped_rows += 1
            notes.append(
                ImportNote(
                    level="dropped",
                    row_number=row_num,
                    strike=strike,
                    code="unparseable_quote",
                    message=(
                        f"Row {row_num} (strike {strike:g}): dropped — unparseable quote field(s): "
                        + ", ".join(parse_errors)
                        + "."
                    ),
                )
            )
            continue

        if missing_fields:
            dropped_rows += 1
            notes.append(
                ImportNote(
                    level="dropped",
                    row_number=row_num,
                    strike=strike,
                    code="missing_quote",
                    message=(
                        f"Row {row_num} (strike {strike:g}): dropped — missing quote field(s): "
                        + ", ".join(missing_fields)
                        + "."
                    ),
                )
            )
            continue

        c_bid = parsed_prices["call_bid"]
        c_ask = parsed_prices["call_ask"]
        p_bid = parsed_prices["put_bid"]
        p_ask = parsed_prices["put_ask"]
        assert c_bid is not None and c_ask is not None and p_bid is not None and p_ask is not None

        row_invalid = False
        for side_name, bid_val, ask_val in (("call", c_bid, c_ask), ("put", p_bid, p_ask)):
            if bid_val < 0.0 or ask_val < 0.0:
                dropped_rows += 1
                notes.append(
                    ImportNote(
                        level="dropped",
                        row_number=row_num,
                        strike=strike,
                        code="negative_price",
                        message=(
                            f"Row {row_num} (strike {strike:g}): dropped — negative {side_name} "
                            f"price (bid={bid_val}, ask={ask_val})."
                        ),
                    )
                )
                row_invalid = True
                break
            if ask_val <= 0.0:
                dropped_rows += 1
                notes.append(
                    ImportNote(
                        level="dropped",
                        row_number=row_num,
                        strike=strike,
                        code="non_positive_ask",
                        message=(
                            f"Row {row_num} (strike {strike:g}): dropped — non-positive {side_name} "
                            f"ask ({ask_val}) would create a zero-cost option."
                        ),
                    )
                )
                row_invalid = True
                break
            if require_positive_bid and bid_val <= 0.0:
                dropped_rows += 1
                notes.append(
                    ImportNote(
                        level="dropped",
                        row_number=row_num,
                        strike=strike,
                        code="non_positive_bid",
                        message=(
                            f"Row {row_num} (strike {strike:g}): dropped — non-positive {side_name} "
                            f"bid ({bid_val}); two-sided quotes require 0 < bid <= ask."
                        ),
                    )
                )
                row_invalid = True
                break
            if bid_val > ask_val:
                dropped_rows += 1
                notes.append(
                    ImportNote(
                        level="dropped",
                        row_number=row_num,
                        strike=strike,
                        code="inverted_quote",
                        message=(
                            f"Row {row_num} (strike {strike:g}): dropped — inverted {side_name} "
                            f"quote (bid={bid_val} > ask={ask_val})."
                        ),
                    )
                )
                row_invalid = True
                break

        if row_invalid:
            continue

        # Parse optional liquidity fields (OI/volume); default missing '-' to 0 for clean numeric schema
        opt_ints: dict[str, int] = {}
        for int_field in ("call_oi", "call_volume", "put_oi", "put_volume"):
            raw_val = _cell(row, col_map[int_field])
            try:
                ival = parse_indian_int(raw_val)
            except ValueError:
                notes.append(
                    ImportNote(
                        level="warning",
                        row_number=row_num,
                        strike=strike,
                        code="cleaned_liquidity_field",
                        message=(
                            f"Row {row_num} (strike {strike:g}): unparseable {int_field} "
                            f"{raw_val!r} cleaned to 0."
                        ),
                    )
                )
                ival = 0
            if ival is None:
                ival = 0
            elif ival < 0:
                notes.append(
                    ImportNote(
                        level="warning",
                        row_number=row_num,
                        strike=strike,
                        code="cleaned_negative_liquidity",
                        message=(
                            f"Row {row_num} (strike {strike:g}): negative {int_field} ({ival}) "
                            "cleaned to 0."
                        ),
                    )
                )
                ival = 0
            opt_ints[int_field] = ival

        opt_ivs: dict[str, float | None] = {}
        for iv_field in ("call_iv", "put_iv"):
            raw_iv = _cell(row, col_map[iv_field])
            try:
                opt_ivs[iv_field] = parse_indian_float(raw_iv)
            except ValueError:
                opt_ivs[iv_field] = None

        if not _is_multiple_of(strike, contract.strike_step):
            notes.append(
                ImportNote(
                    level="warning",
                    row_number=row_num,
                    strike=strike,
                    code="strike_step_misaligned",
                    message=(
                        f"Row {row_num} (strike {strike:g}): not aligned to configured "
                        f"strike_step ({contract.strike_step})."
                    ),
                )
            )
        for side_name, bid_val, ask_val in (("call", c_bid, c_ask), ("put", p_bid, p_ask)):
            if not _is_multiple_of(bid_val, contract.tick_size) or not _is_multiple_of(
                ask_val, contract.tick_size
            ):
                notes.append(
                    ImportNote(
                        level="warning",
                        row_number=row_num,
                        strike=strike,
                        code="tick_size_misaligned",
                        message=(
                            f"Row {row_num} (strike {strike:g}): {side_name} bid/ask "
                            f"({bid_val}/{ask_val}) not aligned to tick_size ({contract.tick_size})."
                        ),
                    )
                )

        seen_strikes.add(strike)
        parsed_rows.append(
            _ParsedRow(
                row_number=row_num,
                quote=OptionQuote(
                    strike=strike,
                    call_bid=c_bid,
                    call_ask=c_ask,
                    put_bid=p_bid,
                    put_ask=p_ask,
                    call_oi=opt_ints["call_oi"],
                    call_volume=opt_ints["call_volume"],
                    put_oi=opt_ints["put_oi"],
                    put_volume=opt_ints["put_volume"],
                ),
                call_iv=opt_ivs["call_iv"],
                put_iv=opt_ivs["put_iv"],
            )
        )

    if not parsed_rows:
        raise ValidationError(
            [
                f"No valid two-sided option quotes remained after cleaning {csv_path.name} "
                f"(examined {total_data_rows} data rows, dropped {dropped_rows})."
            ]
        )

    # Ensure strictly ascending strikes (re-sort with visible notice if unsorted)
    if any(
        parsed_rows[i].quote.strike > parsed_rows[i + 1].quote.strike
        for i in range(len(parsed_rows) - 1)
    ):
        parsed_rows.sort(key=lambda r: r.quote.strike)
        notes.append(
            ImportNote(
                level="warning",
                row_number=None,
                strike=None,
                code="resorted_strikes",
                message="Input rows were not in ascending strike order; re-sorted ascending.",
            )
        )

    inferred_forward, parity_strikes = _derive_atm_parity_forward(parsed_rows, contract.tick_size)
    resolved_forward = (
        _round_nearest_tick(forward, contract.tick_size) if forward is not None else inferred_forward
    )
    inferred_spot = inferred_forward
    resolved_spot = (
        _round_nearest_tick(spot, contract.tick_size) if spot is not None else resolved_forward
    )

    notes.append(
        ImportNote(
            level="info",
            row_number=None,
            strike=None,
            code="inferred_parity_forward",
            message=(
                f"Derived ATM put-call parity forward={inferred_forward:.2f} from tightest liquid "
                f"ATM strikes {[int(k) if k.is_integer() else k for k in parity_strikes]}"
                + (
                    f" (spot set to {resolved_spot:.2f})."
                    if spot is None
                    else f" (explicit spot={resolved_spot:.2f})."
                )
            ),
        )
    )

    resolved_fut_bid = (
        futures_bid
        if futures_bid is not None
        else _round_down_tick(max(contract.tick_size, resolved_forward - contract.tick_size), contract.tick_size)
    )
    resolved_fut_ask = (
        futures_ask
        if futures_ask is not None
        else _round_up_tick(resolved_forward + contract.tick_size, contract.tick_size)
    )
    if resolved_fut_ask < resolved_fut_bid:
        resolved_fut_ask = resolved_fut_bid

    resolved_as_of = as_of_date or contract.as_of_date
    implied_dte_days, atm_straddle, atm_iv_pct = _estimate_implied_dte_days(
        parsed_rows, resolved_forward
    )

    if expiry_date is not None:
        resolved_expiry = expiry_date
        inferred_expiry = False
    else:
        inferred_expiry = True
        if implied_dte_days is not None and 1.0 <= implied_dte_days <= 365.0:
            approx_target = resolved_as_of + timedelta(days=int(round(implied_dte_days)))
            resolved_expiry = _nearest_thursday_on_or_after(approx_target, resolved_as_of)
            dte_actual = (resolved_expiry - resolved_as_of).days
            notes.append(
                ImportNote(
                    level="info",
                    row_number=None,
                    strike=None,
                    code="inferred_expiry_date",
                    message=(
                        f"CSV lacks expiry header; inferred expiry_date={resolved_expiry.isoformat()} "
                        f"({dte_actual} DTE from {resolved_as_of.isoformat()}; ATM straddle "
                        f"~{atm_straddle:.2f} at ~{atm_iv_pct:.2f}% IV implies ~{implied_dte_days:.1f} DTE). "
                        "Override via --expiry-date if needed."
                    ),
                )
            )
        else:
            fallback_target = resolved_as_of + timedelta(days=7)
            resolved_expiry = _nearest_thursday_on_or_after(fallback_target, resolved_as_of)
            notes.append(
                ImportNote(
                    level="info",
                    row_number=None,
                    strike=None,
                    code="inferred_expiry_date",
                    message=(
                        f"CSV lacks expiry header and usable ATM IV; defaulted "
                        f"expiry_date={resolved_expiry.isoformat()} from as_of_date={resolved_as_of.isoformat()}."
                    ),
                )
            )

    chain = OptionChain(
        contract=contract,
        spot=resolved_spot,
        forward=resolved_forward,
        futures_bid=resolved_fut_bid,
        futures_ask=resolved_fut_ask,
        expiry_date=resolved_expiry,
        as_of_date=resolved_as_of,
        quotes=tuple(r.quote for r in parsed_rows),
        is_synthetic=False,
        source_note=source_note if source_note is not None else DEFAULT_NSE_SOURCE_NOTE,
    )

    validate_option_chain(
        chain,
        strict_strike_step=strict_strike_step,
        strict_tick_size=strict_tick_size,
    )

    return NSEImportResult(
        chain=chain,
        notes=tuple(notes),
        total_data_rows=total_data_rows,
        kept_rows=len(parsed_rows),
        dropped_rows=dropped_rows,
        inferred_forward=inferred_forward,
        inferred_spot=inferred_spot,
        inferred_expiry_date=inferred_expiry,
        implied_dte_days=implied_dte_days,
    )


def serialize_chain_json(
    chain: OptionChain,
    *,
    schema_version: str = "1.1",
    updated_at: str | None = None,
    data_mode: str = "nse_snapshot",
) -> dict[str, Any]:
    """Serialize a validated OptionChain into the frontend `chain.json` payload."""
    validate_option_chain(chain)
    payload: dict[str, Any] = {
        "schema_version": schema_version,
    }
    if updated_at is not None:
        payload["updated_at"] = updated_at
    payload.update(
        {
            "data_mode": data_mode,
            "contract": {
                "symbol": chain.contract.symbol,
                "display_name": chain.contract.display_name,
                "exchange": chain.contract.exchange,
                "currency": chain.contract.currency,
                "exercise_style": chain.contract.exercise_style,
                "lot_size": chain.contract.lot_size,
                "strike_step": chain.contract.strike_step,
                "tick_size": chain.contract.tick_size,
                "as_of_date": chain.contract.as_of_date.isoformat(),
                "notes": chain.contract.notes,
            },
            "spot": chain.spot,
            "forward": chain.forward,
            "futures_bid": chain.futures_bid,
            "futures_ask": chain.futures_ask,
            "expiry_date": chain.expiry_date.isoformat(),
            "as_of_date": chain.as_of_date.isoformat(),
            "is_synthetic": chain.is_synthetic,
            "source_note": chain.source_note,
            "quotes": [asdict(q) for q in chain.quotes],
        }
    )
    return payload


def write_chain_json(
    chain: OptionChain,
    path: str | Path,
    *,
    schema_version: str = "1.1",
    updated_at: str | None = None,
    data_mode: str = "nse_snapshot",
) -> Path:
    """Atomically write a validated OptionChain to `chain.json`."""
    payload = serialize_chain_json(
        chain,
        schema_version=schema_version,
        updated_at=updated_at,
        data_mode=data_mode,
    )
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, out_path)
    return out_path
