"""Synthetic Black-Scholes option chain generator and CSV reader/writer.

All contract parameters (lot_size, strike_step, tick_size) are read from
ContractConfig — nothing is hardcoded.
"""

from __future__ import annotations

import csv
from datetime import date, timedelta
import math
from pathlib import Path

from payoff_builder.config import ContractConfig, SyntheticChainConfig
from payoff_builder.models import OptionChain, OptionQuote
from payoff_builder.validation import validate_option_chain

CSV_COLUMNS = (
    "strike",
    "call_bid",
    "call_ask",
    "call_oi",
    "call_volume",
    "put_bid",
    "put_ask",
    "put_oi",
    "put_volume",
)


def _norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def black_scholes_european(
    *,
    spot: float,
    strike: float,
    time_to_expiry_years: float,
    risk_free_rate: float,
    dividend_yield: float,
    volatility: float,
) -> tuple[float, float]:
    """Return theoretical European (call_price, put_price) under Black-Scholes.

    Uses the same volatility for call and put at `strike`, preserving exact
    put-call parity: C - P = exp(-rT) * (F - K), where F = S * exp((r - q)T).
    """
    if spot <= 0.0 or strike <= 0.0:
        raise ValueError(f"spot and strike must be > 0, got spot={spot}, strike={strike}.")
    if time_to_expiry_years < 0.0:
        raise ValueError(f"time_to_expiry_years must be >= 0, got {time_to_expiry_years}.")
    if volatility <= 0.0:
        raise ValueError(f"volatility must be > 0, got {volatility}.")

    if time_to_expiry_years == 0.0:
        return max(spot - strike, 0.0), max(strike - spot, 0.0)

    df = math.exp(-risk_free_rate * time_to_expiry_years)
    forward = spot * math.exp((risk_free_rate - dividend_yield) * time_to_expiry_years)
    sqrt_t = math.sqrt(time_to_expiry_years)
    sigma_sqrt_t = volatility * sqrt_t

    d1 = (math.log(forward / strike) + 0.5 * volatility * volatility * time_to_expiry_years) / sigma_sqrt_t
    d2 = d1 - sigma_sqrt_t

    call_price = df * (forward * _norm_cdf(d1) - strike * _norm_cdf(d2))
    put_price = df * (strike * _norm_cdf(-d2) - forward * _norm_cdf(-d1))
    return max(0.0, call_price), max(0.0, put_price)


def _round_down_tick(price: float, tick_size: float) -> float:
    ticks = math.floor(price / tick_size + 1e-12)
    return round(max(0, ticks) * tick_size, 6)


def _round_up_tick(price: float, tick_size: float) -> float:
    ticks = math.ceil(price / tick_size - 1e-12)
    return round(max(0, ticks) * tick_size, 6)


def _round_nearest_tick(price: float, tick_size: float) -> float:
    ticks = round(price / tick_size)
    return round(max(0, ticks) * tick_size, 6)


def _quote_with_spread(
    mid_price: float,
    *,
    moneyness_abs: float,
    base_spread_pct: float,
    min_spread_ticks: int,
    tick_size: float,
) -> tuple[float, float]:
    """Create tick-aligned (bid, ask) around `mid_price` with wider spreads away from ATM."""
    effective_spread_pct = base_spread_pct * (1.0 + 12.0 * moneyness_abs)
    half_spread = max(0.5 * mid_price * effective_spread_pct, 0.5 * min_spread_ticks * tick_size)

    bid = _round_down_tick(max(0.0, mid_price - half_spread), tick_size)
    ask = _round_up_tick(mid_price + half_spread, tick_size)

    min_spread = min_spread_ticks * tick_size
    if ask - bid + 1e-12 < min_spread:
        ask = _round_up_tick(bid + min_spread, tick_size)
    if ask == 0.0:
        ask = round(tick_size, 6)

    return bid, ask


def _synthetic_liquidity(
    strike: float,
    forward: float,
    strike_step: float,
    *,
    is_call: bool,
) -> tuple[int, int]:
    """Deterministic illustrative OI and volume profile around ATM."""
    moneyness = math.log(strike / forward)
    # OTM options typically attract higher open interest than deep ITM options
    center = 0.025 if is_call else -0.025
    distance = abs(moneyness - center)
    base_oi = 180_000.0 * math.exp(-((distance / 0.055) ** 2))
    # Slightly higher activity on round 2x and 10x strike-step multiples
    step_index = round(strike / strike_step)
    round_boost = 1.0
    if step_index % 10 == 0:
        round_boost = 1.65
    elif step_index % 2 == 0:
        round_boost = 1.25
    oi = max(250, int(round(base_oi * round_boost / 50.0) * 50))
    volume = max(50, int(round(oi * (0.35 + 0.45 * math.exp(-((moneyness / 0.03) ** 2))) / 25.0) * 25))
    return oi, volume


def generate_synthetic_chain(
    contract: ContractConfig,
    params: SyntheticChainConfig,
    *,
    as_of_date: date | None = None,
) -> OptionChain:
    """Generate a deterministic, validated synthetic European option chain."""
    ref_date = as_of_date or contract.as_of_date
    expiry_date = ref_date + timedelta(days=params.days_to_expiry)
    t_years = params.days_to_expiry / 365.0

    forward = params.spot * math.exp((params.risk_free_rate - params.dividend_yield) * t_years)
    half_fut_spread = 0.5 * params.futures_spread_ticks * contract.tick_size
    futures_bid = _round_down_tick(forward - half_fut_spread, contract.tick_size)
    futures_ask = _round_up_tick(forward + half_fut_spread, contract.tick_size)
    if futures_ask < futures_bid:
        futures_ask = futures_bid

    step = contract.strike_step
    low_strike = max(step, math.floor((params.spot * (1.0 - params.window_pct)) / step) * step)
    high_strike = math.ceil((params.spot * (1.0 + params.window_pct)) / step) * step
    num_steps = int(round((high_strike - low_strike) / step))

    quotes: list[OptionQuote] = []
    for i in range(num_steps + 1):
        strike = round(low_strike + i * step, 6)
        log_m = math.log(strike / forward)
        m_10pct = log_m / 0.10
        iv = max(
            0.05,
            params.base_iv
            - params.skew_per_10pct_otm * m_10pct
            + params.smile_curvature * (m_10pct ** 2),
        )
        call_mid, put_mid = black_scholes_european(
            spot=params.spot,
            strike=strike,
            time_to_expiry_years=t_years,
            risk_free_rate=params.risk_free_rate,
            dividend_yield=params.dividend_yield,
            volatility=iv,
        )
        abs_m = abs(log_m)
        call_bid, call_ask = _quote_with_spread(
            call_mid,
            moneyness_abs=abs_m,
            base_spread_pct=params.base_spread_pct,
            min_spread_ticks=params.min_spread_ticks,
            tick_size=contract.tick_size,
        )
        put_bid, put_ask = _quote_with_spread(
            put_mid,
            moneyness_abs=abs_m,
            base_spread_pct=params.base_spread_pct,
            min_spread_ticks=params.min_spread_ticks,
            tick_size=contract.tick_size,
        )
        call_oi, call_vol = _synthetic_liquidity(strike, forward, step, is_call=True)
        put_oi, put_vol = _synthetic_liquidity(strike, forward, step, is_call=False)

        quotes.append(
            OptionQuote(
                strike=strike,
                call_bid=call_bid,
                call_ask=call_ask,
                put_bid=put_bid,
                put_ask=put_ask,
                call_oi=call_oi,
                call_volume=call_vol,
                put_oi=put_oi,
                put_volume=put_vol,
            )
        )

    chain = OptionChain(
        contract=contract,
        spot=params.spot,
        forward=_round_nearest_tick(forward, contract.tick_size),
        futures_bid=futures_bid,
        futures_ask=futures_ask,
        expiry_date=expiry_date,
        as_of_date=ref_date,
        quotes=tuple(quotes),
        is_synthetic=True,
        source_note=(
            f"Synthetic Black-Scholes chain (DTE={params.days_to_expiry}, "
            f"base_iv={params.base_iv:.2%}, r={params.risk_free_rate:.2%}, "
            f"q={params.dividend_yield:.2%}). Not live market data."
        ),
    )
    validate_option_chain(chain, strict_strike_step=True, strict_tick_size=True)
    return chain


def _format_decimal(value: float) -> str:
    """Format a float preserving up to 6 decimals without losing sub-cent tick precision."""
    text = f"{round(value, 6):.6f}".rstrip("0")
    if text.endswith("."):
        return text + "00"
    decimals = len(text.split(".")[1])
    if decimals < 2:
        return text + "0" * (2 - decimals)
    return text


def write_chain_csv(chain: OptionChain, path: str | Path) -> Path:
    """Write an OptionChain to a self-describing CSV file with `#` metadata headers."""
    validate_option_chain(chain)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    metadata_lines = [
        f"# symbol={chain.contract.symbol}",
        f"# display_name={chain.contract.display_name}",
        f"# exchange={chain.contract.exchange}",
        f"# currency={chain.contract.currency}",
        f"# exercise_style={chain.contract.exercise_style}",
        f"# lot_size={chain.contract.lot_size}",
        f"# strike_step={chain.contract.strike_step}",
        f"# tick_size={chain.contract.tick_size}",
        f"# contract_as_of_date={chain.contract.as_of_date.isoformat()}",
        f"# spot={chain.spot}",
        f"# forward={chain.forward}",
        f"# futures_bid={chain.futures_bid}",
        f"# futures_ask={chain.futures_ask}",
        f"# expiry_date={chain.expiry_date.isoformat()}",
        f"# as_of_date={chain.as_of_date.isoformat()}",
        f"# is_synthetic={str(chain.is_synthetic).lower()}",
        f"# source_note={chain.source_note}",
    ]

    with out_path.open("w", encoding="utf-8", newline="") as f:
        for line in metadata_lines:
            f.write(line + "\n")
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(CSV_COLUMNS)
        for q in chain.quotes:
            writer.writerow(
                [
                    _format_decimal(q.strike),
                    "" if q.call_bid is None else _format_decimal(q.call_bid),
                    "" if q.call_ask is None else _format_decimal(q.call_ask),
                    "" if q.call_oi is None else str(q.call_oi),
                    "" if q.call_volume is None else str(q.call_volume),
                    "" if q.put_bid is None else _format_decimal(q.put_bid),
                    "" if q.put_ask is None else _format_decimal(q.put_ask),
                    "" if q.put_oi is None else str(q.put_oi),
                    "" if q.put_volume is None else str(q.put_volume),
                ]
            )
    return out_path


def _parse_optional_float(raw: str | None) -> float | None:
    if raw is None or not raw.strip():
        return None
    return float(raw.strip())


def _parse_optional_int(raw: str | None) -> int | None:
    if raw is None or not raw.strip():
        return None
    return int(float(raw.strip()))


def read_chain_csv(
    path: str | Path,
    *,
    contract: ContractConfig | None = None,
    spot: float | None = None,
    forward: float | None = None,
    futures_bid: float | None = None,
    futures_ask: float | None = None,
    expiry_date: date | None = None,
    as_of_date: date | None = None,
    validate: bool = True,
) -> OptionChain:
    """Load an OptionChain from CSV, reading optional `# key=value` metadata headers.

    Explicitly passed arguments override CSV header metadata (e.g., passing a
    `ContractConfig` overrides `lot_size` / `strike_step` / `tick_size`).
    """
    in_path = Path(path)
    metadata: dict[str, str] = {}
    data_lines: list[str] = []

    for line in in_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            body = stripped[1:].strip()
            if "=" in body:
                k, v = body.split("=", 1)
                metadata[k.strip()] = v.strip()
        else:
            data_lines.append(line)

    if contract is None:
        required_contract_keys = (
            "symbol",
            "display_name",
            "exchange",
            "currency",
            "exercise_style",
            "lot_size",
            "strike_step",
            "tick_size",
            "contract_as_of_date",
        )
        missing = [k for k in required_contract_keys if k not in metadata]
        if missing:
            raise ValueError(
                f"CSV is missing contract metadata {missing}; pass `contract=ContractConfig(...)` explicitly."
            )
        contract = ContractConfig(
            symbol=metadata["symbol"],
            display_name=metadata["display_name"],
            exchange=metadata["exchange"],
            currency=metadata["currency"],
            exercise_style=metadata["exercise_style"],  # type: ignore[arg-type]
            lot_size=int(metadata["lot_size"]),
            strike_step=float(metadata["strike_step"]),
            tick_size=float(metadata["tick_size"]),
            as_of_date=date.fromisoformat(metadata["contract_as_of_date"]),
        )

    resolved_spot = spot if spot is not None else float(metadata["spot"])
    resolved_forward = forward if forward is not None else float(metadata.get("forward", resolved_spot))
    resolved_fut_bid = (
        futures_bid if futures_bid is not None else float(metadata.get("futures_bid", resolved_forward))
    )
    resolved_fut_ask = (
        futures_ask if futures_ask is not None else float(metadata.get("futures_ask", resolved_forward))
    )
    resolved_expiry = (
        expiry_date if expiry_date is not None else date.fromisoformat(metadata["expiry_date"])
    )
    resolved_as_of = (
        as_of_date
        if as_of_date is not None
        else date.fromisoformat(metadata.get("as_of_date", contract.as_of_date.isoformat()))
    )
    is_synthetic = metadata.get("is_synthetic", "false").lower() == "true"
    source_note = metadata.get("source_note", f"Loaded from {in_path.name}")

    reader = csv.DictReader(data_lines)
    quotes: list[OptionQuote] = []
    for row in reader:
        strike_raw = row.get("strike")
        if strike_raw is None or not strike_raw.strip():
            raise ValueError("CSV row is missing a strike value.")
        quotes.append(
            OptionQuote(
                strike=float(strike_raw.strip()),
                call_bid=_parse_optional_float(row.get("call_bid")),
                call_ask=_parse_optional_float(row.get("call_ask")),
                put_bid=_parse_optional_float(row.get("put_bid")),
                put_ask=_parse_optional_float(row.get("put_ask")),
                call_oi=_parse_optional_int(row.get("call_oi")),
                call_volume=_parse_optional_int(row.get("call_volume")),
                put_oi=_parse_optional_int(row.get("put_oi")),
                put_volume=_parse_optional_int(row.get("put_volume")),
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
        quotes=tuple(quotes),
        is_synthetic=is_synthetic,
        source_note=source_note,
    )
    if validate:
        validate_option_chain(chain)
    return chain
