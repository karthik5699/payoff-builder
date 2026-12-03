import rawConfig from "../../../config/nifty50.json";
import type {
  ContractConfig,
  NiftyAppConfig,
  OptionChain,
  OptionQuote,
  SyntheticChainConfig,
} from "./types";

export const DEFAULT_APP_CONFIG = rawConfig as NiftyAppConfig;

function erfc(x: number): number {
  const z = Math.abs(x);
  const t = 1.0 / (1.0 + 0.5 * z);
  const ans =
    t *
    Math.exp(
      -z * z -
        1.26551223 +
        t *
          (1.00002368 +
            t *
              (0.37409196 +
                t *
                  (0.09678418 +
                    t *
                      (-0.18628806 +
                        t *
                          (0.27886807 +
                            t *
                              (-1.13520398 +
                                t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))))
    );
  return x >= 0.0 ? ans : 2.0 - ans;
}

function normCdf(x: number): number {
  return 0.5 * erfc(-x / Math.SQRT2);
}

export function blackScholesEuropean(
  spot: number,
  strike: number,
  tYears: number,
  r: number,
  q: number,
  iv: number
): [number, number] {
  if (tYears <= 0) {
    return [Math.max(spot - strike, 0), Math.max(strike - spot, 0)];
  }
  const df = Math.exp(-r * tYears);
  const forward = spot * Math.exp((r - q) * tYears);
  const sqrtT = Math.sqrt(tYears);
  const sigmaSqrtT = iv * sqrtT;
  const d1 = (Math.log(forward / strike) + 0.5 * iv * iv * tYears) / sigmaSqrtT;
  const d2 = d1 - sigmaSqrtT;
  const call = df * (forward * normCdf(d1) - strike * normCdf(d2));
  const put = df * (strike * normCdf(-d2) - forward * normCdf(-d1));
  return [Math.max(0, call), Math.max(0, put)];
}

function roundDownTick(price: number, tick: number): number {
  const ticks = Math.floor(price / tick + 1e-12);
  return Number((Math.max(0, ticks) * tick).toFixed(6));
}

function roundUpTick(price: number, tick: number): number {
  const ticks = Math.ceil(price / tick - 1e-12);
  return Number((Math.max(0, ticks) * tick).toFixed(6));
}

function roundNearestTick(price: number, tick: number): number {
  const ticks = Math.round(price / tick);
  return Number((Math.max(0, ticks) * tick).toFixed(6));
}

function quoteWithSpread(
  mid: number,
  absMoneyness: number,
  baseSpreadPct: number,
  minSpreadTicks: number,
  tick: number
): [number, number] {
  const effPct = baseSpreadPct * (1.0 + 12.0 * absMoneyness);
  const half = Math.max(0.5 * mid * effPct, 0.5 * minSpreadTicks * tick);
  const bid = roundDownTick(Math.max(0, mid - half), tick);
  let ask = roundUpTick(mid + half, tick);
  const minSpread = minSpreadTicks * tick;
  if (ask - bid + 1e-12 < minSpread) {
    ask = roundUpTick(bid + minSpread, tick);
  }
  if (ask === 0) {
    ask = Number(tick.toFixed(6));
  }
  return [bid, ask];
}

function syntheticLiquidity(
  strike: number,
  forward: number,
  strikeStep: number,
  isCall: boolean
): [number, number] {
  const m = Math.log(strike / forward);
  const center = isCall ? 0.025 : -0.025;
  const dist = Math.abs(m - center);
  const baseOi = 180_000 * Math.exp(-((dist / 0.055) ** 2));
  const stepIdx = Math.round(strike / strikeStep);
  const boost = stepIdx % 10 === 0 ? 1.65 : stepIdx % 2 === 0 ? 1.25 : 1.0;
  const oi = Math.max(250, Math.round((baseOi * boost) / 50) * 50);
  const vol = Math.max(
    50,
    Math.round((oi * (0.35 + 0.45 * Math.exp(-((m / 0.03) ** 2)))) / 25) * 25
  );
  return [oi, vol];
}

function addDaysIso(isoDate: string, days: number): string {
  const [y, m, d] = isoDate.split("-").map(Number);
  const dt = new Date(Date.UTC(y, m - 1, d + days));
  return dt.toISOString().slice(0, 10);
}

export function generateSyntheticChain(
  contract: ContractConfig,
  params: SyntheticChainConfig = DEFAULT_APP_CONFIG.proposed_defaults.synthetic_chain
): OptionChain {
  const tYears = params.days_to_expiry / 365.0;
  const forward = params.spot * Math.exp((params.risk_free_rate - params.dividend_yield) * tYears);
  const halfFut = 0.5 * params.futures_spread_ticks * contract.tick_size;
  const futuresBid = roundDownTick(forward - halfFut, contract.tick_size);
  const futuresAsk = Math.max(futuresBid, roundUpTick(forward + halfFut, contract.tick_size));

  const step = contract.strike_step;
  const lowStrike = Math.max(step, Math.floor((params.spot * (1 - params.window_pct)) / step) * step);
  const highStrike = Math.ceil((params.spot * (1 + params.window_pct)) / step) * step;
  const nSteps = Math.round((highStrike - lowStrike) / step);

  const quotes: OptionQuote[] = [];
  for (let i = 0; i <= nSteps; i++) {
    const strike = Number((lowStrike + i * step).toFixed(6));
    const logM = Math.log(strike / forward);
    const m10 = logM / 0.1;
    const iv = Math.max(
      0.05,
      params.base_iv - params.skew_per_10pct_otm * m10 + params.smile_curvature * m10 * m10
    );
    const [cMid, pMid] = blackScholesEuropean(
      params.spot,
      strike,
      tYears,
      params.risk_free_rate,
      params.dividend_yield,
      iv
    );
    const absM = Math.abs(logM);
    const [call_bid, call_ask] = quoteWithSpread(
      cMid,
      absM,
      params.base_spread_pct,
      params.min_spread_ticks,
      contract.tick_size
    );
    const [put_bid, put_ask] = quoteWithSpread(
      pMid,
      absM,
      params.base_spread_pct,
      params.min_spread_ticks,
      contract.tick_size
    );
    const [call_oi, call_volume] = syntheticLiquidity(strike, forward, step, true);
    const [put_oi, put_volume] = syntheticLiquidity(strike, forward, step, false);

    quotes.push({
      strike,
      call_bid,
      call_ask,
      put_bid,
      put_ask,
      call_oi,
      call_volume,
      put_oi,
      put_volume,
    });
  }

  return {
    contract,
    spot: params.spot,
    forward: roundNearestTick(forward, contract.tick_size),
    futures_bid: futuresBid,
    futures_ask: futuresAsk,
    expiry_date: addDaysIso(contract.as_of_date, params.days_to_expiry),
    as_of_date: contract.as_of_date,
    quotes,
    is_synthetic: true,
    source_note: `Synthetic Black-Scholes chain (DTE=${params.days_to_expiry}, base IV=${(
      params.base_iv * 100
    ).toFixed(1)}%). Not live market data.`,
    schema_version: "1.1",
    data_mode: "synthetic",
  };
}

function isFiniteNonNeg(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v) && v >= 0;
}

function isFinitePos(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v) && v > 0;
}

/**
 * Validates and normalizes an OptionChain loaded from JSON (e.g. `./chain.json`).
 * Returns null if schema, strike ordering, bid/ask invariants, or window coverage fail.
 */
export function validateLoadedChain(raw: unknown): OptionChain | null {
  if (!raw || typeof raw !== "object") return null;
  const obj = raw as Record<string, unknown>;

  const cRaw = obj.contract;
  if (!cRaw || typeof cRaw !== "object") return null;
  const c = cRaw as Record<string, unknown>;
  if (
    typeof c.symbol !== "string" ||
    typeof c.display_name !== "string" ||
    typeof c.exchange !== "string" ||
    typeof c.currency !== "string" ||
    c.exercise_style !== "european" ||
    !isFinitePos(c.lot_size) ||
    !isFinitePos(c.strike_step) ||
    !isFinitePos(c.tick_size) ||
    typeof c.as_of_date !== "string"
  ) {
    return null;
  }

  const spot = obj.spot;
  const forward = obj.forward;
  const futuresBid = obj.futures_bid;
  const futuresAsk = obj.futures_ask;
  if (
    !isFinitePos(spot) ||
    !isFinitePos(forward) ||
    !isFiniteNonNeg(futuresBid) ||
    !isFiniteNonNeg(futuresAsk) ||
    futuresBid > futuresAsk + 1e-6 ||
    typeof obj.expiry_date !== "string" ||
    typeof obj.as_of_date !== "string" ||
    typeof obj.source_note !== "string" ||
    typeof obj.is_synthetic !== "boolean" ||
    !Array.isArray(obj.quotes) ||
    obj.quotes.length < 11
  ) {
    return null;
  }

  const normalizedQuotes: OptionQuote[] = [];
  let prevStrike = -Infinity;
  let validCallAskCount = 0;
  let validPutAskCount = 0;

  for (const item of obj.quotes) {
    if (!item || typeof item !== "object") return null;
    const q = item as Record<string, unknown>;
    if (
      !isFinitePos(q.strike) ||
      !isFiniteNonNeg(q.call_bid) ||
      !isFiniteNonNeg(q.call_ask) ||
      !isFiniteNonNeg(q.put_bid) ||
      !isFiniteNonNeg(q.put_ask)
    ) {
      return null;
    }
    if (q.call_bid > q.call_ask + 1e-6 || q.put_bid > q.put_ask + 1e-6) {
      return null;
    }
    const strike = Number(q.strike.toFixed(6));
    if (strike <= prevStrike) return null;
    prevStrike = strike;

    if (q.call_ask > 0) validCallAskCount++;
    if (q.put_ask > 0) validPutAskCount++;

    normalizedQuotes.push({
      strike,
      call_bid: q.call_bid,
      call_ask: q.call_ask,
      put_bid: q.put_bid,
      put_ask: q.put_ask,
      call_oi: isFiniteNonNeg(q.call_oi) ? q.call_oi : 0,
      call_volume: isFiniteNonNeg(q.call_volume) ? q.call_volume : 0,
      put_oi: isFiniteNonNeg(q.put_oi) ? q.put_oi : 0,
      put_volume: isFiniteNonNeg(q.put_volume) ? q.put_volume : 0,
    });
  }

  const minStrike = normalizedQuotes[0].strike;
  const maxStrike = normalizedQuotes[normalizedQuotes.length - 1].strike;
  if (minStrike > spot * 0.97 || maxStrike < spot * 1.03) return null;
  if (validCallAskCount < 4 || validPutAskCount < 4) return null;

  const contract: ContractConfig = {
    symbol: c.symbol,
    display_name: c.display_name,
    exchange: c.exchange,
    currency: c.currency,
    exercise_style: "european",
    lot_size: Math.round(c.lot_size),
    strike_step: Number(c.strike_step.toFixed(6)),
    tick_size: Number(c.tick_size.toFixed(6)),
    as_of_date: c.as_of_date,
    ...(typeof c.notes === "string" ? { notes: c.notes } : {}),
  };

  return {
    contract,
    spot,
    forward,
    futures_bid: futuresBid,
    futures_ask: futuresAsk,
    expiry_date: obj.expiry_date,
    as_of_date: obj.as_of_date,
    quotes: normalizedQuotes,
    is_synthetic: obj.is_synthetic,
    source_note: obj.source_note,
    ...(typeof obj.schema_version === "string" ? { schema_version: obj.schema_version } : {}),
    ...(typeof obj.updated_at === "string" ? { updated_at: obj.updated_at } : {}),
    ...(typeof obj.data_mode === "string" ? { data_mode: obj.data_mode } : {}),
  };
}

/**
 * Fetches `./chain.json` (or `VITE_CHAIN_URL`) with `cache: "no-store"`, validates schema
 * and quote integrity, and falls back cleanly to `generateSyntheticChain(fallbackContract)`
 * on any network, timeout, parse, or validation error.
 */
export async function loadLiveChain(
  fallbackContract: ContractConfig,
  url?: string
): Promise<OptionChain> {
  const envUrl = (import.meta as { env?: Record<string, string | undefined> }).env
    ?.VITE_CHAIN_URL;
  const targetUrl = url ?? envUrl ?? "./chain.json";

  if (typeof fetch !== "function") {
    return generateSyntheticChain(fallbackContract);
  }

  const controller = typeof AbortController === "function" ? new AbortController() : null;
  const timer = controller ? setTimeout(() => controller.abort(), 5000) : null;

  try {
    const resp = await fetch(targetUrl, {
      cache: "no-store",
      ...(controller ? { signal: controller.signal } : {}),
    });
    if (!resp.ok) {
      return generateSyntheticChain(fallbackContract);
    }
    const raw: unknown = await resp.json();
    const validated = validateLoadedChain(raw);
    if (!validated) {
      return generateSyntheticChain(fallbackContract);
    }
    return validated;
  } catch {
    return generateSyntheticChain(fallbackContract);
  } finally {
    if (timer !== null) clearTimeout(timer);
  }
}
