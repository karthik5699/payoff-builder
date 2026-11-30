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
  };
}
