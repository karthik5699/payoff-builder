import type { ControlNode, OptionChain } from "./engine/types";

export type PresetId =
  | "bull_spread"
  | "range_bound"
  | "big_move"
  | "bear_spread"
  | "butterfly"
  | "flat";

export interface PresetMeta {
  id: PresetId;
  label: string;
  summary: string;
}

export const PRESETS: PresetMeta[] = [
  { id: "bull_spread", label: "Bullish spread", summary: "Capped upside profit, limited downside" },
  { id: "range_bound", label: "Range bound", summary: "Profit near spot, protected wings" },
  { id: "big_move", label: "Big move", summary: "Profit on sharp rally or sell-off" },
  { id: "bear_spread", label: "Bearish spread", summary: "Profit if NIFTY falls below spot" },
  { id: "butterfly", label: "Pin at spot", summary: "Peak payoff right around spot strike" },
  { id: "flat", label: "Flat line", summary: "Start from zero and shape every node" },
];

export function snapToStrike(value: number, step: number): number {
  return Math.round(value / step) * step;
}

/**
 * Generates 9 evenly distributed listed strikes inside [spot*(1-windowPct), spot*(1+windowPct)]:
 * 4 nodes left of the spot strike, 1 anchor at the spot strike, and 4 nodes right of spot.
 */
export function buildNodeStrikes(chain: OptionChain, windowPct: number): number[] {
  const step = chain.contract.strike_step;
  const spotStrike = snapToStrike(chain.spot, step);
  const halfSpan = Math.max(4 * step, snapToStrike(chain.spot * windowPct, step));

  const fractions = [-1, -0.72, -0.45, -0.2, 0, 0.2, 0.45, 0.72, 1];
  const minListed = chain.quotes[0].strike;
  const maxListed = chain.quotes[chain.quotes.length - 1].strike;

  const strikes: number[] = [];
  for (const frac of fractions) {
    let s = snapToStrike(spotStrike + frac * halfSpan, step);
    s = Math.max(minListed, Math.min(maxListed, s));
    if (strikes.length > 0 && s <= strikes[strikes.length - 1]) {
      s = Math.min(maxListed, strikes[strikes.length - 1] + step);
    }
    strikes.push(s);
  }
  return strikes;
}

export function buildPresetNodes(
  chain: OptionChain,
  windowPct: number,
  preset: PresetId
): ControlNode[] {
  const strikes = buildNodeStrikes(chain, windowPct);
  const spotStrike = strikes[4];
  const lot = chain.contract.lot_size;
  const halfSpan = Math.max(strikes[8] - spotStrike, 1);

  return strikes.map((strike, idx) => {
    const d = strike - spotStrike;
    const norm = d / halfSpan; // -1 .. +1
    let val = 0;

    switch (preset) {
      case "bull_spread": {
        // Classic bull call spread shape: flat loss below spot, rising through +2.5%, capped above
        const kLow = spotStrike - 0.1 * halfSpan;
        const kHigh = spotStrike + 0.5 * halfSpan;
        const width = kHigh - kLow;
        const debit = 0.44 * width;
        val = lot * (Math.max(strike - kLow, 0) - Math.max(strike - kHigh, 0) - debit);
        break;
      }
      case "range_bound": {
        // Iron condor shape: profit in center +-2%, defined loss outside +-4%
        const inner = 0.38 * halfSpan;
        const outer = 0.78 * halfSpan;
        const wing = outer - inner;
        const credit = 0.34 * wing;
        const lossDist = Math.max(0, Math.abs(d) - inner);
        val = lot * (credit - Math.min(lossDist, wing));
        break;
      }
      case "big_move": {
        // Strangle / straddle V-shape: small loss near spot, rising profit on either wing
        const kPut = spotStrike - 0.2 * halfSpan;
        const kCall = spotStrike + 0.2 * halfSpan;
        const debit = 0.38 * halfSpan;
        val = lot * (Math.max(kPut - strike, 0) + Math.max(strike - kCall, 0) - debit);
        break;
      }
      case "bear_spread": {
        const kHigh = spotStrike + 0.1 * halfSpan;
        const kLow = spotStrike - 0.5 * halfSpan;
        const width = kHigh - kLow;
        const debit = 0.44 * width;
        val = lot * (Math.max(kHigh - strike, 0) - Math.max(kLow - strike, 0) - debit);
        break;
      }
      case "butterfly": {
        const wing = 0.5 * halfSpan;
        const debit = 0.24 * wing;
        val = lot * (Math.max(0, wing - Math.abs(d)) - debit);
        break;
      }
      case "flat":
        val = 0;
        break;
    }

    // Round cleanly to nearest ₹250 for tidy starting handles
    const rounded = Math.round(val / 250) * 250;
    return {
      id: `n-${idx}-${strike}`,
      strike,
      value: Number.isFinite(norm) ? rounded : 0,
      isSpotAnchor: idx === 4,
    };
  });
}

export function buildEvaluationGrid(nodes: ControlNode[], strikeStep: number): number[] {
  const sorted = [...nodes].sort((a, b) => a.strike - b.strike);
  const sMin = sorted[0].strike;
  const sMax = sorted[sorted.length - 1].strike;

  // Include every listed strike inside [sMin, sMax] plus exact node strikes
  const pts = new Set<number>();
  for (const n of sorted) pts.add(n.strike);
  const stride = sMax - sMin > 30 * strikeStep ? strikeStep * 2 : strikeStep;
  for (let s = sMin; s <= sMax + 1e-6; s += stride) {
    pts.add(Math.round(s / strikeStep) * strikeStep);
  }
  return Array.from(pts).sort((a, b) => a - b);
}

export function interpolateNodes(nodes: ControlNode[], spotGrid: number[]): number[] {
  const sorted = [...nodes].sort((a, b) => a.strike - b.strike);
  const n = sorted.length;
  const leftSlope =
    n >= 2 ? (sorted[1].value - sorted[0].value) / Math.max(sorted[1].strike - sorted[0].strike, 1e-9) : 0;
  const rightSlope =
    n >= 2
      ? (sorted[n - 1].value - sorted[n - 2].value) /
        Math.max(sorted[n - 1].strike - sorted[n - 2].strike, 1e-9)
      : 0;
  return spotGrid.map((s) => {
    if (s <= sorted[0].strike) return sorted[0].value + leftSlope * (s - sorted[0].strike);
    if (s >= sorted[n - 1].strike) {
      return sorted[n - 1].value + rightSlope * (s - sorted[n - 1].strike);
    }
    for (let i = 0; i < n - 1; i++) {
      const a = sorted[i];
      const b = sorted[i + 1];
      if (s >= a.strike && s <= b.strike) {
        const t = (s - a.strike) / Math.max(b.strike - a.strike, 1e-9);
        return a.value + t * (b.value - a.value);
      }
    }
    return sorted[n - 1].value;
  });
}
