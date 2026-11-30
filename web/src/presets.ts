import type { ControlNode, OptionChain, OptionQuote } from "./engine/types";

export type PresetId =
  | "bull_spread"
  | "bear_spread"
  | "range_bound"
  | "big_move"
  | "butterfly"
  | "flat";

export interface PresetMeta {
  id: PresetId;
  label: string;
  summary: string;
}

export const PRESETS: PresetMeta[] = [
  { id: "bull_spread", label: "Bullish", summary: "Capped upside profit, defined downside risk" },
  { id: "bear_spread", label: "Bearish", summary: "Profit if NIFTY falls, defined upside risk" },
  { id: "range_bound", label: "Range bound", summary: "Profit near spot, protected wings" },
  { id: "big_move", label: "Big move", summary: "Profit on a sharp rally or sell-off" },
  { id: "butterfly", label: "Butterfly", summary: "Peak payoff centered right around spot" },
  { id: "flat", label: "Flat", summary: "Start from zero and shape every node" },
];

export function snapToStrike(value: number, step: number): number {
  return Math.round(value / step) * step;
}

function findNearestQuote(chain: OptionChain, strike: number): OptionQuote | null {
  if (chain.quotes.length === 0) return null;
  let best = chain.quotes[0];
  let bestDist = Math.abs(best.strike - strike);
  for (let i = 1; i < chain.quotes.length; i++) {
    const d = Math.abs(chain.quotes[i].strike - strike);
    if (d < bestDist) {
      bestDist = d;
      best = chain.quotes[i];
    }
  }
  return best;
}

/**
 * Generates 7 evenly spaced listed strikes inside [spot*(1-windowPct), spot*(1+windowPct)]:
 * 3 nodes left of the spot strike, 1 anchor at the spot strike, and 3 nodes right of spot.
 */
export function buildNodeStrikes(chain: OptionChain, windowPct: number): number[] {
  const step = chain.contract.strike_step;
  const spotStrike = snapToStrike(chain.spot, step);
  const halfSpan = Math.max(3 * step, snapToStrike(chain.spot * windowPct, step));

  const fractions = [-1, -0.64, -0.32, 0, 0.32, 0.64, 1];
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
  const spotIdx = 3;
  const spotStrike = strikes[spotIdx];
  const lot = chain.contract.lot_size;

  const kLeftOuter = strikes[1];
  const kLeftInner = strikes[2];
  const kRightInner = strikes[4];
  const kRightOuter = strikes[5];

  const qSpot = findNearestQuote(chain, spotStrike);
  const qLeftOuter = findNearestQuote(chain, kLeftOuter);
  const qLeftInner = findNearestQuote(chain, kLeftInner);
  const qRightInner = findNearestQuote(chain, kRightInner);
  const qRightOuter = findNearestQuote(chain, kRightOuter);

  return strikes.map((strike, idx) => {
    let val = 0;

    switch (preset) {
      case "bull_spread": {
        // Bull Call Spread: Buy ATM CE (spotStrike), Sell OTM CE (kRightOuter)
        const buyAsk = qSpot ? qSpot.call_ask : 0.35 * (kRightOuter - spotStrike);
        const sellBid = qRightOuter ? qRightOuter.call_bid : 0.05 * (kRightOuter - spotStrike);
        val =
          lot *
          (Math.max(strike - spotStrike, 0) -
            Math.max(strike - kRightOuter, 0) -
            (buyAsk - sellBid));
        break;
      }
      case "bear_spread": {
        // Bear Put Spread: Buy ATM PE (spotStrike), Sell OTM PE (kLeftOuter)
        const buyAsk = qSpot ? qSpot.put_ask : 0.3 * (spotStrike - kLeftOuter);
        const sellBid = qLeftOuter ? qLeftOuter.put_bid : 0.05 * (spotStrike - kLeftOuter);
        val =
          lot *
          (Math.max(spotStrike - strike, 0) -
            Math.max(kLeftOuter - strike, 0) -
            (buyAsk - sellBid));
        break;
      }
      case "range_bound": {
        // Iron Condor: Buy kLeftOuter PE, Sell kLeftInner PE, Sell kRightInner CE, Buy kRightOuter CE
        const pLong = qLeftOuter ? qLeftOuter.put_ask : 40;
        const pShort = qLeftInner ? qLeftInner.put_bid : 105;
        const cShort = qRightInner ? qRightInner.call_bid : 120;
        const cLong = qRightOuter ? qRightOuter.call_ask : 40;
        const netCredit = pShort - pLong + (cShort - cLong);
        val =
          lot *
          (Math.max(kLeftOuter - strike, 0) -
            Math.max(kLeftInner - strike, 0) -
            Math.max(strike - kRightInner, 0) +
            Math.max(strike - kRightOuter, 0) +
            netCredit);
        break;
      }
      case "big_move": {
        // Long Strangle: Buy kLeftInner PE + Buy kRightInner CE
        const pAsk = qLeftInner ? qLeftInner.put_ask : 110;
        const cAsk = qRightInner ? qRightInner.call_ask : 125;
        val =
          lot *
          (Math.max(kLeftInner - strike, 0) + Math.max(strike - kRightInner, 0) - (pAsk + cAsk));
        break;
      }
      case "butterfly": {
        // Iron Butterfly: Buy kLeftInner PE, Sell spotStrike PE & CE, Buy kRightInner CE
        const pWing = qLeftInner ? qLeftInner.put_ask : 110;
        const pAtm = qSpot ? qSpot.put_bid : 245;
        const cAtm = qSpot ? qSpot.call_bid : 290;
        const cWing = qRightInner ? qRightInner.call_ask : 125;
        const netCredit = pAtm + cAtm - pWing - cWing;
        val =
          lot *
          (Math.max(kLeftInner - strike, 0) -
            Math.max(spotStrike - strike, 0) -
            Math.max(strike - spotStrike, 0) +
            Math.max(strike - kRightInner, 0) +
            netCredit);
        break;
      }
      case "flat":
        val = 0;
        break;
    }

    const rounded = Math.round(val / 250) * 250;
    return {
      id: `n-${idx}-${strike}`,
      strike,
      value: Number.isFinite(rounded) ? rounded : 0,
      isSpotAnchor: idx === spotIdx,
    };
  });
}

export function buildEvaluationGrid(nodes: ControlNode[], strikeStep: number): number[] {
  const sorted = [...nodes].sort((a, b) => a.strike - b.strike);
  const sMin = sorted[0].strike;
  const sMax = sorted[sorted.length - 1].strike;

  // Include every listed strike inside [sMin, sMax] up to 80 steps (covers +-5% and +-8% exactly)
  const pts = new Set<number>();
  for (const n of sorted) pts.add(n.strike);
  const stride = sMax - sMin > 80 * strikeStep ? strikeStep * 2 : strikeStep;
  for (let s = sMin; s <= sMax + 1e-6; s += stride) {
    pts.add(Math.round(s / strikeStep) * strikeStep);
  }
  return Array.from(pts).sort((a, b) => a - b);
}

export function interpolateNodes(nodes: ControlNode[], spotGrid: number[]): number[] {
  const sorted = [...nodes].sort((a, b) => a.strike - b.strike);
  const n = sorted.length;
  const leftSlope =
    n >= 2
      ? (sorted[1].value - sorted[0].value) / Math.max(sorted[1].strike - sorted[0].strike, 1e-9)
      : 0;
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
