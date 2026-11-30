import type {
  BasketAnalysisDTO,
  ContractConfig,
  FittedLeg,
  KinkPoint,
  TailAnalysis,
  WindowSummary,
} from "./types";

const ZERO_TOL = 1e-7;
const BE_MERGE_TOL = 1e-6;

export function legPayoffAtSpot(leg: FittedLeg, spot: number, lotSize: number): number {
  const mult = lotSize * leg.signed_lots;
  if (leg.instrument === "call") {
    return mult * Math.max(spot - leg.strike, 0);
  }
  if (leg.instrument === "put") {
    return mult * Math.max(leg.strike - spot, 0);
  }
  return mult * (spot - leg.entry_price);
}

export function evaluateGrossAtSpot(
  legs: FittedLeg[],
  cashOffset: number,
  spot: number,
  lotSize: number
): number {
  let sum = cashOffset;
  for (const leg of legs) {
    sum += legPayoffAtSpot(leg, spot, lotSize);
  }
  return sum;
}

export function analyzeLegs(
  legs: FittedLeg[],
  contract: ContractConfig,
  spotGrid: number[],
  cashOffset = 0
): {
  analysis: BasketAnalysisDTO;
  grossCurve: number[];
  netCurve: number[];
} {
  const lot = contract.lot_size;
  let optionPremiumNet = 0;
  for (const leg of legs) {
    if (leg.instrument !== "linear") {
      optionPremiumNet += lot * leg.signed_lots * leg.entry_price;
    }
  }
  const cashOffsetCost = cashOffset;
  const totalEntryCost = optionPremiumNet + cashOffsetCost;

  const callLotsAt = new Map<number, number>();
  const putLotsAt = new Map<number, number>();
  let totalCallLots = 0;
  let totalPutLots = 0;
  let totalLinearLots = 0;

  for (const leg of legs) {
    if (leg.instrument === "call") {
      callLotsAt.set(leg.strike, (callLotsAt.get(leg.strike) ?? 0) + leg.signed_lots);
      totalCallLots += leg.signed_lots;
    } else if (leg.instrument === "put") {
      putLotsAt.set(leg.strike, (putLotsAt.get(leg.strike) ?? 0) + leg.signed_lots);
      totalPutLots += leg.signed_lots;
    } else {
      totalLinearLots += leg.signed_lots;
    }
  }

  const uniqueStrikes = Array.from(new Set([...callLotsAt.keys(), ...putLotsAt.keys()])).sort(
    (a, b) => a - b
  );
  const leftTailLots = totalLinearLots - totalPutLots;
  const rightTailLots = totalLinearLots + totalCallLots;
  const leftTailSlope = lot * leftTailLots;
  const rightTailSlope = lot * rightTailLots;

  let runningLots = leftTailLots;
  const kinks: KinkPoint[] = [];
  for (const strike of uniqueStrikes) {
    const delta = (callLotsAt.get(strike) ?? 0) + (putLotsAt.get(strike) ?? 0);
    const slopeLeft = lot * runningLots;
    const slopeRight = lot * (runningLots + delta);
    if (delta !== 0) {
      const gross = evaluateGrossAtSpot(legs, cashOffset, strike, lot);
      kinks.push({
        strike,
        gross_payoff: gross,
        net_pnl: gross - totalEntryCost,
        slope_left: slopeLeft,
        slope_right: slopeRight,
        slope_change: lot * delta,
      });
    }
    runningLots += delta;
  }

  const criticalXs = [0, ...uniqueStrikes];
  const criticalYs = criticalXs.map(
    (s) => evaluateGrossAtSpot(legs, cashOffset, s, lot) - totalEntryCost
  );

  const grossAtZero = evaluateGrossAtSpot(legs, cashOffset, 0, lot);
  const netAtZero = criticalYs[0];
  const leftAdverse = leftTailLots > 0;
  const rightUnboundedLoss = rightTailLots < 0;
  const rightUnboundedProfit = rightTailLots > 0;

  const warnings: string[] = [];
  if (rightUnboundedLoss) {
    warnings.push(
      `Unlimited loss on right tail (S -> +inf): net upside slope is ${rightTailSlope.toFixed(
        0
      )} ${contract.currency}/pt (${rightTailLots} net lots).`
    );
  }
  if (leftAdverse) {
    const ref = uniqueStrikes.length ? `strike ${uniqueStrikes[0]}` : "all levels";
    warnings.push(
      `Adverse left-tail slope below ${ref}: P&L falls by ${leftTailSlope.toFixed(
        0
      )} ${contract.currency}/pt toward S=0 (net P&L at S=0 is ${netAtZero.toLocaleString(
        "en-IN",
        { maximumFractionDigits: 0 }
      )} ${contract.currency}).`
    );
  }

  const tails: TailAnalysis = {
    left_tail_slope: leftTailSlope,
    right_tail_slope: rightTailSlope,
    gross_payoff_at_zero: grossAtZero,
    net_pnl_at_zero: netAtZero,
    left_tail_adverse: leftAdverse,
    right_tail_unbounded_loss: rightUnboundedLoss,
    right_tail_unbounded_profit: rightUnboundedProfit,
    warnings,
  };

  const minFinite = Math.min(...criticalYs);
  const maxFinite = Math.max(...criticalYs);
  const minNetPnl = rightUnboundedLoss ? "-infinity" : minFinite;
  const maxNetPnl = rightUnboundedProfit ? "infinity" : maxFinite;
  const maxLoss = rightUnboundedLoss ? "infinity" : Math.max(0, -minFinite);
  const maxProfit = rightUnboundedProfit ? "infinity" : Math.max(0, maxFinite);

  // Analytical break-evens across [0, +inf)
  const rawBe: number[] = [];
  const flatIntervals: [number, number | null][] = [];
  for (let i = 0; i < criticalXs.length - 1; i++) {
    const x0 = criticalXs[i];
    const x1 = criticalXs[i + 1];
    const y0 = criticalYs[i];
    const y1 = criticalYs[i + 1];
    const z0 = Math.abs(y0) <= ZERO_TOL;
    const z1 = Math.abs(y1) <= ZERO_TOL;
    if (z0 && z1) {
      flatIntervals.push([x0, x1]);
    } else {
      if (z0) rawBe.push(x0);
      if (z1) rawBe.push(x1);
      if ((y0 < -ZERO_TOL && y1 > ZERO_TOL) || (y0 > ZERO_TOL && y1 < -ZERO_TOL)) {
        rawBe.push(x0 - (y0 * (x1 - x0)) / (y1 - y0));
      }
    }
  }
  const xLast = criticalXs[criticalXs.length - 1];
  const yLast = criticalYs[criticalYs.length - 1];
  if (Math.abs(yLast) <= ZERO_TOL && rightTailLots === 0) {
    flatIntervals.push([xLast, null]);
  } else if (Math.abs(yLast) <= ZERO_TOL) {
    rawBe.push(xLast);
  } else if (rightTailLots !== 0) {
    if ((yLast < -ZERO_TOL && rightTailSlope > 0) || (yLast > ZERO_TOL && rightTailSlope < 0)) {
      const root = xLast - yLast / rightTailSlope;
      if (root >= xLast - BE_MERGE_TOL) {
        rawBe.push(Math.max(xLast, root));
      }
    }
  }

  rawBe.sort((a, b) => a - b);
  const breakEvens: number[] = [];
  for (const pt of rawBe) {
    const inFlat = flatIntervals.some(([s, e]) =>
      e === null ? pt >= s - BE_MERGE_TOL : pt >= s - BE_MERGE_TOL && pt <= e + BE_MERGE_TOL
    );
    if (inFlat) continue;
    if (!breakEvens.length || Math.abs(pt - breakEvens[breakEvens.length - 1]) > BE_MERGE_TOL) {
      breakEvens.push(pt);
    }
  }

  const grossCurve = spotGrid.map((s) => evaluateGrossAtSpot(legs, cashOffset, s, lot));
  const netCurve = grossCurve.map((g) => g - totalEntryCost);

  const sMin = spotGrid[0];
  const sMax = spotGrid[spotGrid.length - 1];
  const wCrit = [sMin, sMax, ...kinks.filter((k) => k.strike > sMin && k.strike < sMax).map((k) => k.strike)];
  const wVals = wCrit.map((s) => evaluateGrossAtSpot(legs, cashOffset, s, lot) - totalEntryCost);
  const wMin = Math.min(...wVals);
  const wMax = Math.max(...wVals);
  const globalExceeds = rightUnboundedLoss || minFinite < wMin - ZERO_TOL;

  const windowSummary: WindowSummary = {
    s_min: sMin,
    s_max: sMax,
    window_min_net_pnl: wMin,
    window_max_net_pnl: wMax,
    global_loss_exceeds_window: globalExceeds,
    note: rightUnboundedLoss
      ? `Behaviour outside ${sMin} to ${sMax} is not part of the drawn window but is checked analytically: right tail has unlimited loss.`
      : globalExceeds
        ? `Loss outside the drawn window (${sMin} to ${sMax}) reaches ${Math.round(
            minFinite
          ).toLocaleString("en-IN")} ${contract.currency}, worse than the ${Math.round(
            wMin
          ).toLocaleString("en-IN")} ${contract.currency} inside the window.`
        : `Checked analytically outside ${sMin} to ${sMax}; no larger loss occurs outside this window.`,
  };

  const requiresMargin = legs.some((l) => l.side === "SELL" || l.instrument === "linear");

  return {
    grossCurve,
    netCurve,
    analysis: {
      lot_size: lot,
      currency: contract.currency,
      cash_offset: cashOffset,
      cost: {
        option_premium_net: optionPremiumNet,
        cash_offset_cost: cashOffsetCost,
        estimated_charges: 0,
        total_entry_cost: totalEntryCost,
      },
      kinks,
      tails,
      min_net_pnl: minNetPnl,
      max_net_pnl: maxNetPnl,
      max_loss: maxLoss,
      max_profit: maxProfit,
      is_max_loss_unlimited: rightUnboundedLoss,
      is_max_profit_unlimited: rightUnboundedProfit,
      break_evens: breakEvens,
      window_summary: windowSummary,
      requires_margin: requiresMargin,
    },
  };
}
