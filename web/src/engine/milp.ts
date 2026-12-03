import type { LegacyHighs } from "highs";
import { buildEvaluationGrid, interpolateNodes, snapToStrike } from "../presets";
import { analyzeLegs, evaluateGrossAtSpot } from "./payoff";
import {
  ANALYSIS_DISCLAIMER,
  type AchievableMoveResult,
  type ControlNode,
  type FitRequest,
  type FitResponse,
  type FittedLeg,
  type OptionChain,
  type QuoteSide,
} from "./types";

interface ColumnSpec {
  groupId: string;
  instrument: "call" | "put" | "linear";
  side: "BUY" | "SELL";
  strike: number;
  price: number;
  quoteSide: QuoteSide;
  costPerLot: number;
  rightTailDelta: number;
  targetCol: number[];
  pnlVertexCol: number[];
}

function normalizeStrike(strike: number): number {
  return Number(strike.toFixed(6));
}

function isValidBuyQuote(bid: number, ask: number): boolean {
  return (
    Number.isFinite(ask) &&
    ask > 0 &&
    (!Number.isFinite(bid) || (bid >= 0 && bid <= ask + 1e-6))
  );
}

function isValidSellQuote(bid: number, ask: number): boolean {
  return (
    Number.isFinite(bid) &&
    bid > 0 &&
    (!Number.isFinite(ask) || (ask > 0 && bid <= ask + 1e-6))
  );
}

function buildWeights(spotGrid: number[], spotCenter: number): number[] {
  const m = spotGrid.length;
  const span = Math.max(spotGrid[m - 1] - spotGrid[0], 1);
  const sigma = Math.max(0.25 * span, 1);
  const raw = spotGrid.map(
    (s) => 0.25 + 0.75 * Math.exp(-0.5 * ((s - spotCenter) / sigma) ** 2)
  );
  const sum = raw.reduce((a, b) => a + b, 0);
  return raw.map((w) => (w * m) / sum);
}

function autoMaxLots(spotGrid: number[], targetValues: number[], lotSize: number): number {
  let maxSlope = 0;
  for (let i = 0; i < spotGrid.length - 1; i++) {
    const dx = Math.max(spotGrid[i + 1] - spotGrid[i], 1e-9);
    maxSlope = Math.max(maxSlope, Math.abs((targetValues[i + 1] - targetValues[i]) / dx));
  }
  return Math.max(4, Math.min(18, Math.ceil(maxSlope / lotSize) + 2));
}

function buildAugmentedGrid(
  spotGrid: number[],
  targetValues: number[],
  strikeStep: number
): { grid: number[]; target: number[] } {
  const n = spotGrid.length;
  if (n < 2) return { grid: spotGrid, target: targetValues };
  const sMin = spotGrid[0];
  const sMax = spotGrid[n - 1];
  const leftSlope = (targetValues[1] - targetValues[0]) / Math.max(spotGrid[1] - sMin, 1e-9);
  const rightSlope =
    (targetValues[n - 1] - targetValues[n - 2]) / Math.max(sMax - spotGrid[n - 2], 1e-9);
  const ext = 4 * strikeStep;
  const sLeft = Math.max(0, sMin - ext);
  const sRight = sMax + ext;
  return {
    grid: [sLeft, ...spotGrid, sRight],
    target: [
      targetValues[0] + leftSlope * (sLeft - sMin),
      ...targetValues,
      targetValues[n - 1] + rightSlope * (sRight - sMax),
    ],
  };
}

function buildColumns(
  chain: OptionChain,
  req: FitRequest,
  evalGrid: number[]
): { cols: ColumnSpec[]; vertices: number[] } {
  const lot = chain.contract.lot_size;
  const step = chain.contract.strike_step;
  const sMin = req.spot_grid[0];
  const sMax = req.spot_grid[req.spot_grid.length - 1];
  const bandHalf = 4 * step;

  const candidates = chain.quotes.filter(
    (q) => q.strike >= sMin + step - 1e-6 && q.strike <= sMax - step + 1e-6
  );
  const quotes = candidates.length > 0 ? candidates : chain.quotes;

  const vertices = [0, ...quotes.map((q) => normalizeStrike(q.strike))];
  const cols: ColumnSpec[] = [];

  for (const q of quotes) {
    const strike = normalizeStrike(q.strike);
    const callOk = strike >= chain.forward - bandHalf - 1e-6;
    const putOk = strike <= chain.forward + bandHalf + 1e-6;

    if (callOk) {
      const canBuy = isValidBuyQuote(q.call_bid, q.call_ask);
      const canSell = req.allow_short_options && isValidSellQuote(q.call_bid, q.call_ask);
      if (canBuy || canSell) {
        const intrGrid = evalGrid.map((s) => Math.max(s - strike, 0));
        const intrVert = vertices.map((s) => Math.max(s - strike, 0));
        if (canBuy) {
          const buyCost = lot * q.call_ask;
          cols.push({
            groupId: `call:${strike}`,
            instrument: "call",
            side: "BUY",
            strike,
            price: q.call_ask,
            quoteSide: "ask",
            costPerLot: buyCost,
            rightTailDelta: 1,
            targetCol: intrGrid.map((v) => lot * v - (req.mode === "net_pnl" ? buyCost : 0)),
            pnlVertexCol: intrVert.map((v) => lot * v - buyCost),
          });
        }
        if (canSell) {
          const sellCost = -lot * q.call_bid;
          cols.push({
            groupId: `call:${strike}`,
            instrument: "call",
            side: "SELL",
            strike,
            price: q.call_bid,
            quoteSide: "bid",
            costPerLot: sellCost,
            rightTailDelta: -1,
            targetCol: intrGrid.map((v) => -lot * v - (req.mode === "net_pnl" ? sellCost : 0)),
            pnlVertexCol: intrVert.map((v) => -lot * v - sellCost),
          });
        }
      }
    }

    if (putOk) {
      const canBuy = isValidBuyQuote(q.put_bid, q.put_ask);
      const canSell = req.allow_short_options && isValidSellQuote(q.put_bid, q.put_ask);
      if (canBuy || canSell) {
        const intrGrid = evalGrid.map((s) => Math.max(strike - s, 0));
        const intrVert = vertices.map((s) => Math.max(strike - s, 0));
        if (canBuy) {
          const buyCost = lot * q.put_ask;
          cols.push({
            groupId: `put:${strike}`,
            instrument: "put",
            side: "BUY",
            strike,
            price: q.put_ask,
            quoteSide: "ask",
            costPerLot: buyCost,
            rightTailDelta: 0,
            targetCol: intrGrid.map((v) => lot * v - (req.mode === "net_pnl" ? buyCost : 0)),
            pnlVertexCol: intrVert.map((v) => lot * v - buyCost),
          });
        }
        if (canSell) {
          const sellCost = -lot * q.put_bid;
          cols.push({
            groupId: `put:${strike}`,
            instrument: "put",
            side: "SELL",
            strike,
            price: q.put_bid,
            quoteSide: "bid",
            costPerLot: sellCost,
            rightTailDelta: 0,
            targetCol: intrGrid.map((v) => -lot * v - (req.mode === "net_pnl" ? sellCost : 0)),
            pnlVertexCol: intrVert.map((v) => -lot * v - sellCost),
          });
        }
      }
    }
  }

  if (req.allow_linear_leg && isValidBuyQuote(chain.futures_bid, chain.futures_ask)) {
    cols.push({
      groupId: "linear",
      instrument: "linear",
      side: "BUY",
      strike: chain.futures_ask,
      price: chain.futures_ask,
      quoteSide: "ask",
      costPerLot: 0,
      rightTailDelta: 1,
      targetCol: evalGrid.map((s) => lot * (s - chain.futures_ask)),
      pnlVertexCol: vertices.map((s) => lot * (s - chain.futures_ask)),
    });
    if (isValidSellQuote(chain.futures_bid, chain.futures_ask)) {
      cols.push({
        groupId: "linear",
        instrument: "linear",
        side: "SELL",
        strike: chain.futures_bid,
        price: chain.futures_bid,
        quoteSide: "bid",
        costPerLot: 0,
        rightTailDelta: -1,
        targetCol: evalGrid.map((s) => -lot * (s - chain.futures_bid)),
        pnlVertexCol: vertices.map((s) => -lot * (s - chain.futures_bid)),
      });
    }
  }

  return { cols, vertices };
}

function buildLegsFromCounts(
  chain: OptionChain,
  cols: Pick<ColumnSpec, "instrument" | "side" | "strike" | "price" | "quoteSide">[],
  counts: ArrayLike<number>
): FittedLeg[] {
  const lot = chain.contract.lot_size;
  const legs: FittedLeg[] = [];
  for (let k = 0; k < cols.length; k++) {
    const qty = Math.round(counts[k] ?? 0);
    if (qty <= 0) continue;
    const col = cols[k];
    const signed = col.side === "BUY" ? qty : -qty;
    const label =
      col.instrument === "linear"
        ? `${chain.contract.symbol} FUT`
        : `${chain.contract.symbol} ${Math.round(col.strike)} ${col.instrument === "call" ? "CE" : "PE"}`;
    legs.push({
      instrument: col.instrument,
      label,
      strike: col.strike,
      side: col.side,
      lots: qty,
      signed_lots: signed,
      units: signed * lot,
      entry_price: col.price,
      quote_side: col.quoteSide,
      cashflow: col.instrument === "linear" ? 0 : -lot * signed * col.price,
    });
  }
  legs.sort((a, b) => {
    const linDiff = Number(a.instrument === "linear") - Number(b.instrument === "linear");
    if (linDiff !== 0) return linDiff;
    if (a.strike !== b.strike) return a.strike - b.strike;
    return a.instrument.localeCompare(b.instrument);
  });
  return legs;
}

function finalizeResponse(
  chain: OptionChain,
  req: FitRequest,
  legs: FittedLeg[],
  cashOffset: number,
  isOptimal: boolean,
  statusMessage: string,
  solveTimeSeconds: number,
  candidateStrikeCount: number,
  solverBackend: "wasm-highs" | "fast-preview"
): FitResponse {
  const { analysis, grossCurve, netCurve } = analyzeLegs(
    legs,
    chain.contract,
    req.spot_grid,
    cashOffset
  );
  const fitted = req.mode === "net_pnl" ? netCurve : grossCurve;
  const weights = buildWeights(req.spot_grid, chain.spot);
  let maeSum = 0;
  let wMaeSum = 0;
  let maxErr = 0;
  for (let i = 0; i < fitted.length; i++) {
    const e = Math.abs(req.target_values[i] - fitted[i]);
    maeSum += e;
    wMaeSum += weights[i] * e;
    if (e > maxErr) maxErr = e;
  }

  const marginNote = analysis.requires_margin
    ? "Margin not computed: basket includes short option or futures legs that require exchange margin."
    : "Margin not computed (not modelled in MVP; long-only options require upfront premium).";

  return {
    success: true,
    feasible: true,
    is_optimal: isOptimal,
    status_message: statusMessage,
    infeasibility_reason: null,
    mode: req.mode,
    spot_grid: req.spot_grid,
    target_values: req.target_values,
    fitted_values: fitted,
    mae: maeSum / fitted.length,
    weighted_mae: wMaeSum / fitted.length,
    max_abs_error: maxErr,
    solve_time_seconds: solveTimeSeconds,
    candidate_strike_count: candidateStrikeCount,
    margin_computed: false,
    margin_note: marginNote,
    disclaimer: ANALYSIS_DISCLAIMER,
    legs,
    analysis,
    solver_backend: solverBackend,
  };
}

function infeasibleResponse(
  req: FitRequest,
  reason: string,
  solveTimeSeconds: number,
  candidateStrikeCount: number,
  solverBackend: "wasm-highs" | "fast-preview"
): FitResponse {
  return {
    success: false,
    feasible: false,
    is_optimal: false,
    status_message: reason,
    infeasibility_reason: reason,
    mode: req.mode,
    spot_grid: req.spot_grid,
    target_values: req.target_values,
    fitted_values: null,
    mae: null,
    weighted_mae: null,
    max_abs_error: null,
    solve_time_seconds: solveTimeSeconds,
    candidate_strike_count: candidateStrikeCount,
    margin_computed: false,
    margin_note: "Margin not computed (no feasible basket).",
    disclaimer: ANALYSIS_DISCLAIMER,
    legs: [],
    analysis: null,
    solver_backend: solverBackend,
  };
}

function preflightReason(req: FitRequest): string | null {
  if (req.max_legs < 0) return `max_legs must be >= 0 (got ${req.max_legs}).`;
  if (req.max_loss !== null && req.max_loss < 0) {
    return `max_loss (${req.max_loss}) must be >= 0.`;
  }
  if (
    req.max_net_debit !== null &&
    req.max_net_debit < 0 &&
    !req.allow_short_options &&
    req.mode === "net_pnl"
  ) {
    return `max_net_debit (${req.max_net_debit}) requires a net credit, which is impossible when selling options is disabled.`;
  }
  return null;
}

function checkConstraints(
  cols: ColumnSpec[],
  counts: number[],
  cashOffset: number,
  req: FitRequest
): boolean {
  let legCount = 0;
  let totalCost = cashOffset;
  let rightTail = 0;
  const activeGroups = new Set<string>();
  const vCount = cols.length > 0 ? cols[0].pnlVertexCol.length : 0;

  for (let k = 0; k < cols.length; k++) {
    const q = counts[k];
    if (q <= 0) continue;
    legCount++;
    if (activeGroups.has(cols[k].groupId)) return false;
    activeGroups.add(cols[k].groupId);
    totalCost += q * cols[k].costPerLot;
    rightTail += q * cols[k].rightTailDelta;
  }

  if (legCount > req.max_legs) return false;
  if (req.max_net_debit !== null && totalCost > req.max_net_debit + 1e-4) return false;
  if ((req.max_loss !== null || req.forbid_unlimited_loss) && rightTail < 0) return false;

  if (req.max_loss !== null) {
    for (let vi = 0; vi < vCount; vi++) {
      let pnl = 0;
      for (let k = 0; k < cols.length; k++) {
        if (counts[k] > 0) pnl += counts[k] * cols[k].pnlVertexCol[vi];
      }
      if (pnl < -req.max_loss - 1e-3) return false;
    }
  }
  return true;
}

function weightedMedian(values: number[], weights: number[]): number {
  const pairs = values.map((v, i) => ({ v, w: weights[i] })).sort((a, b) => a.v - b.v);
  const half = pairs.reduce((s, p) => s + p.w, 0) / 2;
  let acc = 0;
  for (const p of pairs) {
    acc += p.w;
    if (acc >= half) return p.v;
  }
  return pairs[pairs.length - 1]?.v ?? 0;
}

/**
 * Sub-10ms greedy + coordinate refinement integer solver for real-time drag preview
 * and fallback comparison. Strictly enforces every constraint.
 */
export function fitFastPreview(chain: OptionChain, req: FitRequest): FitResponse {
  const t0 = performance.now();
  const preErr = preflightReason(req);
  if (preErr) {
    return infeasibleResponse(req, preErr, (performance.now() - t0) / 1000, 0, "fast-preview");
  }

  const { grid: evalGrid, target: evalTarget } = buildAugmentedGrid(
    req.spot_grid,
    req.target_values,
    chain.contract.strike_step
  );
  const { cols, vertices } = buildColumns(chain, req, evalGrid);
  const weights = buildWeights(evalGrid, chain.spot);
  const m = evalGrid.length;
  const p = cols.length;
  const qMax = autoMaxLots(req.spot_grid, req.target_values, chain.contract.lot_size);
  const candidateStrikes = Math.max(0, vertices.length - 1);

  const cur = new Array<number>(p).fill(0);
  const curCurve = new Array<number>(m).fill(0);

  const evalCandidate = (counts: number[], curve: number[]): { err: number; cash: number } => {
    let cash = 0;
    if (req.mode === "gross_payoff") {
      const diffs = evalTarget.map((y, j) => y - curve[j]);
      cash = weightedMedian(diffs, weights);
    }
    let wErr = 0;
    for (let j = 0; j < m; j++) {
      wErr += weights[j] * Math.abs(evalTarget[j] - (curve[j] + cash));
    }
    return { err: wErr / m, cash };
  };

  let best = evalCandidate(cur, curCurve);
  if (!checkConstraints(cols, cur, best.cash, req)) {
    best = { err: Number.POSITIVE_INFINITY, cash: 0 };
  }

  for (let step = 0; step < Math.max(req.max_legs * 2, 1); step++) {
    let improved = false;
    let bestK = -1;
    let bestDelta = 0;
    let bestCand = best;

    for (let k = 0; k < p; k++) {
      if (cur[k] >= qMax) continue;
      for (const delta of [1, 2]) {
        if (cur[k] + delta > qMax) continue;
        cur[k] += delta;
        const nextCurve = curCurve.map((v, j) => v + delta * cols[k].targetCol[j]);
        const ev = evalCandidate(cur, nextCurve);
        if (ev.err < bestCand.err - 1e-4 && checkConstraints(cols, cur, ev.cash, req)) {
          bestCand = ev;
          bestK = k;
          bestDelta = delta;
          improved = true;
        }
        cur[k] -= delta;
      }
    }

    if (!improved || bestK < 0) break;
    cur[bestK] += bestDelta;
    for (let j = 0; j < m; j++) curCurve[j] += bestDelta * cols[bestK].targetCol[j];
    best = bestCand;
  }

  if (!Number.isFinite(best.err)) {
    return infeasibleResponse(
      req,
      "No feasible integer basket satisfied the configured constraints.",
      (performance.now() - t0) / 1000,
      candidateStrikes,
      "fast-preview"
    );
  }

  const legs = buildLegsFromCounts(chain, cols, cur);
  return finalizeResponse(
    chain,
    req,
    legs,
    best.cash,
    false,
    "Live drag preview (settling with HiGHS MILP on release).",
    (performance.now() - t0) / 1000,
    candidateStrikes,
    "fast-preview"
  );
}

function fmtNum(v: number): string {
  const clean = Math.abs(v) < 1e-10 ? 0 : v;
  return Number(clean.toFixed(7)).toString();
}

function formatLinearExpr(terms: Array<[string, number]>): string {
  const parts: string[] = [];
  for (const [name, coeff] of terms) {
    if (Math.abs(coeff) < 1e-10) continue;
    const sign = coeff >= 0 ? (parts.length === 0 ? "" : " + ") : parts.length === 0 ? "-" : " - ";
    const mag = Math.abs(coeff);
    const coeffStr = Math.abs(mag - 1) < 1e-9 ? "" : `${fmtNum(mag)} `;
    parts.push(`${sign}${coeffStr}${name}`);
  }
  if (parts.length === 0) return "0";
  let out = "";
  for (let i = 0; i < parts.length; i++) {
    out += parts[i];
    if ((i + 1) % 8 === 0 && i + 1 < parts.length) out += "\n  ";
  }
  return out;
}

export function fitWithHighsWasm(
  highs: LegacyHighs,
  chain: OptionChain,
  req: FitRequest
): FitResponse {
  const t0 = performance.now();
  const preErr = preflightReason(req);
  if (preErr) {
    return infeasibleResponse(req, preErr, (performance.now() - t0) / 1000, 0, "wasm-highs");
  }

  const { grid: evalGrid, target: evalTarget } = buildAugmentedGrid(
    req.spot_grid,
    req.target_values,
    chain.contract.strike_step
  );
  const { cols, vertices } = buildColumns(chain, req, evalGrid);
  const weights = buildWeights(evalGrid, chain.spot);
  const m = evalGrid.length;
  const p = cols.length;
  const hasCash = req.mode === "gross_payoff";
  const qMax = autoMaxLots(req.spot_grid, req.target_values, chain.contract.lot_size);
  const scale = Math.max(chain.contract.lot_size * chain.contract.strike_step, 1);
  const invScale = 1 / scale;
  const candidateStrikes = Math.max(0, vertices.length - 1);

  if (p === 0 && !hasCash) {
    return infeasibleResponse(
      req,
      "No eligible option strikes remained for this configuration.",
      (performance.now() - t0) / 1000,
      candidateStrikes,
      "wasm-highs"
    );
  }

  const lines: string[] = [];
  const objTerms: Array<[string, number]> = [];
  for (let k = 0; k < p; k++) {
    objTerms.push([`q${k}`, 0.015]);
    objTerms.push([`z${k}`, 0.025]);
  }
  for (let j = 0; j < m; j++) {
    objTerms.push([`e${j}`, weights[j] / m]);
  }
  lines.push("Minimize");
  lines.push(` obj: ${formatLinearExpr(objTerms)}`);
  lines.push("Subject To");

  for (let j = 0; j < m; j++) {
    const posTerms: Array<[string, number]> = [];
    const negTerms: Array<[string, number]> = [];
    for (let k = 0; k < p; k++) {
      const coeff = cols[k].targetCol[j] * invScale;
      if (Math.abs(coeff) > 1e-10) {
        posTerms.push([`q${k}`, coeff]);
        negTerms.push([`q${k}`, -coeff]);
      }
    }
    if (hasCash) {
      posTerms.push(["c0", 1]);
      negTerms.push(["c0", -1]);
    }
    posTerms.push([`e${j}`, -1]);
    negTerms.push([`e${j}`, -1]);
    const yScaled = evalTarget[j] * invScale;
    lines.push(` ep${j}: ${formatLinearExpr(posTerms)} <= ${fmtNum(yScaled)}`);
    lines.push(` en${j}: ${formatLinearExpr(negTerms)} <= ${fmtNum(-yScaled)}`);
  }

  for (let k = 0; k < p; k++) {
    lines.push(` lu${k}: q${k} - ${qMax} z${k} <= 0`);
    lines.push(` ll${k}: q${k} - z${k} >= 0`);
  }

  const groups = new Map<string, number[]>();
  for (let k = 0; k < p; k++) {
    const arr = groups.get(cols[k].groupId) ?? [];
    arr.push(k);
    groups.set(cols[k].groupId, arr);
  }
  let gIdx = 0;
  for (const members of groups.values()) {
    if (members.length > 1) {
      lines.push(
        ` mx${gIdx++}: ${formatLinearExpr(members.map((k) => [`z${k}`, 1]))} <= 1`
      );
    }
  }

  if (p > 0) {
    lines.push(
      ` card: ${formatLinearExpr(cols.map((_, k) => [`z${k}`, 1]))} <= ${req.max_legs}`
    );
  }

  if (req.max_net_debit !== null) {
    const terms: Array<[string, number]> = cols.map((col, k) => [
      `q${k}`,
      col.costPerLot * invScale,
    ]);
    if (hasCash) terms.push(["c0", 1]);
    lines.push(` deb: ${formatLinearExpr(terms)} <= ${fmtNum(req.max_net_debit * invScale)}`);
  }

  if (req.max_loss !== null || req.forbid_unlimited_loss) {
    const tailTerms: Array<[string, number]> = [];
    for (let k = 0; k < p; k++) {
      if (cols[k].rightTailDelta !== 0) tailTerms.push([`q${k}`, cols[k].rightTailDelta]);
    }
    if (tailTerms.length > 0) {
      lines.push(` rtail: ${formatLinearExpr(tailTerms)} >= 0`);
    }
  }
  if (req.max_loss !== null) {
    for (let vi = 0; vi < vertices.length; vi++) {
      const vTerms: Array<[string, number]> = [];
      for (let k = 0; k < p; k++) {
        const coeff = cols[k].pnlVertexCol[vi] * invScale;
        if (Math.abs(coeff) > 1e-10) vTerms.push([`q${k}`, coeff]);
      }
      if (vTerms.length > 0) {
        lines.push(` v${vi}: ${formatLinearExpr(vTerms)} >= ${fmtNum(-req.max_loss * invScale)}`);
      }
    }
  }

  lines.push("Bounds");
  for (let k = 0; k < p; k++) {
    lines.push(` 0 <= q${k} <= ${qMax}`);
  }
  if (hasCash) {
    lines.push(" -inf <= c0 <= +inf");
  }
  for (let j = 0; j < m; j++) {
    lines.push(` e${j} >= 0`);
  }

  if (p > 0) {
    lines.push("Binary");
    lines.push(" " + cols.map((_, k) => `z${k}`).join(" "));
    lines.push("General");
    lines.push(" " + cols.map((_, k) => `q${k}`).join(" "));
  }
  lines.push("End");

  const lpText = lines.join("\n");
  const sol = highs.solve(lpText, {
    time_limit: req.time_limit_seconds ?? 0.9,
    mip_rel_gap: 0.002,
    presolve: "on",
  });

  const status = sol.Status;
  let milpCounts: number[] | null = null;
  let milpCash = 0;
  let milpFeasible = false;

  if (status !== "Infeasible" && sol.Columns) {
    const parsed = new Array<number>(p).fill(0);
    let allFinite = true;
    for (let k = 0; k < p; k++) {
      const colData = (sol.Columns as Record<string, { Primal?: number }>)[`q${k}`];
      const val = colData?.Primal;
      if (typeof val !== "number" || !Number.isFinite(val)) {
        allFinite = false;
        break;
      }
      parsed[k] = Math.max(0, Math.round(val));
    }
    if (hasCash) {
      const cVal = (sol.Columns as Record<string, { Primal?: number }>)["c0"]?.Primal;
      if (typeof cVal === "number" && Number.isFinite(cVal)) {
        milpCash = cVal * scale;
      } else {
        allFinite = false;
      }
    }
    if (allFinite && checkConstraints(cols, parsed, milpCash, req)) {
      milpCounts = parsed;
      milpFeasible = true;
    }
  }

  const isOptimal = status === "Optimal" && milpFeasible;
  if (!isOptimal) {
    const preview = fitFastPreview(chain, req);
    if (preview.feasible && preview.weighted_mae !== null) {
      if (!milpFeasible || milpCounts === null) {
        return {
          ...preview,
          solve_time_seconds: (performance.now() - t0) / 1000,
          status_message: "Feasible integer basket found within time limit.",
          solver_backend: "wasm-highs",
        };
      }
      const milpLegs = buildLegsFromCounts(chain, cols, milpCounts);
      const milpResp = finalizeResponse(
        chain,
        req,
        milpLegs,
        milpCash,
        false,
        "Best feasible integer basket found within time limit.",
        (performance.now() - t0) / 1000,
        candidateStrikes,
        "wasm-highs"
      );
      if (
        milpResp.weighted_mae !== null &&
        preview.weighted_mae < milpResp.weighted_mae - 1e-4
      ) {
        return {
          ...preview,
          solve_time_seconds: (performance.now() - t0) / 1000,
          status_message: "Best feasible integer basket found within time limit.",
          solver_backend: "wasm-highs",
        };
      }
      return milpResp;
    }
  }

  if (!milpFeasible || milpCounts === null) {
    const reason =
      status === "Infeasible"
        ? "No feasible integer basket: constraints (max legs, debit cap, or analytical max loss) conflict on the listed strikes."
        : `Solver status '${status}': no feasible integer basket found within time limit.`;
    return infeasibleResponse(
      req,
      reason,
      (performance.now() - t0) / 1000,
      candidateStrikes,
      "wasm-highs"
    );
  }

  const legs = buildLegsFromCounts(chain, cols, milpCounts);
  return finalizeResponse(
    chain,
    req,
    legs,
    milpCash,
    isOptimal,
    isOptimal ? "Optimal integer basket found (HiGHS)." : "Feasible integer basket found (HiGHS).",
    (performance.now() - t0) / 1000,
    candidateStrikes,
    "wasm-highs"
  );
}

/* ============================================================================
 * Real-Time Achievable Option Solver & Projection Engine (< 20ms @ 60fps)
 * Calls & Puts only, real ask/bid, strictly integer lots, zero brokerage.
 * ========================================================================== */

const DEFAULT_MAX_LEGS = 6;

interface FastCol {
  idx: number;
  groupIdx: number;
  instrument: "call" | "put";
  side: "BUY" | "SELL";
  strike: number;
  price: number;
  quoteSide: QuoteSide;
  costPerLot: number;
  netPnl: Float64Array;
}

interface FlatCompoundMoves {
  // 2-leg moves: packed [k0, d0, k1, d1]
  two: Int32Array;
  // 3-leg moves: packed [k0, d0, k1, d1, k2, d2]
  three: Int32Array;
  // 4-leg moves: packed [k0, d0, k1, d1, k2, d2, k3, d3]
  four: Int32Array;
}

interface FastEvalProblem {
  strikeStep: number;
  legPenalty: number;
  lotPenalty: number;
  crowdStep1Penalty: number;
  crowdStep2Penalty: number;
  evalGrid: Float64Array;
  evalTarget: Float64Array;
  evalWeights: Float64Array;
  baseWeightPts: Float64Array;
  nodeGridIdx: Int32Array;
  outsideStartLeft: number;
  outsideStartRight: number;
  effLeftSlope: number;
  effRightSlope: number;
  cols: FastCol[];
  numGroups: number;
  candidateStrikeCount: number;
  callBuyByStrike: Map<number, number>;
  callSellByStrike: Map<number, number>;
  putBuyByStrike: Map<number, number>;
  putSellByStrike: Map<number, number>;
  callStrikes: number[];
  putStrikes: number[];
  sameInstSideCols: Map<string, number[]>;
  compound: FlatCompoundMoves;
}

interface FastSolveOutput {
  counts: Int32Array;
  legs: FittedLeg[];
  nodePnls: number[];
  outsideMaxErr: number;
  score: number;
  candidateStrikeCount: number;
}

function evaluateBasketNetPnlAtStrikes(
  legs: FittedLeg[],
  strikes: number[],
  lotSize: number
): number[] {
  let totalCost = 0;
  for (let i = 0; i < legs.length; i++) {
    const leg = legs[i];
    if (leg.instrument !== "linear") {
      totalCost += lotSize * leg.signed_lots * leg.entry_price;
    }
  }
  return strikes.map((s) => evaluateGrossAtSpot(legs, 0, s, lotSize) - totalCost);
}

function sortNodesByStrike(nodes: ControlNode[]): ControlNode[] {
  return [...nodes].sort((a, b) => a.strike - b.strike);
}

function nearestStrikeIn(sortedStrikes: number[], target: number): number | null {
  if (sortedStrikes.length === 0) return null;
  let best = sortedStrikes[0];
  let bestD = Math.abs(best - target);
  for (let i = 1; i < sortedStrikes.length; i++) {
    const d = Math.abs(sortedStrikes[i] - target);
    if (d < bestD) {
      bestD = d;
      best = sortedStrikes[i];
    }
  }
  return best;
}

function computeAdaptivePenalties(sortedNodes: ControlNode[]): {
  legPenalty: number;
  lotPenalty: number;
  crowdStep1Penalty: number;
  crowdStep2Penalty: number;
} {
  let minV = Number.POSITIVE_INFINITY;
  let maxV = Number.NEGATIVE_INFINITY;
  for (let i = 0; i < sortedNodes.length; i++) {
    const v = sortedNodes[i].value;
    if (v < minV) minV = v;
    if (v > maxV) maxV = v;
  }
  const range = Math.max(maxV - minV, 0);
  // Scale-aware parsimony + anti-staircase crowding regularization keeps strategies crisp & straight-lined
  return {
    legPenalty: Math.max(240, Math.min(680, 0.013 * range)),
    lotPenalty: Math.max(55, Math.min(140, 0.0028 * range)),
    crowdStep1Penalty: Math.max(450, Math.min(1200, 0.018 * range)),
    crowdStep2Penalty: Math.max(200, Math.min(520, 0.008 * range)),
  };
}

function fillTargetsForSortedNodes(
  sortedNodes: ControlNode[],
  evalGrid: Float64Array,
  evalTarget: Float64Array
): { effLeftSlope: number; effRightSlope: number } {
  const n = sortedNodes.length;
  const sMin = sortedNodes[0].strike;
  const sMax = sortedNodes[n - 1].strike;

  const rawLeftSlope =
    n >= 2
      ? (sortedNodes[1].value - sortedNodes[0].value) / Math.max(sortedNodes[1].strike - sMin, 1)
      : 0;
  const rawRightSlope =
    n >= 2
      ? (sortedNodes[n - 1].value - sortedNodes[n - 2].value) /
        Math.max(sMax - sortedNodes[n - 2].strike, 1)
      : 0;

  // Smart tail extrapolation: prevents off-screen short-strangle cheating while allowing intentional tails
  const effLeftSlope = rawLeftSlope > 0 && sortedNodes[0].value >= -500 ? 0 : rawLeftSlope;
  const effRightSlope = rawRightSlope < 0 && sortedNodes[n - 1].value >= -500 ? 0 : rawRightSlope;

  let seg = 0;
  for (let j = 0; j < evalGrid.length; j++) {
    const s = evalGrid[j];
    if (s <= sMin) {
      evalTarget[j] = sortedNodes[0].value + effLeftSlope * (s - sMin);
    } else if (s >= sMax) {
      evalTarget[j] = sortedNodes[n - 1].value + effRightSlope * (s - sMax);
    } else {
      while (seg < n - 2 && s > sortedNodes[seg + 1].strike) seg++;
      const a = sortedNodes[seg];
      const b = sortedNodes[seg + 1];
      const t = (s - a.strike) / Math.max(b.strike - a.strike, 1e-9);
      evalTarget[j] = a.value + t * (b.value - a.value);
    }
  }

  return { effLeftSlope, effRightSlope };
}

function buildCompoundMovesFlat(
  chain: OptionChain,
  sortedNodes: ControlNode[],
  callStrikes: number[],
  putStrikes: number[],
  callBuyByStrike: Map<number, number>,
  callSellByStrike: Map<number, number>,
  putBuyByStrike: Map<number, number>,
  putSellByStrike: Map<number, number>
): FlatCompoundMoves {
  const twoArr: number[] = [];
  const threeArr: number[] = [];
  const fourArr: number[] = [];

  const step = chain.contract.strike_step;
  const coarseStep = step * 3;
  const maxSpreadWidth = 22 * step;
  const nodeStrikeSet = new Set<number>(sortedNodes.map((n) => normalizeStrike(n.strike)));

  const coarseCalls = callStrikes.filter(
    (k, idx) =>
      idx <= 1 ||
      idx >= callStrikes.length - 2 ||
      nodeStrikeSet.has(k) ||
      Math.abs(Math.round(k / coarseStep) * coarseStep - k) < 1e-6
  );
  const coarsePuts = putStrikes.filter(
    (k, idx) =>
      idx <= 1 ||
      idx >= putStrikes.length - 2 ||
      nodeStrikeSet.has(k) ||
      Math.abs(Math.round(k / coarseStep) * coarseStep - k) < 1e-6
  );

  // 1) Vertical call spreads (bull & bear)
  for (let i = 0; i < coarseCalls.length; i++) {
    const k1 = coarseCalls[i];
    const b1 = callBuyByStrike.get(k1);
    const s1 = callSellByStrike.get(k1);
    for (let j = i + 1; j < coarseCalls.length; j++) {
      const k2 = coarseCalls[j];
      if (k2 - k1 > maxSpreadWidth + 1e-6) break;
      const b2 = callBuyByStrike.get(k2);
      const s2 = callSellByStrike.get(k2);
      if (b1 !== undefined && s2 !== undefined) twoArr.push(b1, 1, s2, 1);
      if (s1 !== undefined && b2 !== undefined) twoArr.push(s1, 1, b2, 1);
    }
  }

  // 2) Vertical put spreads (bear & bull)
  for (let i = 0; i < coarsePuts.length; i++) {
    const k1 = coarsePuts[i];
    const b1 = putBuyByStrike.get(k1);
    const s1 = putSellByStrike.get(k1);
    for (let j = i + 1; j < coarsePuts.length; j++) {
      const k2 = coarsePuts[j];
      if (k2 - k1 > maxSpreadWidth + 1e-6) break;
      const b2 = putBuyByStrike.get(k2);
      const s2 = putSellByStrike.get(k2);
      if (s1 !== undefined && b2 !== undefined) twoArr.push(s1, 1, b2, 1);
      if (b1 !== undefined && s2 !== undefined) twoArr.push(b1, 1, s2, 1);
    }
  }

  // 3) Straddles & Strangles around spot (expressed as multiples of strike_step)
  const spotStrike = snapToStrike(chain.spot, step);
  for (const mult of [0, 4, 8, 12, 16]) {
    const off = mult * step;
    const kp = nearestStrikeIn(putStrikes, spotStrike - off);
    const kc = nearestStrikeIn(callStrikes, spotStrike + off);
    if (kp !== null && kc !== null) {
      const bp = putBuyByStrike.get(kp);
      const sp = putSellByStrike.get(kp);
      const bc = callBuyByStrike.get(kc);
      const sc = callSellByStrike.get(kc);
      if (bp !== undefined && bc !== undefined) twoArr.push(bp, 1, bc, 1);
      if (sp !== undefined && sc !== undefined) twoArr.push(sp, 1, sc, 1);
    }
  }

  // 4) Local Butterflies (3-leg Call/Put + 4-leg Iron Butterfly at interior nodes & spot)
  const centers = new Set<number>([spotStrike]);
  for (let i = 1; i < sortedNodes.length - 1; i++) {
    centers.add(snapToStrike(sortedNodes[i].strike, step));
  }
  for (const center of centers) {
    for (const wMult of [3, 4, 6, 8]) {
      const w = wMult * step;
      const kL = normalizeStrike(center - w);
      const kR = normalizeStrike(center + w);

      const cBL = callBuyByStrike.get(kL);
      const cSL = callSellByStrike.get(kL);
      const cBM = callBuyByStrike.get(center);
      const cSM = callSellByStrike.get(center);
      const cBR = callBuyByStrike.get(kR);
      const cSR = callSellByStrike.get(kR);
      if (cBL !== undefined && cSM !== undefined && cBR !== undefined) {
        threeArr.push(cBL, 1, cSM, 2, cBR, 1);
      }
      if (cSL !== undefined && cBM !== undefined && cSR !== undefined) {
        threeArr.push(cSL, 1, cBM, 2, cSR, 1);
      }

      const pBL = putBuyByStrike.get(kL);
      const pSL = putSellByStrike.get(kL);
      const pBM = putBuyByStrike.get(center);
      const pSM = putSellByStrike.get(center);
      const pBR = putBuyByStrike.get(kR);
      const pSR = putSellByStrike.get(kR);
      if (pBL !== undefined && pSM !== undefined && pBR !== undefined) {
        threeArr.push(pBL, 1, pSM, 2, pBR, 1);
      }
      if (pSL !== undefined && pBM !== undefined && pSR !== undefined) {
        threeArr.push(pSL, 1, pBM, 2, pSR, 1);
      }

      if (pBL !== undefined && pSM !== undefined && cSM !== undefined && cBR !== undefined) {
        fourArr.push(pBL, 1, pSM, 1, cSM, 1, cBR, 1);
      }
      if (pSL !== undefined && pBM !== undefined && cBM !== undefined && cSR !== undefined) {
        fourArr.push(pSL, 1, pBM, 1, cBM, 1, cSR, 1);
      }
    }
  }

  return {
    two: Int32Array.from(twoArr),
    three: Int32Array.from(threeArr),
    four: Int32Array.from(fourArr),
  };
}

function normalizeEvalWeights(
  baseWeightPts: Float64Array,
  evalWeights: Float64Array,
  outsideStartLeft: number,
  outsideStartRight: number,
  effLeftSlope: number,
  effRightSlope: number
): void {
  const m = baseWeightPts.length;
  // Flat boundaries get strong 3-point guards (4/12/24*step) to block off-screen short/long cheating;
  // sloped boundaries get gentle near guards so integer-lot quantization isn't penalized 1,200 pts off-screen.
  const leftFlat = Math.abs(effLeftSlope) < 1e-3;
  const rightFlat = Math.abs(effRightSlope) < 1e-3;

  let wSum = 0;
  for (let j = 0; j < m; j++) {
    let w = baseWeightPts[j];
    if (j === outsideStartLeft) w = leftFlat ? 1.4 : 0.25;
    else if (j === outsideStartLeft + 1) w = leftFlat ? 1.0 : 0.5;
    else if (j === outsideStartLeft + 2) w = leftFlat ? 0.7 : 0.5;
    else if (j === outsideStartRight) w = rightFlat ? 0.7 : 0.5;
    else if (j === outsideStartRight + 1) w = rightFlat ? 1.0 : 0.5;
    else if (j === outsideStartRight + 2) w = rightFlat ? 1.4 : 0.25;
    evalWeights[j] = w;
    wSum += w;
  }
  const inv = wSum > 0 ? 1 / wSum : 1;
  for (let j = 0; j < m; j++) evalWeights[j] *= inv;
}

function buildFastProblem(
  chain: OptionChain,
  sortedNodes: ControlNode[],
  focusNodeIdx: number
): FastEvalProblem {
  const n = sortedNodes.length;
  const step = chain.contract.strike_step;
  const lot = chain.contract.lot_size;
  const sMin = sortedNodes[0].strike;
  const sMax = sortedNodes[n - 1].strike;
  const span = Math.max(sMax - sMin, step);

  const gridPts: number[] = [];
  const weightPts: number[] = [];

  // 3 left outside guard points (blocks off-screen short-put / long-put premium cheating on real DTE chains)
  const leftFar = Math.max(0, sMin - 24 * step);
  const leftMid = Math.max(0, sMin - 12 * step);
  const leftNear = Math.max(0, sMin - 4 * step);
  const outsideStartLeft = 0;
  gridPts.push(leftFar, leftMid, leftNear);
  weightPts.push(1.6, 1.2, 0.8);

  const nodeGridIdx = new Int32Array(n);
  const sigma = Math.max(0.32 * span, step);
  const spotWeight = (s: number) => 0.62 + 0.38 * Math.exp(-0.5 * ((s - chain.spot) / sigma) ** 2);

  for (let i = 0; i < n; i++) {
    const a = sortedNodes[i];
    nodeGridIdx[i] = gridPts.length;
    gridPts.push(a.strike);

    const sw = spotWeight(a.strike);
    let nw = 2.0 * sw;
    if (focusNodeIdx >= 0) {
      if (i === focusNodeIdx) {
        nw = 7.5 * sw;
      } else if (Math.abs(i - focusNodeIdx) === 1) {
        nw = 1.6 * sw;
      } else {
        nw = 1.35 * sw;
      }
    }
    weightPts.push(nw);

    if (i < n - 1) {
      const b = sortedNodes[i + 1];
      const dx = b.strike - a.strike;
      const subSteps = dx >= 4 * step ? 3 : dx >= 2 * step ? 2 : 1;
      for (let sub = 1; sub < subSteps; sub++) {
        const s = snapToStrike(a.strike + (dx * sub) / subSteps, step);
        if (s > a.strike + 1e-6 && s < b.strike - 1e-6) {
          gridPts.push(s);
          const focusBoost =
            focusNodeIdx >= 0 && (i === focusNodeIdx || i + 1 === focusNodeIdx) ? 0.6 : 0.38;
          weightPts.push(focusBoost * spotWeight(s));
        }
      }
    }
  }

  // 3 right outside guard points
  const outsideStartRight = gridPts.length;
  gridPts.push(sMax + 4 * step, sMax + 12 * step, sMax + 24 * step);
  weightPts.push(0.8, 1.2, 1.6);

  const m = gridPts.length;
  const evalGrid = Float64Array.from(gridPts);
  const evalTarget = new Float64Array(m);
  const { effLeftSlope, effRightSlope } = fillTargetsForSortedNodes(
    sortedNodes,
    evalGrid,
    evalTarget
  );
  const penalties = computeAdaptivePenalties(sortedNodes);

  const baseWeightPts = Float64Array.from(weightPts);
  const evalWeights = new Float64Array(m);
  normalizeEvalWeights(
    baseWeightPts,
    evalWeights,
    outsideStartLeft,
    outsideStartRight,
    effLeftSlope,
    effRightSlope
  );

  const bandHalf = 5 * step;
  // Keep candidate strikes cleanly inside the chart window (avoiding last-sliver edge hooks that dump risk off-screen)
  const edgeMargin = Math.max(step, Math.min(4 * step, Math.floor((sMax - sMin) / (8 * step)) * step));
  const candidates = chain.quotes.filter(
    (q) => q.strike >= sMin + edgeMargin - 1e-6 && q.strike <= sMax - edgeMargin + 1e-6
  );
  const quotes = candidates.length > 0 ? candidates : chain.quotes;

  const cols: FastCol[] = [];
  const callBuyByStrike = new Map<number, number>();
  const callSellByStrike = new Map<number, number>();
  const putBuyByStrike = new Map<number, number>();
  const putSellByStrike = new Map<number, number>();
  const callStrikes: number[] = [];
  const putStrikes: number[] = [];
  const sameInstSideCols = new Map<string, number[]>([
    ["call:BUY", []],
    ["call:SELL", []],
    ["put:BUY", []],
    ["put:SELL", []],
  ]);

  let groupIdx = 0;
  for (const q of quotes) {
    const strike = normalizeStrike(q.strike);
    const callOk = strike >= chain.forward - bandHalf - 1e-6;
    const putOk = strike <= chain.forward + bandHalf + 1e-6;

    if (callOk) {
      const canBuy = isValidBuyQuote(q.call_bid, q.call_ask);
      const canSell = isValidSellQuote(q.call_bid, q.call_ask);
      if (canBuy || canSell) {
        const g = groupIdx++;
        callStrikes.push(strike);

        if (canBuy) {
          const buyCost = lot * q.call_ask;
          const buyPnl = new Float64Array(m);
          for (let j = 0; j < m; j++) {
            buyPnl[j] = lot * Math.max(evalGrid[j] - strike, 0) - buyCost;
          }
          const buyIdx = cols.length;
          cols.push({
            idx: buyIdx,
            groupIdx: g,
            instrument: "call",
            side: "BUY",
            strike,
            price: q.call_ask,
            quoteSide: "ask",
            costPerLot: buyCost,
            netPnl: buyPnl,
          });
          callBuyByStrike.set(strike, buyIdx);
          sameInstSideCols.get("call:BUY")!.push(buyIdx);
        }

        if (canSell) {
          const sellCost = -lot * q.call_bid;
          const sellPnl = new Float64Array(m);
          for (let j = 0; j < m; j++) {
            sellPnl[j] = -lot * Math.max(evalGrid[j] - strike, 0) - sellCost;
          }
          const sellIdx = cols.length;
          cols.push({
            idx: sellIdx,
            groupIdx: g,
            instrument: "call",
            side: "SELL",
            strike,
            price: q.call_bid,
            quoteSide: "bid",
            costPerLot: sellCost,
            netPnl: sellPnl,
          });
          callSellByStrike.set(strike, sellIdx);
          sameInstSideCols.get("call:SELL")!.push(sellIdx);
        }
      }
    }

    if (putOk) {
      const canBuy = isValidBuyQuote(q.put_bid, q.put_ask);
      const canSell = isValidSellQuote(q.put_bid, q.put_ask);
      if (canBuy || canSell) {
        const g = groupIdx++;
        putStrikes.push(strike);

        if (canBuy) {
          const buyCost = lot * q.put_ask;
          const buyPnl = new Float64Array(m);
          for (let j = 0; j < m; j++) {
            buyPnl[j] = lot * Math.max(strike - evalGrid[j], 0) - buyCost;
          }
          const buyIdx = cols.length;
          cols.push({
            idx: buyIdx,
            groupIdx: g,
            instrument: "put",
            side: "BUY",
            strike,
            price: q.put_ask,
            quoteSide: "ask",
            costPerLot: buyCost,
            netPnl: buyPnl,
          });
          putBuyByStrike.set(strike, buyIdx);
          sameInstSideCols.get("put:BUY")!.push(buyIdx);
        }

        if (canSell) {
          const sellCost = -lot * q.put_bid;
          const sellPnl = new Float64Array(m);
          for (let j = 0; j < m; j++) {
            sellPnl[j] = -lot * Math.max(strike - evalGrid[j], 0) - sellCost;
          }
          const sellIdx = cols.length;
          cols.push({
            idx: sellIdx,
            groupIdx: g,
            instrument: "put",
            side: "SELL",
            strike,
            price: q.put_bid,
            quoteSide: "bid",
            costPerLot: sellCost,
            netPnl: sellPnl,
          });
          putSellByStrike.set(strike, sellIdx);
          sameInstSideCols.get("put:SELL")!.push(sellIdx);
        }
      }
    }
  }

  const compound = buildCompoundMovesFlat(
    chain,
    sortedNodes,
    callStrikes,
    putStrikes,
    callBuyByStrike,
    callSellByStrike,
    putBuyByStrike,
    putSellByStrike
  );

  return {
    strikeStep: step,
    legPenalty: penalties.legPenalty,
    lotPenalty: penalties.lotPenalty,
    crowdStep1Penalty: penalties.crowdStep1Penalty,
    crowdStep2Penalty: penalties.crowdStep2Penalty,
    evalGrid,
    evalTarget,
    evalWeights,
    baseWeightPts,
    nodeGridIdx,
    outsideStartLeft,
    outsideStartRight,
    effLeftSlope,
    effRightSlope,
    cols,
    numGroups: groupIdx,
    candidateStrikeCount: quotes.length,
    callBuyByStrike,
    callSellByStrike,
    putBuyByStrike,
    putSellByStrike,
    callStrikes,
    putStrikes,
    sameInstSideCols,
    compound,
  };
}

function updateFastProblemTargets(prob: FastEvalProblem, sortedNodes: ControlNode[]): void {
  const { effLeftSlope, effRightSlope } = fillTargetsForSortedNodes(
    sortedNodes,
    prob.evalGrid,
    prob.evalTarget
  );
  prob.effLeftSlope = effLeftSlope;
  prob.effRightSlope = effRightSlope;
  normalizeEvalWeights(
    prob.baseWeightPts,
    prob.evalWeights,
    prob.outsideStartLeft,
    prob.outsideStartRight,
    effLeftSlope,
    effRightSlope
  );
  const penalties = computeAdaptivePenalties(sortedNodes);
  prob.legPenalty = penalties.legPenalty;
  prob.lotPenalty = penalties.lotPenalty;
  prob.crowdStep1Penalty = penalties.crowdStep1Penalty;
  prob.crowdStep2Penalty = penalties.crowdStep2Penalty;
}

function buildSlopeDecompositionSeed(
  chain: OptionChain,
  sortedNodes: ControlNode[],
  prob: FastEvalProblem,
  maxLegs: number,
  qMax: number
): Int32Array {
  const counts = new Int32Array(prob.cols.length);
  const n = sortedNodes.length;
  if (n < 2) return counts;

  const lot = chain.contract.lot_size;
  const spotStrike = snapToStrike(chain.spot, chain.contract.strike_step);
  const clampLots = (v: number) => Math.max(-qMax, Math.min(qMax, Math.round(v)));

  const segSlopes = new Array<number>(n - 1);
  for (let i = 0; i < n - 1; i++) {
    const dx = Math.max(sortedNodes[i + 1].strike - sortedNodes[i].strike, 1);
    segSlopes[i] = clampLots((sortedNodes[i + 1].value - sortedNodes[i].value) / (lot * dx));
  }
  const sLeft = clampLots(prob.effLeftSlope / lot);
  const sRight = clampLots(prob.effRightSlope / lot);

  const callLots = new Map<number, number>();
  const putLots = new Map<number, number>();

  const addKink = (rawStrike: number, delta: number) => {
    if (delta === 0) return;
    if (rawStrike < spotStrike) {
      const k = nearestStrikeIn(prob.putStrikes, rawStrike);
      if (k !== null) putLots.set(k, (putLots.get(k) ?? 0) + delta);
    } else {
      const k = nearestStrikeIn(prob.callStrikes, rawStrike);
      if (k !== null) callLots.set(k, (callLots.get(k) ?? 0) + delta);
    }
  };

  addKink(sortedNodes[0].strike, segSlopes[0] - sLeft);
  for (let i = 1; i < n - 1; i++) {
    addKink(sortedNodes[i].strike, segSlopes[i] - segSlopes[i - 1]);
  }
  addKink(sortedNodes[n - 1].strike, sRight - segSlopes[n - 2]);

  // Balance left & right tails simultaneously via put-call parity at ATM
  let sumPut = 0;
  for (const v of putLots.values()) sumPut += v;
  const needPutShift = -sLeft - sumPut;
  if (needPutShift !== 0) {
    const atmPutK = nearestStrikeIn(prob.putStrikes, spotStrike);
    const atmCallK = nearestStrikeIn(prob.callStrikes, spotStrike);
    if (atmPutK !== null && atmCallK !== null) {
      putLots.set(atmPutK, (putLots.get(atmPutK) ?? 0) + needPutShift);
      callLots.set(atmCallK, (callLots.get(atmCallK) ?? 0) - needPutShift);
    }
  }

  const entries: Array<{ colIdx: number; qty: number }> = [];
  for (const [strike, signed] of putLots.entries()) {
    const qty = Math.min(qMax, Math.abs(signed));
    if (qty <= 0) continue;
    const colIdx = signed > 0 ? prob.putBuyByStrike.get(strike) : prob.putSellByStrike.get(strike);
    if (colIdx !== undefined) entries.push({ colIdx, qty });
  }
  for (const [strike, signed] of callLots.entries()) {
    const qty = Math.min(qMax, Math.abs(signed));
    if (qty <= 0) continue;
    const colIdx =
      signed > 0 ? prob.callBuyByStrike.get(strike) : prob.callSellByStrike.get(strike);
    if (colIdx !== undefined) entries.push({ colIdx, qty });
  }

  entries.sort((a, b) => b.qty - a.qty);
  const usedGroups = new Set<number>();
  let usedLegs = 0;
  for (const e of entries) {
    if (usedLegs >= maxLegs) break;
    const g = prob.cols[e.colIdx].groupIdx;
    if (usedGroups.has(g)) continue;
    usedGroups.add(g);
    counts[e.colIdx] = e.qty;
    usedLegs++;
  }
  return counts;
}

interface MutableBasket {
  counts: Int32Array;
  groupOwner: Int32Array;
  activeList: Int32Array;
  curve: Float64Array;
  activeLegs: number;
  totalLots: number;
  score: number;
}

// Scratch buffer for zero-allocation crowding evaluation (at most 10 active legs)
const CROWD_BUF = new Int32Array(12);

function crowdPenaltyFromBuffer(len: number, prob: FastEvalProblem): number {
  if (len <= 1) return 0;
  const cols = prob.cols;
  const step1 = prob.strikeStep * 1.01;
  const step2 = prob.strikeStep * 2.01;
  const checkStep2 = len >= 4;
  let pen = 0;
  for (let i = 0; i < len; i++) {
    const ci = cols[CROWD_BUF[i]];
    for (let j = i + 1; j < len; j++) {
      const cj = cols[CROWD_BUF[j]];
      if (ci.instrument !== cj.instrument) continue;
      const dist = Math.abs(ci.strike - cj.strike);
      if (dist <= step1) {
        pen += prob.crowdStep1Penalty;
      } else if (checkStep2 && dist <= step2) {
        pen += prob.crowdStep2Penalty;
      }
    }
  }
  return pen;
}

function basketCrowdPenalty(
  b: MutableBasket,
  prob: FastEvalProblem,
  k0 = -1,
  next0 = 0,
  k1 = -1,
  next1 = 0,
  k2 = -1,
  next2 = 0,
  k3 = -1,
  next3 = 0
): number {
  let len = 0;
  const al = b.activeList;
  for (let i = 0; i < b.activeLegs; i++) {
    const k = al[i];
    if (k === k0) {
      if (next0 > 0) CROWD_BUF[len++] = k;
    } else if (k === k1) {
      if (next1 > 0) CROWD_BUF[len++] = k;
    } else if (k === k2) {
      if (next2 > 0) CROWD_BUF[len++] = k;
    } else if (k === k3) {
      if (next3 > 0) CROWD_BUF[len++] = k;
    } else {
      CROWD_BUF[len++] = k;
    }
  }
  if (k0 >= 0 && next0 > 0 && b.counts[k0] === 0) CROWD_BUF[len++] = k0;
  if (k1 >= 0 && next1 > 0 && b.counts[k1] === 0) CROWD_BUF[len++] = k1;
  if (k2 >= 0 && next2 > 0 && b.counts[k2] === 0) CROWD_BUF[len++] = k2;
  if (k3 >= 0 && next3 > 0 && b.counts[k3] === 0) CROWD_BUF[len++] = k3;
  return crowdPenaltyFromBuffer(len, prob);
}

function scoreBasket(b: MutableBasket, prob: FastEvalProblem): number {
  let err = 0;
  const curve = b.curve;
  const target = prob.evalTarget;
  const weights = prob.evalWeights;
  for (let j = 0; j < curve.length; j++) {
    err += weights[j] * Math.abs(target[j] - curve[j]);
  }
  return (
    err +
    prob.legPenalty * b.activeLegs +
    prob.lotPenalty * b.totalLots +
    basketCrowdPenalty(b, prob)
  );
}

function initBasketFromCounts(
  prob: FastEvalProblem,
  seedCounts: Int32Array | null,
  maxLegs: number
): MutableBasket {
  const p = prob.cols.length;
  const m = prob.evalGrid.length;
  const counts = new Int32Array(p);
  const groupOwner = new Int32Array(prob.numGroups).fill(-1);
  const activeList = new Int32Array(Math.max(maxLegs + 4, 10));
  const curve = new Float64Array(m);
  let activeLegs = 0;
  let totalLots = 0;

  if (seedCounts) {
    for (let k = 0; k < p; k++) {
      const q = seedCounts[k];
      if (q <= 0 || activeLegs >= maxLegs) continue;
      const col = prob.cols[k];
      if (groupOwner[col.groupIdx] !== -1) continue;
      counts[k] = q;
      groupOwner[col.groupIdx] = k;
      activeList[activeLegs++] = k;
      totalLots += q;
      const pnl = col.netPnl;
      for (let j = 0; j < m; j++) curve[j] += q * pnl[j];
    }
  }

  const b: MutableBasket = { counts, groupOwner, activeList, curve, activeLegs, totalLots, score: 0 };
  b.score = scoreBasket(b, prob);
  return b;
}

function applyDelta(
  b: MutableBasket,
  prob: FastEvalProblem,
  colIdx: number,
  delta: number
): void {
  if (delta === 0) return;
  const col = prob.cols[colIdx];
  const prev = b.counts[colIdx];
  const next = prev + delta;
  b.counts[colIdx] = next;
  b.totalLots += delta;
  if (prev === 0 && next > 0) {
    b.activeList[b.activeLegs++] = colIdx;
    b.groupOwner[col.groupIdx] = colIdx;
  } else if (prev > 0 && next === 0) {
    for (let i = 0; i < b.activeLegs; i++) {
      if (b.activeList[i] === colIdx) {
        b.activeList[i] = b.activeList[b.activeLegs - 1];
        break;
      }
    }
    b.activeLegs--;
    b.groupOwner[col.groupIdx] = -1;
  }
  const pnl = col.netPnl;
  for (let j = 0; j < b.curve.length; j++) {
    b.curve[j] += delta * pnl[j];
  }
}

// Zero-allocation 1-leg move evaluator
function evalMove1(
  b: MutableBasket,
  prob: FastEvalProblem,
  k0: number,
  d0: number,
  maxLegs: number,
  qMax: number
): number {
  const prev0 = b.counts[k0];
  const next0 = prev0 + d0;
  if (next0 < 0 || next0 > qMax) return Number.POSITIVE_INFINITY;
  const cols = prob.cols;
  if (next0 > 0) {
    const owner = b.groupOwner[cols[k0].groupIdx];
    if (owner !== -1 && owner !== k0) return Number.POSITIVE_INFINITY;
  }
  const legDelta = (prev0 === 0 && next0 > 0 ? 1 : 0) - (prev0 > 0 && next0 === 0 ? 1 : 0);
  if (b.activeLegs + legDelta > maxLegs) return Number.POSITIVE_INFINITY;

  const curve = b.curve;
  const target = prob.evalTarget;
  const weights = prob.evalWeights;
  const p0 = cols[k0].netPnl;
  const m = curve.length;
  let err = 0;
  for (let j = 0; j < m; j++) {
    err += weights[j] * Math.abs(target[j] - (curve[j] + d0 * p0[j]));
  }
  return (
    err +
    prob.legPenalty * (b.activeLegs + legDelta) +
    prob.lotPenalty * (b.totalLots + d0) +
    basketCrowdPenalty(b, prob, k0, next0)
  );
}

// Zero-allocation 2-leg atomic move evaluator (k0 != k1)
function evalMove2(
  b: MutableBasket,
  prob: FastEvalProblem,
  k0: number,
  d0: number,
  k1: number,
  d1: number,
  maxLegs: number,
  qMax: number
): number {
  const prev0 = b.counts[k0];
  const next0 = prev0 + d0;
  const prev1 = b.counts[k1];
  const next1 = prev1 + d1;
  if (next0 < 0 || next0 > qMax || next1 < 0 || next1 > qMax) return Number.POSITIVE_INFINITY;

  const cols = prob.cols;
  const g0 = cols[k0].groupIdx;
  const g1 = cols[k1].groupIdx;
  if (next0 > 0 && next1 > 0 && g0 === g1) return Number.POSITIVE_INFINITY;

  if (next0 > 0) {
    const ow0 = b.groupOwner[g0];
    if (ow0 !== -1 && ow0 !== k0 && !(ow0 === k1 && next1 === 0)) {
      return Number.POSITIVE_INFINITY;
    }
  }
  if (next1 > 0) {
    const ow1 = b.groupOwner[g1];
    if (ow1 !== -1 && ow1 !== k1 && !(ow1 === k0 && next0 === 0)) {
      return Number.POSITIVE_INFINITY;
    }
  }

  let legDelta = 0;
  if (prev0 === 0 && next0 > 0) legDelta++;
  else if (prev0 > 0 && next0 === 0) legDelta--;
  if (prev1 === 0 && next1 > 0) legDelta++;
  else if (prev1 > 0 && next1 === 0) legDelta--;
  if (b.activeLegs + legDelta > maxLegs) return Number.POSITIVE_INFINITY;

  const curve = b.curve;
  const target = prob.evalTarget;
  const weights = prob.evalWeights;
  const p0 = cols[k0].netPnl;
  const p1 = cols[k1].netPnl;
  const m = curve.length;
  let err = 0;
  for (let j = 0; j < m; j++) {
    err += weights[j] * Math.abs(target[j] - (curve[j] + d0 * p0[j] + d1 * p1[j]));
  }
  return (
    err +
    prob.legPenalty * (b.activeLegs + legDelta) +
    prob.lotPenalty * (b.totalLots + d0 + d1) +
    basketCrowdPenalty(b, prob, k0, next0, k1, next1)
  );
}

// Zero-allocation 3-leg atomic move evaluator (distinct columns)
function evalMove3(
  b: MutableBasket,
  prob: FastEvalProblem,
  k0: number,
  d0: number,
  k1: number,
  d1: number,
  k2: number,
  d2: number,
  maxLegs: number,
  qMax: number
): number {
  const prev0 = b.counts[k0];
  const next0 = prev0 + d0;
  const prev1 = b.counts[k1];
  const next1 = prev1 + d1;
  const prev2 = b.counts[k2];
  const next2 = prev2 + d2;
  if (
    next0 < 0 ||
    next0 > qMax ||
    next1 < 0 ||
    next1 > qMax ||
    next2 < 0 ||
    next2 > qMax
  ) {
    return Number.POSITIVE_INFINITY;
  }

  const cols = prob.cols;
  const g0 = cols[k0].groupIdx;
  const g1 = cols[k1].groupIdx;
  const g2 = cols[k2].groupIdx;
  if (
    (next0 > 0 && next1 > 0 && g0 === g1) ||
    (next0 > 0 && next2 > 0 && g0 === g2) ||
    (next1 > 0 && next2 > 0 && g1 === g2)
  ) {
    return Number.POSITIVE_INFINITY;
  }

  if (next0 > 0) {
    const ow = b.groupOwner[g0];
    if (ow !== -1 && ow !== k0 && !(ow === k1 && next1 === 0) && !(ow === k2 && next2 === 0)) {
      return Number.POSITIVE_INFINITY;
    }
  }
  if (next1 > 0) {
    const ow = b.groupOwner[g1];
    if (ow !== -1 && ow !== k1 && !(ow === k0 && next0 === 0) && !(ow === k2 && next2 === 0)) {
      return Number.POSITIVE_INFINITY;
    }
  }
  if (next2 > 0) {
    const ow = b.groupOwner[g2];
    if (ow !== -1 && ow !== k2 && !(ow === k0 && next0 === 0) && !(ow === k1 && next1 === 0)) {
      return Number.POSITIVE_INFINITY;
    }
  }

  let legDelta = 0;
  if (prev0 === 0 && next0 > 0) legDelta++;
  else if (prev0 > 0 && next0 === 0) legDelta--;
  if (prev1 === 0 && next1 > 0) legDelta++;
  else if (prev1 > 0 && next1 === 0) legDelta--;
  if (prev2 === 0 && next2 > 0) legDelta++;
  else if (prev2 > 0 && next2 === 0) legDelta--;
  if (b.activeLegs + legDelta > maxLegs) return Number.POSITIVE_INFINITY;

  const curve = b.curve;
  const target = prob.evalTarget;
  const weights = prob.evalWeights;
  const p0 = cols[k0].netPnl;
  const p1 = cols[k1].netPnl;
  const p2 = cols[k2].netPnl;
  const m = curve.length;
  let err = 0;
  for (let j = 0; j < m; j++) {
    err += weights[j] * Math.abs(target[j] - (curve[j] + d0 * p0[j] + d1 * p1[j] + d2 * p2[j]));
  }
  return (
    err +
    prob.legPenalty * (b.activeLegs + legDelta) +
    prob.lotPenalty * (b.totalLots + d0 + d1 + d2) +
    basketCrowdPenalty(b, prob, k0, next0, k1, next1, k2, next2)
  );
}

// Zero-allocation 4-leg atomic move evaluator (distinct columns)
function evalMove4(
  b: MutableBasket,
  prob: FastEvalProblem,
  k0: number,
  d0: number,
  k1: number,
  d1: number,
  k2: number,
  d2: number,
  k3: number,
  d3: number,
  maxLegs: number,
  qMax: number
): number {
  const prev0 = b.counts[k0];
  const next0 = prev0 + d0;
  const prev1 = b.counts[k1];
  const next1 = prev1 + d1;
  const prev2 = b.counts[k2];
  const next2 = prev2 + d2;
  const prev3 = b.counts[k3];
  const next3 = prev3 + d3;
  if (
    next0 < 0 ||
    next0 > qMax ||
    next1 < 0 ||
    next1 > qMax ||
    next2 < 0 ||
    next2 > qMax ||
    next3 < 0 ||
    next3 > qMax
  ) {
    return Number.POSITIVE_INFINITY;
  }

  const cols = prob.cols;
  const ks = [k0, k1, k2, k3];
  const ns = [next0, next1, next2, next3];
  const gs = [cols[k0].groupIdx, cols[k1].groupIdx, cols[k2].groupIdx, cols[k3].groupIdx];

  for (let i = 0; i < 4; i++) {
    if (ns[i] <= 0) continue;
    for (let j = i + 1; j < 4; j++) {
      if (ns[j] > 0 && gs[i] === gs[j]) return Number.POSITIVE_INFINITY;
    }
    const ow = b.groupOwner[gs[i]];
    if (ow !== -1 && ow !== ks[i]) {
      let cleared = false;
      for (let j = 0; j < 4; j++) {
        if (ks[j] === ow && ns[j] === 0) {
          cleared = true;
          break;
        }
      }
      if (!cleared) return Number.POSITIVE_INFINITY;
    }
  }

  let legDelta = 0;
  if (prev0 === 0 && next0 > 0) legDelta++;
  else if (prev0 > 0 && next0 === 0) legDelta--;
  if (prev1 === 0 && next1 > 0) legDelta++;
  else if (prev1 > 0 && next1 === 0) legDelta--;
  if (prev2 === 0 && next2 > 0) legDelta++;
  else if (prev2 > 0 && next2 === 0) legDelta--;
  if (prev3 === 0 && next3 > 0) legDelta++;
  else if (prev3 > 0 && next3 === 0) legDelta--;
  if (b.activeLegs + legDelta > maxLegs) return Number.POSITIVE_INFINITY;

  const curve = b.curve;
  const target = prob.evalTarget;
  const weights = prob.evalWeights;
  const p0 = cols[k0].netPnl;
  const p1 = cols[k1].netPnl;
  const p2 = cols[k2].netPnl;
  const p3 = cols[k3].netPnl;
  const m = curve.length;
  let err = 0;
  for (let j = 0; j < m; j++) {
    err +=
      weights[j] *
      Math.abs(target[j] - (curve[j] + d0 * p0[j] + d1 * p1[j] + d2 * p2[j] + d3 * p3[j]));
  }
  return (
    err +
    prob.legPenalty * (b.activeLegs + legDelta) +
    prob.lotPenalty * (b.totalLots + d0 + d1 + d2 + d3) +
    basketCrowdPenalty(b, prob, k0, next0, k1, next1, k2, next2, k3, next3)
  );
}

function greedyExpand(
  b: MutableBasket,
  prob: FastEvalProblem,
  maxLegs: number,
  qMax: number
): void {
  const p = prob.cols.length;
  const two = prob.compound.two;
  const three = prob.compound.three;
  const four = prob.compound.four;

  for (let round = 0; round < maxLegs + 2; round++) {
    let bestScore = b.score - 1e-4;
    let bestKind = 0;
    let bk0 = -1,
      bd0 = 0,
      bk1 = -1,
      bd1 = 0,
      bk2 = -1,
      bd2 = 0,
      bk3 = -1,
      bd3 = 0;

    // 1) Single-leg additions / adjustments
    for (let k = 0; k < p; k++) {
      const ck = b.counts[k];
      if (ck < qMax) {
        const s1 = evalMove1(b, prob, k, 1, maxLegs, qMax);
        if (s1 < bestScore) {
          bestScore = s1;
          bestKind = 1;
          bk0 = k;
          bd0 = 1;
        }
        if (ck + 2 <= qMax) {
          const s2 = evalMove1(b, prob, k, 2, maxLegs, qMax);
          if (s2 < bestScore) {
            bestScore = s2;
            bestKind = 1;
            bk0 = k;
            bd0 = 2;
          }
        }
      }
      if (ck > 0) {
        const sm1 = evalMove1(b, prob, k, -1, maxLegs, qMax);
        if (sm1 < bestScore) {
          bestScore = sm1;
          bestKind = 1;
          bk0 = k;
          bd0 = -1;
        }
      }
    }

    // 2) 2-leg spreads & strangles
    for (let i = 0; i < two.length; i += 4) {
      const k0 = two[i],
        d0 = two[i + 1],
        k1 = two[i + 2],
        d1 = two[i + 3];
      const sc = evalMove2(b, prob, k0, d0, k1, d1, maxLegs, qMax);
      if (sc < bestScore) {
        bestScore = sc;
        bestKind = 2;
        bk0 = k0;
        bd0 = d0;
        bk1 = k1;
        bd1 = d1;
      }
    }

    // 3) 3-leg call/put butterflies
    for (let i = 0; i < three.length; i += 6) {
      const k0 = three[i],
        d0 = three[i + 1],
        k1 = three[i + 2],
        d1 = three[i + 3],
        k2 = three[i + 4],
        d2 = three[i + 5];
      const sc = evalMove3(b, prob, k0, d0, k1, d1, k2, d2, maxLegs, qMax);
      if (sc < bestScore) {
        bestScore = sc;
        bestKind = 3;
        bk0 = k0;
        bd0 = d0;
        bk1 = k1;
        bd1 = d1;
        bk2 = k2;
        bd2 = d2;
      }
    }

    // 4) 4-leg iron butterflies
    for (let i = 0; i < four.length; i += 8) {
      const k0 = four[i],
        d0 = four[i + 1],
        k1 = four[i + 2],
        d1 = four[i + 3],
        k2 = four[i + 4],
        d2 = four[i + 5],
        k3 = four[i + 6],
        d3 = four[i + 7];
      const sc = evalMove4(b, prob, k0, d0, k1, d1, k2, d2, k3, d3, maxLegs, qMax);
      if (sc < bestScore) {
        bestScore = sc;
        bestKind = 4;
        bk0 = k0;
        bd0 = d0;
        bk1 = k1;
        bd1 = d1;
        bk2 = k2;
        bd2 = d2;
        bk3 = k3;
        bd3 = d3;
      }
    }

    if (bestKind === 0) break;
    applyDelta(b, prob, bk0, bd0);
    if (bestKind >= 2) applyDelta(b, prob, bk1, bd1);
    if (bestKind >= 3) applyDelta(b, prob, bk2, bd2);
    if (bestKind >= 4) applyDelta(b, prob, bk3, bd3);
    b.score = bestScore;
  }
}

function coordinatePolish(
  b: MutableBasket,
  prob: FastEvalProblem,
  step: number,
  maxLegs: number,
  qMax: number
): void {
  const p = prob.cols.length;
  const activeBuf = new Int32Array(Math.max(maxLegs + 2, 8));

  for (let pass = 0; pass < 4; pass++) {
    let improved = false;

    const nActive = b.activeLegs;
    for (let i = 0; i < nActive; i++) activeBuf[i] = b.activeList[i];

    // 1) Single active leg: drop, lot tweak, strike slide, or 1-for-1 swap
    for (let ai = 0; ai < nActive; ai++) {
      const k = activeBuf[ai];
      const curQ = b.counts[k];
      if (curQ <= 0) continue;

      let bestScore = b.score - 1e-4;
      let bestType = 0;
      let bestDelta = 0;
      let bestNk = -1;
      let bestNq = 0;

      const dropScore = evalMove1(b, prob, k, -curQ, maxLegs, qMax);
      if (dropScore < bestScore) {
        bestScore = dropScore;
        bestType = 1;
        bestDelta = -curQ;
      }

      for (const d of [-2, -1, 1, 2]) {
        if (curQ + d <= 0 || curQ + d > qMax) continue;
        const sc = evalMove1(b, prob, k, d, maxLegs, qMax);
        if (sc < bestScore) {
          bestScore = sc;
          bestType = 1;
          bestDelta = d;
        }
      }

      const col = prob.cols[k];
      const peers = prob.sameInstSideCols.get(`${col.instrument}:${col.side}`) ?? [];
      for (let pi = 0; pi < peers.length; pi++) {
        const nk = peers[pi];
        if (nk === k) continue;
        const sSame = evalMove2(b, prob, k, -curQ, nk, curQ, maxLegs, qMax);
        if (sSame < bestScore) {
          bestScore = sSame;
          bestType = 2;
          bestNk = nk;
          bestNq = curQ;
        }
        if (curQ > 1) {
          const sDown = evalMove2(b, prob, k, -curQ, nk, curQ - 1, maxLegs, qMax);
          if (sDown < bestScore) {
            bestScore = sDown;
            bestType = 2;
            bestNk = nk;
            bestNq = curQ - 1;
          }
        }
        if (curQ < qMax) {
          const sUp = evalMove2(b, prob, k, -curQ, nk, curQ + 1, maxLegs, qMax);
          if (sUp < bestScore) {
            bestScore = sUp;
            bestType = 2;
            bestNk = nk;
            bestNq = curQ + 1;
          }
        }
      }

      if (pass < 2) {
        for (let nk = 0; nk < p; nk++) {
          if (nk === k) continue;
          const nc = prob.cols[nk];
          if (nc.instrument === col.instrument && nc.side === col.side) continue;
          const sc = evalMove2(b, prob, k, -curQ, nk, curQ, maxLegs, qMax);
          if (sc < bestScore) {
            bestScore = sc;
            bestType = 2;
            bestNk = nk;
            bestNq = curQ;
          }
        }
      }

      if (bestType === 1) {
        applyDelta(b, prob, k, bestDelta);
        b.score = bestScore;
        improved = true;
      } else if (bestType === 2) {
        applyDelta(b, prob, k, -curQ);
        applyDelta(b, prob, bestNk, bestNq);
        b.score = bestScore;
        improved = true;
      }
    }

    // Refresh active legs snapshot
    const nActive2 = b.activeLegs;
    for (let i = 0; i < nActive2; i++) activeBuf[i] = b.activeList[i];

    // 2) Pair atomic polish: drop micro-pair, co-scale lots, or co-shift strikes
    for (let i = 0; i < nActive2; i++) {
      const k1 = activeBuf[i];
      if (b.counts[k1] <= 0) continue;
      for (let j = i + 1; j < nActive2; j++) {
        const k2 = activeBuf[j];
        if (b.counts[k2] <= 0) continue;
        const q1 = b.counts[k1];
        const q2 = b.counts[k2];

        let bestScore = b.score - 1e-4;
        let bestKind = 0; // 1 = pair delta, 2 = pair strike shift
        let bd1 = 0,
          bd2 = 0,
          bnk1 = -1,
          bnk2 = -1;

        // Try dropping both legs together (cleanly collapses redundant micro-spreads!)
        const dropBoth = evalMove2(b, prob, k1, -q1, k2, -q2, maxLegs, qMax);
        if (dropBoth < bestScore) {
          bestScore = dropBoth;
          bestKind = 1;
          bd1 = -q1;
          bd2 = -q2;
        }

        for (let pi = 0; pi < 4; pi++) {
          const d1 = pi === 0 || pi === 2 ? 1 : -1;
          const d2 = pi === 0 || pi === 3 ? 1 : -1;
          const sc = evalMove2(b, prob, k1, d1, k2, d2, maxLegs, qMax);
          if (sc < bestScore) {
            bestScore = sc;
            bestKind = 1;
            bd1 = d1;
            bd2 = d2;
          }
        }

        const c1 = prob.cols[k1];
        const c2 = prob.cols[k2];
        const lookupCol = (inst: "call" | "put", side: "BUY" | "SELL", rawStrike: number) => {
          const s = normalizeStrike(rawStrike);
          if (inst === "call") {
            return side === "BUY" ? prob.callBuyByStrike.get(s) : prob.callSellByStrike.get(s);
          }
          return side === "BUY" ? prob.putBuyByStrike.get(s) : prob.putSellByStrike.get(s);
        };

        const shiftPairs: Array<[number, number]> = [
          [step, step],
          [-step, -step],
          [2 * step, 2 * step],
          [-2 * step, -2 * step],
          [-step, step],
          [step, -step],
        ];
        for (let si = 0; si < shiftPairs.length; si++) {
          const nk1 = lookupCol(c1.instrument, c1.side, c1.strike + shiftPairs[si][0]);
          const nk2 = lookupCol(c2.instrument, c2.side, c2.strike + shiftPairs[si][1]);
          if (nk1 === undefined || nk2 === undefined || nk1 === nk2) continue;
          if (nk1 === k2 || nk2 === k1) continue;
          const sc = evalMove4(b, prob, k1, -q1, k2, -q2, nk1, q1, nk2, q2, maxLegs, qMax);
          if (sc < bestScore) {
            bestScore = sc;
            bestKind = 2;
            bnk1 = nk1;
            bnk2 = nk2;
          }
        }

        if (bestKind === 1) {
          applyDelta(b, prob, k1, bd1);
          applyDelta(b, prob, k2, bd2);
          b.score = bestScore;
          improved = true;
        } else if (bestKind === 2) {
          applyDelta(b, prob, k1, -q1);
          applyDelta(b, prob, k2, -q2);
          applyDelta(b, prob, bnk1, q1);
          applyDelta(b, prob, bnk2, q2);
          b.score = bestScore;
          improved = true;
        }
      }
    }

    // 3) Single-leg addition check if room remains
    if (b.activeLegs < maxLegs) {
      let bestScore = b.score - 1e-4;
      let bestK = -1;
      for (let k = 0; k < p; k++) {
        if (b.counts[k] >= qMax) continue;
        const sc = evalMove1(b, prob, k, 1, maxLegs, qMax);
        if (sc < bestScore) {
          bestScore = sc;
          bestK = k;
        }
      }
      if (bestK >= 0) {
        applyDelta(b, prob, bestK, 1);
        b.score = bestScore;
        improved = true;
      }
    }

    if (!improved) break;
  }
}

function solveFastProblemWithSeeds(
  chain: OptionChain,
  sortedNodes: ControlNode[],
  prob: FastEvalProblem,
  maxLegs: number,
  warmSeedLegs: FittedLeg[] | null = null
): FastSolveOutput {
  const spotVals = sortedNodes.map((n) => n.value);
  const spotStrikes = sortedNodes.map((n) => n.strike);
  const qMax = autoMaxLots(spotStrikes, spotVals, chain.contract.lot_size);
  const step = chain.contract.strike_step;

  let maxAbsVal = 0;
  for (let i = 0; i < spotVals.length; i++) {
    maxAbsVal = Math.max(maxAbsVal, Math.abs(spotVals[i]));
  }
  if (maxAbsVal < 1e-3 || maxLegs <= 0 || prob.cols.length === 0) {
    return {
      counts: new Int32Array(prob.cols.length),
      legs: [],
      nodePnls: new Array<number>(sortedNodes.length).fill(0),
      outsideMaxErr: 0,
      score: 0,
      candidateStrikeCount: prob.candidateStrikeCount,
    };
  }

  // Seed 1: Analytical slope-change decomposition
  const slopeSeed = buildSlopeDecompositionSeed(chain, sortedNodes, prob, maxLegs, qMax);
  const bSlope = initBasketFromCounts(prob, slopeSeed, maxLegs);
  greedyExpand(bSlope, prob, maxLegs, qMax);
  coordinatePolish(bSlope, prob, step, maxLegs, qMax);

  let best = bSlope;

  // Seed 2: Zero start + multi-basis greedy (skip only when slope seed already has near-zero residual)
  const residualThreshold =
    prob.legPenalty * best.activeLegs + prob.lotPenalty * best.totalLots + 400;
  if (best.score > residualThreshold) {
    const bZero = initBasketFromCounts(prob, null, maxLegs);
    greedyExpand(bZero, prob, maxLegs, qMax);
    coordinatePolish(bZero, prob, step, maxLegs, qMax);
    if (bZero.score < best.score - 1e-4) {
      best = bZero;
    }
  }

  // Seed 3: Warm start from previous achievable basket (smooth continuity during 60fps drag)
  if (warmSeedLegs && warmSeedLegs.length > 0 && best.score > residualThreshold) {
    const warmCounts = new Int32Array(prob.cols.length);
    for (const leg of warmSeedLegs) {
      if (leg.instrument === "linear") continue;
      const sk = normalizeStrike(leg.strike);
      let idx: number | undefined;
      if (leg.instrument === "call") {
        idx = leg.side === "BUY" ? prob.callBuyByStrike.get(sk) : prob.callSellByStrike.get(sk);
      } else {
        idx = leg.side === "BUY" ? prob.putBuyByStrike.get(sk) : prob.putSellByStrike.get(sk);
      }
      if (idx !== undefined) {
        warmCounts[idx] = Math.min(qMax, leg.lots);
      }
    }
    const bWarm = initBasketFromCounts(prob, warmCounts, maxLegs);
    greedyExpand(bWarm, prob, maxLegs, qMax);
    coordinatePolish(bWarm, prob, step, maxLegs, qMax);
    if (bWarm.score < best.score - 1e-4) {
      best = bWarm;
    }
  }

  const legs = buildLegsFromCounts(chain, prob.cols, best.counts);
  const nodePnls = evaluateBasketNetPnlAtStrikes(legs, spotStrikes, chain.contract.lot_size);

  const outIdxs = [
    prob.outsideStartLeft,
    prob.outsideStartLeft + 1,
    prob.outsideStartLeft + 2,
    prob.outsideStartRight,
    prob.outsideStartRight + 1,
    prob.outsideStartRight + 2,
  ];
  // Measure adverse off-screen cliff at the near/mid guard points (4*step & 12*step outside window)
  const checkOutIdxs = [
    prob.outsideStartLeft + 1,
    prob.outsideStartLeft + 2,
    prob.outsideStartRight,
    prob.outsideStartRight + 1,
  ];
  let outsideMaxErr = 0;
  for (const oi of checkOutIdxs) {
    const adverse = prob.evalTarget[oi] - best.curve[oi];
    if (adverse > outsideMaxErr) outsideMaxErr = adverse;
  }
  // Keep outIdxs referenced cleanly
  void outIdxs;

  return {
    counts: best.counts,
    legs,
    nodePnls,
    outsideMaxErr,
    score: best.score,
    candidateStrikeCount: prob.candidateStrikeCount,
  };
}

function solveFastOptionBasket(
  chain: OptionChain,
  sortedNodes: ControlNode[],
  focusNodeIdx: number,
  maxLegs: number,
  warmSeedLegs: FittedLeg[] | null = null
): FastSolveOutput {
  const prob = buildFastProblem(chain, sortedNodes, focusNodeIdx);
  return solveFastProblemWithSeeds(chain, sortedNodes, prob, maxLegs, warmSeedLegs);
}

function buildAchievableFitResponse(
  chain: OptionChain,
  snappedNodes: ControlNode[],
  targetNodes: ControlNode[],
  legs: FittedLeg[],
  maxLegs: number,
  candidateStrikeCount: number,
  solveTimeSeconds: number,
  statusMessage: string
): FitResponse {
  const step = chain.contract.strike_step;
  const sMin = snappedNodes[0].strike;
  const sMax = snappedNodes[snappedNodes.length - 1].strike;

  // Always include every exact active leg strike AND exact break-even inside [sMin, sMax]
  // so fit.spot_grid / fit.fitted_values preserve razor-sharp piecewise-linear kinks.
  const prelim = analyzeLegs(legs, chain.contract, [sMin, sMax], 0);
  const extraStrikes: number[] = [];
  for (const leg of legs) {
    if (leg.instrument !== "linear") extraStrikes.push(normalizeStrike(leg.strike));
  }
  for (const be of prelim.analysis.break_evens) {
    extraStrikes.push(be);
  }

  const spotGrid = buildEvaluationGrid(snappedNodes, step, extraStrikes);
  const targetValues = interpolateNodes(targetNodes, spotGrid);
  const req: FitRequest = {
    spot_grid: spotGrid,
    target_values: targetValues,
    mode: "net_pnl",
    max_legs: maxLegs,
    allow_short_options: true,
    allow_linear_leg: false,
    max_net_debit: null,
    max_loss: null,
    forbid_unlimited_loss: false,
  };
  return finalizeResponse(
    chain,
    req,
    legs,
    0,
    true,
    statusMessage,
    solveTimeSeconds,
    candidateStrikeCount,
    "fast-preview"
  );
}

let lastCacheKey = "";
let lastCacheLegs: FittedLeg[] | null = null;

function makeNodesCacheKey(
  chain: OptionChain,
  sortedNodes: ControlNode[],
  maxLegs: number
): string {
  const parts = sortedNodes.map((n) => `${normalizeStrike(n.strike)}:${Math.round(n.value)}`);
  const versionTag = chain.updated_at ?? chain.as_of_date;
  return `${versionTag}|${chain.expiry_date}|${chain.is_synthetic ? 1 : 0}|${chain.spot}|${chain.contract.lot_size}|${maxLegs}|${parts.join(",")}`;
}

function snapNodesToOrder(
  originalOrder: ControlNode[],
  sortedNodes: ControlNode[],
  nodePnls: number[]
): ControlNode[] {
  const byId = new Map<string, ControlNode>();
  for (let i = 0; i < sortedNodes.length; i++) {
    byId.set(sortedNodes[i].id, {
      ...sortedNodes[i],
      value: Math.abs(nodePnls[i]) < 1e-6 ? 0 : nodePnls[i],
    });
  }
  return originalOrder.map((orig) => byId.get(orig.id) ?? orig);
}

function areAllNodesAbove(nodes: ControlNode[], threshold: number): boolean {
  return nodes.length > 0 && nodes.every((n) => n.value > threshold);
}

/**
 * Solves a clean integer-lot NIFTY option basket (Calls & Puts only) for a starting preset
 * and snaps every node's value exactly onto the achievable basket's net P&L.
 */
export function solveInitialPreset(
  chain: OptionChain,
  presetNodes: ControlNode[],
  maxLegs = DEFAULT_MAX_LEGS
): AchievableMoveResult {
  const t0 = performance.now();
  const sorted = sortNodesByStrike(presetNodes);
  const solved = solveFastOptionBasket(chain, sorted, -1, maxLegs, null);
  const snappedSorted = sorted.map((n, i) => ({
    ...n,
    value: Math.abs(solved.nodePnls[i]) < 1e-6 ? 0 : solved.nodePnls[i],
  }));
  const snappedNodes = snapNodesToOrder(presetNodes, sorted, solved.nodePnls);

  lastCacheKey = makeNodesCacheKey(chain, snappedSorted, maxLegs);
  lastCacheLegs = solved.legs;

  const fit = buildAchievableFitResponse(
    chain,
    snappedSorted,
    snappedSorted,
    solved.legs,
    maxLegs,
    solved.candidateStrikeCount,
    (performance.now() - t0) / 1000,
    solved.legs.length === 0
      ? "Flat baseline (0 option legs)."
      : `Matched with ${solved.legs.length} NIFTY option ${solved.legs.length === 1 ? "leg" : "legs"}.`
  );

  return {
    accepted: true,
    blocked: false,
    blockReason: null,
    nodes: snappedNodes,
    fit,
  };
}

interface NodeMoveEval {
  ok: boolean;
  reason: string | null;
  solved: FastSolveOutput | null;
  attemptedSorted: ControlNode[];
}

function evaluateNodeMoveCandidate(
  chain: OptionChain,
  currentSorted: ControlNode[],
  baseRange: number,
  focusIdx: number,
  clampedStrike: number,
  candidateValue: number,
  maxLegs: number,
  prob: FastEvalProblem,
  warmLegs: FittedLeg[] | null
): NodeMoveEval {
  const attemptedSorted = currentSorted.map((n, i) =>
    i === focusIdx ? { ...n, strike: clampedStrike, value: candidateValue } : n
  );

  // 1) Explicit no-arbitrage / all-positive funding check
  if (areAllNodesAbove(attemptedSorted, 500)) {
    return {
      ok: false,
      reason: "Options can't guarantee profit at every NIFTY price.",
      solved: null,
      attemptedSorted,
    };
  }

  updateFastProblemTargets(prob, attemptedSorted);
  const solved = solveFastProblemWithSeeds(chain, attemptedSorted, prob, maxLegs, warmLegs);

  // Never accept a basket whose fitted curve is strictly positive across all nodes
  if (solved.nodePnls.every((v) => v > 500)) {
    return {
      ok: false,
      reason: "Options can't guarantee profit at every NIFTY price.",
      solved,
      attemptedSorted,
    };
  }

  const n = attemptedSorted.length;
  let minV = Number.POSITIVE_INFINITY;
  let maxV = Number.NEGATIVE_INFINITY;
  let maeSum = 0;
  let otherMaeSum = 0;
  let otherMaxErr = 0;
  for (let i = 0; i < n; i++) {
    const tv = attemptedSorted[i].value;
    if (tv < minV) minV = tv;
    if (tv > maxV) maxV = tv;
    const err = Math.abs(solved.nodePnls[i] - tv);
    maeSum += err;
    if (i !== focusIdx) {
      otherMaeSum += err;
      if (err > otherMaxErr) otherMaxErr = err;
    }
  }
  const range = Math.max(maxV - minV, 0);
  const allNodeMae = maeSum / n;
  const otherNodeMae = n > 1 ? otherMaeSum / (n - 1) : 0;
  const dragGap = Math.abs(solved.nodePnls[focusIdx] - candidateValue);

  const startVal = currentSorted[focusIdx].value;
  const dragDelta = candidateValue - startVal;
  const actualDelta = solved.nodePnls[focusIdx] - startVal;

  const gapTol = Math.max(2200, 0.14 * range);
  const maeTol = dragDelta < 0 ? Math.max(3500, 0.2 * range) : Math.max(3000, 0.16 * range);
  const otherMaeTol = dragDelta < 0 ? Math.max(3200, 0.2 * range) : Math.max(2600, 0.15 * range);
  const otherMaxTol =
    dragDelta < 0
      ? Math.max(6500, 0.28 * baseRange + 0.18 * Math.abs(dragDelta))
      : Math.max(4800, 0.22 * baseRange + 0.12 * Math.abs(dragDelta));
  const outsideTol = Math.max(36000, 0.9 * Math.max(range, 15000));

  const failedDirection =
    Math.abs(dragDelta) > Math.max(3500, 0.12 * range) &&
    actualDelta * Math.sign(dragDelta) < 0.25 * Math.abs(dragDelta) &&
    dragGap > Math.max(2200, 0.1 * range);

  if (dragGap > gapTol || failedDirection) {
    const reason =
      dragDelta > 0
        ? "Can't raise profit further without taking more risk elsewhere."
        : dragDelta < 0
          ? "Reached the lowest payoff achievable within 6 option legs."
          : "Can't move this strike further within 6 integer-lot legs.";
    return { ok: false, reason, solved, attemptedSorted };
  }

  // Reject if matching the dragged node craters other anchored nodes or dumps hidden off-screen tail risk
  const severeOtherDistortion =
    (allNodeMae > maeTol && otherNodeMae > otherMaeTol) ||
    otherMaxErr > otherMaxTol ||
    solved.outsideMaxErr > outsideTol;

  if (severeOtherDistortion) {
    const reason =
      dragDelta > 0
        ? "Can't raise profit here without lowering other NIFTY levels."
        : "Can't shape that payoff within 6 integer-lot option legs.";
    return { ok: false, reason, solved, attemptedSorted };
  }

  return { ok: true, reason: null, solved, attemptedSorted };
}

/**
 * Projects a live node drag onto the achievable NIFTY option payoff surface (< 20ms).
 * Clamps or blocks unachievable moves (arbitrage / free-lunch / beyond 6-leg option span)
 * and snaps every returned node cleanly onto the achievable curve.
 */
export function projectAchievableNodeMove(
  chain: OptionChain,
  currentNodes: ControlNode[],
  nodeId: string,
  attemptedStrike: number,
  attemptedValue: number,
  maxLegs = DEFAULT_MAX_LEGS
): AchievableMoveResult {
  const t0 = performance.now();
  const currentSorted = sortNodesByStrike(currentNodes);
  const focusIdx = currentSorted.findIndex((n) => n.id === nodeId);

  const baseKey = makeNodesCacheKey(chain, currentSorted, maxLegs);
  const warmLegs = baseKey === lastCacheKey ? lastCacheLegs : null;

  if (focusIdx < 0) {
    const base = solveFastOptionBasket(chain, currentSorted, -1, maxLegs, warmLegs);
    const snappedSorted = currentSorted.map((n, i) => ({ ...n, value: base.nodePnls[i] }));
    const fit = buildAchievableFitResponse(
      chain,
      snappedSorted,
      snappedSorted,
      base.legs,
      maxLegs,
      base.candidateStrikeCount,
      (performance.now() - t0) / 1000,
      "Kept current achievable option basket."
    );
    return {
      accepted: false,
      blocked: true,
      blockReason: "Selected payoff node was not found.",
      nodes: snapNodesToOrder(currentNodes, currentSorted, base.nodePnls),
      fit,
    };
  }

  let baseMin = Number.POSITIVE_INFINITY;
  let baseMax = Number.NEGATIVE_INFINITY;
  for (let i = 0; i < currentSorted.length; i++) {
    const v = currentSorted[i].value;
    if (v < baseMin) baseMin = v;
    if (v > baseMax) baseMax = v;
  }
  const baseRange = Math.max(baseMax - baseMin, 0);

  // Clamp strike strictly between neighbor nodes by strike_step; keep boundaries & spot anchor fixed
  const step = chain.contract.strike_step;
  const node = currentSorted[focusIdx];
  const minListed =
    chain.quotes.length > 0 ? chain.quotes[0].strike : currentSorted[0].strike;
  const maxListed =
    chain.quotes.length > 0
      ? chain.quotes[chain.quotes.length - 1].strike
      : currentSorted[currentSorted.length - 1].strike;
  let clampedStrike = node.strike;
  if (focusIdx > 0 && focusIdx < currentSorted.length - 1 && !node.isSpotAnchor) {
    const minS = Math.max(minListed, currentSorted[focusIdx - 1].strike + step);
    const maxS = Math.min(maxListed, currentSorted[focusIdx + 1].strike - step);
    clampedStrike = Math.max(minS, Math.min(maxS, snapToStrike(attemptedStrike, step)));
  }

  // Build FastEvalProblem ONCE for clampedStrike and reuse across any binary search steps!
  const initialAttempted = currentSorted.map((n, i) =>
    i === focusIdx ? { ...n, strike: clampedStrike, value: attemptedValue } : n
  );
  const prob = buildFastProblem(chain, initialAttempted, focusIdx);

  const fullEval = evaluateNodeMoveCandidate(
    chain,
    currentSorted,
    baseRange,
    focusIdx,
    clampedStrike,
    attemptedValue,
    maxLegs,
    prob,
    warmLegs
  );

  if (fullEval.ok && fullEval.solved) {
    const snappedSorted = fullEval.attemptedSorted.map((n, i) => ({
      ...n,
      value: Math.abs(fullEval.solved!.nodePnls[i]) < 1e-6 ? 0 : fullEval.solved!.nodePnls[i],
    }));
    lastCacheKey = makeNodesCacheKey(chain, snappedSorted, maxLegs);
    lastCacheLegs = fullEval.solved.legs;

    const fit = buildAchievableFitResponse(
      chain,
      snappedSorted,
      fullEval.attemptedSorted,
      fullEval.solved.legs,
      maxLegs,
      fullEval.solved.candidateStrikeCount,
      (performance.now() - t0) / 1000,
      `Live update: ${fullEval.solved.legs.length} NIFTY option ${fullEval.solved.legs.length === 1 ? "leg" : "legs"}.`
    );
    return {
      accepted: true,
      blocked: false,
      blockReason: null,
      nodes: snapNodesToOrder(currentNodes, fullEval.attemptedSorted, fullEval.solved.nodePnls),
      fit,
    };
  }

  // Blocked: binary-search 4 fast steps along the drag segment from current -> attempted
  const startVal = node.value;
  let lo = 0;
  let hi = 1;
  let bestOk: NodeMoveEval | null = null;

  if (Math.abs(attemptedValue - startVal) > 500) {
    for (let iter = 0; iter < 4; iter++) {
      const mid = 0.5 * (lo + hi);
      const testVal = startVal + mid * (attemptedValue - startVal);
      const ev = evaluateNodeMoveCandidate(
        chain,
        currentSorted,
        baseRange,
        focusIdx,
        clampedStrike,
        testVal,
        maxLegs,
        prob,
        bestOk && bestOk.solved ? bestOk.solved.legs : warmLegs
      );
      if (ev.ok && ev.solved) {
        bestOk = ev;
        lo = mid;
      } else {
        hi = mid;
      }
    }
  }

  let finalSortedNodes: ControlNode[];
  let finalLegs: FittedLeg[];
  let finalPnls: number[];

  if (bestOk && bestOk.solved) {
    finalSortedNodes = bestOk.attemptedSorted;
    finalLegs = bestOk.solved.legs;
    finalPnls = bestOk.solved.nodePnls;
  } else if (warmLegs !== null) {
    finalSortedNodes = currentSorted;
    finalLegs = warmLegs;
    finalPnls = evaluateBasketNetPnlAtStrikes(
      warmLegs,
      currentSorted.map((n) => n.strike),
      chain.contract.lot_size
    );
  } else {
    const base = solveFastOptionBasket(chain, currentSorted, -1, maxLegs, null);
    finalSortedNodes = currentSorted;
    finalLegs = base.legs;
    finalPnls = base.nodePnls;
  }

  const snappedSorted = finalSortedNodes.map((n, i) => ({
    ...n,
    value: Math.abs(finalPnls[i]) < 1e-6 ? 0 : finalPnls[i],
  }));
  lastCacheKey = makeNodesCacheKey(chain, snappedSorted, maxLegs);
  lastCacheLegs = finalLegs;

  const blockReason =
    fullEval.reason ?? "That payoff move isn't achievable with NIFTY options.";

  const fit = buildAchievableFitResponse(
    chain,
    snappedSorted,
    snappedSorted,
    finalLegs,
    maxLegs,
    prob.candidateStrikeCount,
    (performance.now() - t0) / 1000,
    blockReason
  );

  return {
    accepted: false,
    blocked: true,
    blockReason,
    nodes: snapNodesToOrder(currentNodes, finalSortedNodes, finalPnls),
    fit,
  };
}

interface CurveShiftEval {
  ok: boolean;
  reason: string | null;
  solved: FastSolveOutput | null;
  attemptedSorted: ControlNode[];
}

function evaluateCurveShiftCandidate(
  chain: OptionChain,
  baseSorted: ControlNode[],
  deltaValue: number,
  maxLegs: number,
  prob: FastEvalProblem,
  warmLegs: FittedLeg[] | null
): CurveShiftEval {
  const attemptedSorted = baseSorted.map((n) => ({ ...n, value: n.value + deltaValue }));

  if (areAllNodesAbove(attemptedSorted, 500)) {
    return {
      ok: false,
      reason: "Options can't guarantee profit at every NIFTY price.",
      solved: null,
      attemptedSorted,
    };
  }

  updateFastProblemTargets(prob, attemptedSorted);
  const solved = solveFastProblemWithSeeds(chain, attemptedSorted, prob, maxLegs, warmLegs);
  if (solved.nodePnls.every((v) => v > 500)) {
    return {
      ok: false,
      reason: "Options can't guarantee profit at every NIFTY price.",
      solved,
      attemptedSorted,
    };
  }

  const n = attemptedSorted.length;
  let minV = Number.POSITIVE_INFINITY;
  let maxV = Number.NEGATIVE_INFINITY;
  let maeSum = 0;
  let maxErr = 0;
  let avgShift = 0;
  for (let i = 0; i < n; i++) {
    const tv = attemptedSorted[i].value;
    if (tv < minV) minV = tv;
    if (tv > maxV) maxV = tv;
    const err = Math.abs(solved.nodePnls[i] - tv);
    maeSum += err;
    if (err > maxErr) maxErr = err;
    avgShift += solved.nodePnls[i] - baseSorted[i].value;
  }
  const range = Math.max(maxV - minV, 0);
  const mae = maeSum / n;
  avgShift /= n;

  const maeTol = Math.max(2000, 0.14 * Math.max(range, Math.abs(deltaValue)));
  const maxErrTol = Math.max(3200, 0.22 * Math.max(range, Math.abs(deltaValue)));
  const outsideTol = Math.max(20000, 0.5 * Math.max(range, 15000));
  const failedShift =
    Math.abs(deltaValue) > 1500 && avgShift * Math.sign(deltaValue) < 0.35 * Math.abs(deltaValue);

  if (mae > maeTol || maxErr > maxErrTol || failedShift || solved.outsideMaxErr > outsideTol) {
    const reason =
      deltaValue > 0
        ? "Can't lift the whole payoff curve without adding risk."
        : "Can't shift the whole curve freely at real option prices.";
    return { ok: false, reason, solved, attemptedSorted };
  }

  return { ok: true, reason: null, solved, attemptedSorted };
}

/**
 * Projects a vertical shift of the whole payoff curve onto achievable NIFTY option baskets (< 20ms).
 * Blocks impossible vertical shifts (such as lifting a whole curve into guaranteed profit).
 */
export function projectAchievableCurveShift(
  chain: OptionChain,
  baseNodes: ControlNode[],
  deltaValue: number,
  maxLegs = DEFAULT_MAX_LEGS
): AchievableMoveResult {
  const t0 = performance.now();
  const baseSorted = sortNodesByStrike(baseNodes);
  const baseKey = makeNodesCacheKey(chain, baseSorted, maxLegs);
  const warmLegs = baseKey === lastCacheKey ? lastCacheLegs : null;

  if (Math.abs(deltaValue) < 1) {
    const legs =
      warmLegs ?? solveFastOptionBasket(chain, baseSorted, -1, maxLegs, null).legs;
    const pnls = evaluateBasketNetPnlAtStrikes(
      legs,
      baseSorted.map((n) => n.strike),
      chain.contract.lot_size
    );
    const snappedSorted = baseSorted.map((n, i) => ({
      ...n,
      value: Math.abs(pnls[i]) < 1e-6 ? 0 : pnls[i],
    }));
    const fit = buildAchievableFitResponse(
      chain,
      snappedSorted,
      snappedSorted,
      legs,
      maxLegs,
      chain.quotes.length,
      (performance.now() - t0) / 1000,
      "Unchanged achievable option basket."
    );
    return {
      accepted: true,
      blocked: false,
      blockReason: null,
      nodes: snapNodesToOrder(baseNodes, baseSorted, pnls),
      fit,
    };
  }

  const prob = buildFastProblem(chain, baseSorted, -1);

  const fullEval = evaluateCurveShiftCandidate(
    chain,
    baseSorted,
    deltaValue,
    maxLegs,
    prob,
    warmLegs
  );
  if (fullEval.ok && fullEval.solved) {
    const snappedSorted = fullEval.attemptedSorted.map((n, i) => ({
      ...n,
      value: Math.abs(fullEval.solved!.nodePnls[i]) < 1e-6 ? 0 : fullEval.solved!.nodePnls[i],
    }));
    lastCacheKey = makeNodesCacheKey(chain, snappedSorted, maxLegs);
    lastCacheLegs = fullEval.solved.legs;

    const fit = buildAchievableFitResponse(
      chain,
      snappedSorted,
      fullEval.attemptedSorted,
      fullEval.solved.legs,
      maxLegs,
      fullEval.solved.candidateStrikeCount,
      (performance.now() - t0) / 1000,
      `Shifted curve (${fullEval.solved.legs.length} option legs).`
    );
    return {
      accepted: true,
      blocked: false,
      blockReason: null,
      nodes: snapNodesToOrder(baseNodes, fullEval.attemptedSorted, fullEval.solved.nodePnls),
      fit,
    };
  }

  let lo = 0;
  let hi = 1;
  let bestOk: CurveShiftEval | null = null;
  if (Math.abs(deltaValue) > 800) {
    for (let iter = 0; iter < 4; iter++) {
      const mid = 0.5 * (lo + hi);
      const ev = evaluateCurveShiftCandidate(
        chain,
        baseSorted,
        mid * deltaValue,
        maxLegs,
        prob,
        bestOk && bestOk.solved ? bestOk.solved.legs : warmLegs
      );
      if (ev.ok && ev.solved) {
        bestOk = ev;
        lo = mid;
      } else {
        hi = mid;
      }
    }
  }

  let finalLegs: FittedLeg[];
  let finalPnls: number[];
  if (bestOk && bestOk.solved) {
    finalLegs = bestOk.solved.legs;
    finalPnls = bestOk.solved.nodePnls;
  } else if (warmLegs !== null) {
    finalLegs = warmLegs;
    finalPnls = evaluateBasketNetPnlAtStrikes(
      warmLegs,
      baseSorted.map((n) => n.strike),
      chain.contract.lot_size
    );
  } else {
    updateFastProblemTargets(prob, baseSorted);
    const base = solveFastProblemWithSeeds(chain, baseSorted, prob, maxLegs, null);
    finalLegs = base.legs;
    finalPnls = base.nodePnls;
  }

  const snappedSorted = baseSorted.map((n, i) => ({
    ...n,
    value: Math.abs(finalPnls[i]) < 1e-6 ? 0 : finalPnls[i],
  }));
  lastCacheKey = makeNodesCacheKey(chain, snappedSorted, maxLegs);
  lastCacheLegs = finalLegs;

  const blockReason =
    fullEval.reason ?? "Can't shift the whole curve freely at real option prices.";

  const fit = buildAchievableFitResponse(
    chain,
    snappedSorted,
    snappedSorted,
    finalLegs,
    maxLegs,
    prob.candidateStrikeCount,
    (performance.now() - t0) / 1000,
    blockReason
  );

  return {
    accepted: false,
    blocked: true,
    blockReason,
    nodes: snapNodesToOrder(baseNodes, baseSorted, finalPnls),
    fit,
  };
}
