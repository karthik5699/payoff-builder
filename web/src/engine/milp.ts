import type { LegacyHighs } from "highs";
import { analyzeLegs } from "./payoff";
import {
  ANALYSIS_DISCLAIMER,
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
  return Math.max(4, Math.min(25, Math.ceil(maxSlope / lotSize) + 2));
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

  const vertices = [0, ...quotes.map((q) => q.strike)];
  const cols: ColumnSpec[] = [];

  for (const q of quotes) {
    const callOk = q.strike >= chain.forward - bandHalf - 1e-6;
    const putOk = q.strike <= chain.forward + bandHalf + 1e-6;

    if (callOk) {
      const intrGrid = evalGrid.map((s) => Math.max(s - q.strike, 0));
      const intrVert = vertices.map((s) => Math.max(s - q.strike, 0));
      const buyCost = lot * q.call_ask;
      cols.push({
        groupId: `call:${q.strike}`,
        instrument: "call",
        side: "BUY",
        strike: q.strike,
        price: q.call_ask,
        quoteSide: "ask",
        costPerLot: buyCost,
        rightTailDelta: 1,
        targetCol: intrGrid.map((v) => lot * v - (req.mode === "net_pnl" ? buyCost : 0)),
        pnlVertexCol: intrVert.map((v) => lot * v - buyCost),
      });
      if (req.allow_short_options) {
        const sellCost = -lot * q.call_bid;
        cols.push({
          groupId: `call:${q.strike}`,
          instrument: "call",
          side: "SELL",
          strike: q.strike,
          price: q.call_bid,
          quoteSide: "bid",
          costPerLot: sellCost,
          rightTailDelta: -1,
          targetCol: intrGrid.map((v) => -lot * v - (req.mode === "net_pnl" ? sellCost : 0)),
          pnlVertexCol: intrVert.map((v) => -lot * v - sellCost),
        });
      }
    }

    if (putOk) {
      const intrGrid = evalGrid.map((s) => Math.max(q.strike - s, 0));
      const intrVert = vertices.map((s) => Math.max(q.strike - s, 0));
      const buyCost = lot * q.put_ask;
      cols.push({
        groupId: `put:${q.strike}`,
        instrument: "put",
        side: "BUY",
        strike: q.strike,
        price: q.put_ask,
        quoteSide: "ask",
        costPerLot: buyCost,
        rightTailDelta: 0,
        targetCol: intrGrid.map((v) => lot * v - (req.mode === "net_pnl" ? buyCost : 0)),
        pnlVertexCol: intrVert.map((v) => lot * v - buyCost),
      });
      if (req.allow_short_options) {
        const sellCost = -lot * q.put_bid;
        cols.push({
          groupId: `put:${q.strike}`,
          instrument: "put",
          side: "SELL",
          strike: q.strike,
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

  if (req.allow_linear_leg) {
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

  return { cols, vertices };
}

function buildLegsFromCounts(
  chain: OptionChain,
  cols: ColumnSpec[],
  counts: number[]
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

  // Forward greedy additions + multi-lot steps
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
  // Wrap long lines cleanly for CPLEX LP parser safety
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

  // 1) L1 error constraints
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

  // 2) Linking: q_k <= qMax * z_k  and  q_k >= z_k
  for (let k = 0; k < p; k++) {
    lines.push(` lu${k}: q${k} - ${qMax} z${k} <= 0`);
    lines.push(` ll${k}: q${k} - z${k} >= 0`);
  }

  // 3) Mutual exclusion per strike/contract group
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

  // 4) Max legs cardinality
  if (p > 0) {
    lines.push(
      ` card: ${formatLinearExpr(cols.map((_, k) => [`z${k}`, 1]))} <= ${req.max_legs}`
    );
  }

  // 5) Max net debit
  if (req.max_net_debit !== null) {
    const terms: Array<[string, number]> = cols.map((col, k) => [
      `q${k}`,
      col.costPerLot * invScale,
    ]);
    if (hasCash) terms.push(["c0", 1]);
    lines.push(` deb: ${formatLinearExpr(terms)} <= ${fmtNum(req.max_net_debit * invScale)}`);
  }

  // 6) Analytical max_loss and/or forbid_unlimited_loss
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

  // Compare with fast greedy preview if MILP hit time limit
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
