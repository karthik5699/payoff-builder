import { evaluateGrossAtSpot } from "./engine/payoff";
import type { ControlNode, FitResponse, OptionChain } from "./engine/types";
import { snapToStrike } from "./presets";

export interface ChartState {
  chain: OptionChain;
  nodes: ControlNode[];
  fit: FitResponse | null;
  blocked: boolean;
  blockReason: string | null;
}

export interface ChartCallbacks {
  onNodeMove: (
    nodeId: string,
    attemptedStrike: number,
    attemptedValue: number,
    isDragging: boolean,
    baseNodes?: ControlNode[]
  ) => void;
  onCurveShift: (
    baseNodes: ControlNode[],
    deltaValue: number,
    isDragging: boolean
  ) => void;
  onDragEnd: () => void;
}

const SVG_NS = "http://www.w3.org/2000/svg";

function el<K extends keyof SVGElementTagNameMap>(
  tag: K,
  attrs: Record<string, string | number> = {}
): SVGElementTagNameMap[K] {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    node.setAttribute(k, String(v));
  }
  return node;
}

function formatInrCompact(val: number): string {
  const abs = Math.abs(val);
  const sign = val < 0 ? "-" : val > 0 ? "+" : "";
  if (abs >= 100_000) return `${sign}₹${(abs / 100_000).toFixed(1)}L`;
  if (abs >= 1_000) return `${sign}₹${(abs / 1_000).toFixed(abs >= 10_000 ? 0 : 1)}k`;
  return `${sign}₹${Math.round(abs)}`;
}

function formatInrFull(val: number): string {
  const rounded = Math.round(val);
  if (rounded === 0) return "₹0";
  const sign = rounded < 0 ? "-" : "+";
  return `${sign}₹${Math.abs(rounded).toLocaleString("en-IN")}`;
}

function niceStep(range: number, targetTicks: number): number {
  const raw = range / Math.max(targetTicks, 1);
  const pow10 = Math.pow(10, Math.floor(Math.log10(Math.max(raw, 1))));
  const norm = raw / pow10;
  let step = 1;
  if (norm <= 1.5) step = 1;
  else if (norm <= 3) step = 2;
  else if (norm <= 7) step = 5;
  else step = 10;
  return step * pow10;
}

export class PayoffChart {
  private container: HTMLElement;
  private svg: SVGSVGElement;
  private tooltip: HTMLDivElement;
  private callbacks: ChartCallbacks;
  private state: ChartState | null = null;

  private width = 760;
  private height = 470;
  private pad = { top: 32, right: 24, bottom: 54, left: 68 };

  private yDomain: [number, number] = [-25_000, 30_000];
  private draggingNodeId: string | null = null;
  private draggingCurve = false;
  private dragStartClientY = 0;
  private dragStartYRange = 55_000;
  private dragNodeBaseNodes: ControlNode[] = [];
  private dragCurveBaseNodes: ControlNode[] = [];
  private dragPointerSvg: { x: number; y: number } | null = null;
  private lastAttemptKey: string | null = null;
  private lastShiftDelta: number | null = null;
  private hoverSpot: number | null = null;
  private focusedNodeId: string | null = null;
  private isRendering = false;
  private svgRect: DOMRect | null = null;
  private resizeObserver: ResizeObserver;

  private handleWindowPointerMove: (e: PointerEvent) => void;
  private handleWindowPointerUp: () => void;
  private handleInvalidateRect: () => void;

  constructor(container: HTMLElement, callbacks: ChartCallbacks) {
    this.container = container;
    this.callbacks = callbacks;
    this.container.classList.add("chart-host");

    this.svg = el("svg", {
      class: "payoff-svg",
      role: "group",
      "aria-label": "Interactive NIFTY 50 expiry payoff chart",
    });
    this.container.appendChild(this.svg);

    this.tooltip = document.createElement("div");
    this.tooltip.className = "chart-tooltip";
    this.tooltip.hidden = true;
    this.container.appendChild(this.tooltip);

    this.handleWindowPointerMove = (e: PointerEvent) => this.onDragMove(e);
    this.handleWindowPointerUp = () => this.endDrag();
    this.handleInvalidateRect = () => {
      this.svgRect = null;
    };

    this.bindPointerEvents();
    this.resizeObserver = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.floor(entry.contentRect.width);
        if (w > 120) {
          this.width = w;
          this.height = w < 520 ? 350 : 470;
          this.pad.left = w < 520 ? 58 : 68;
          this.pad.right = w < 520 ? 16 : 24;
          this.svgRect = null;
          this.render();
        }
      }
    });
    this.resizeObserver.observe(this.container);
  }

  public destroy(): void {
    this.resizeObserver.disconnect();
    window.removeEventListener("pointermove", this.handleWindowPointerMove);
    window.removeEventListener("pointerup", this.handleWindowPointerUp);
    window.removeEventListener("pointercancel", this.handleWindowPointerUp);
    window.removeEventListener("scroll", this.handleInvalidateRect);
    window.removeEventListener("resize", this.handleInvalidateRect);
  }

  public resetYDomain(state: ChartState): void {
    const analyticalPts = this.buildAnalyticalCurve(state);
    const vals: number[] = [
      0,
      ...state.nodes.map((n) => n.value),
      ...analyticalPts.map((p) => p.y),
    ];
    const minV = Math.min(...vals);
    const maxV = Math.max(...vals);
    const span = Math.max(maxV - minV, 22_000);
    const botMargin = Math.max(span * 0.42, 14_000);
    const topMargin = Math.max(span * 0.42, 26_000);
    const lo = Math.min(minV - botMargin, -12_000);
    const hi = Math.max(maxV + topMargin, 20_000);
    const step = niceStep(hi - lo, 6);
    this.yDomain = [Math.floor(lo / step) * step, Math.ceil(hi / step) * step];
  }

  private expandYDomainOutward(state: ChartState): void {
    const analyticalPts = this.buildAnalyticalCurve(state);
    const vals: number[] = [
      ...state.nodes.map((n) => n.value),
      ...analyticalPts.map((p) => p.y),
    ];
    if (vals.length === 0) return;
    const minV = Math.min(...vals);
    const maxV = Math.max(...vals);
    let [yMin, yMax] = this.yDomain;
    const span = Math.max(yMax - yMin, 20_000);
    const edgePad = span * 0.04;
    const step = niceStep(span, 6);
    let changed = false;

    if (maxV > yMax - edgePad) {
      const nextMax = Math.ceil((maxV + Math.max(span * 0.1, 4_000)) / step) * step;
      if (nextMax > yMax) {
        yMax = nextMax;
        changed = true;
      }
    }
    if (minV < yMin + edgePad) {
      const nextMin = Math.floor((minV - Math.max(span * 0.1, 4_000)) / step) * step;
      if (nextMin < yMin) {
        yMin = nextMin;
        changed = true;
      }
    }
    if (changed) {
      this.yDomain = [yMin, yMax];
    }
  }

  public update(state: ChartState, autoScaleY = false): void {
    this.state = state;
    if (autoScaleY && !this.draggingNodeId && !this.draggingCurve) {
      this.resetYDomain(state);
    } else {
      this.expandYDomainOutward(state);
    }
    this.render();
  }

  private plotBounds() {
    return {
      x0: this.pad.left,
      x1: this.width - this.pad.right,
      y0: this.pad.top,
      y1: this.height - this.pad.bottom,
    };
  }

  private xDomain(): [number, number] {
    if (!this.state || this.state.nodes.length === 0) return [23250, 25750];
    const sorted = [...this.state.nodes].sort((a, b) => a.strike - b.strike);
    return [sorted[0].strike, sorted[sorted.length - 1].strike];
  }

  private xToPx(s: number): number {
    const [d0, d1] = this.xDomain();
    const { x0, x1 } = this.plotBounds();
    return x0 + ((s - d0) / Math.max(d1 - d0, 1)) * (x1 - x0);
  }

  private pxToX(px: number): number {
    const [d0, d1] = this.xDomain();
    const { x0, x1 } = this.plotBounds();
    const t = Math.max(0, Math.min(1, (px - x0) / Math.max(x1 - x0, 1)));
    return d0 + t * (d1 - d0);
  }

  private yToPx(val: number): number {
    const [yMin, yMax] = this.yDomain;
    const { y0, y1 } = this.plotBounds();
    return y1 - ((val - yMin) / Math.max(yMax - yMin, 1)) * (y1 - y0);
  }

  private pxToY(py: number, overshootPx = 0): number {
    const [yMin, yMax] = this.yDomain;
    const { y0, y1 } = this.plotBounds();
    const clamped = Math.max(y0 - overshootPx, Math.min(y1 + overshootPx, py));
    const t = (y1 - clamped) / Math.max(y1 - y0, 1);
    return yMin + t * (yMax - yMin);
  }

  private refreshSvgRect(): DOMRect {
    this.svgRect = this.svg.getBoundingClientRect();
    return this.svgRect;
  }

  private clientToSvg(clientX: number, clientY: number): { x: number; y: number } {
    const rect = this.svgRect ?? this.refreshSvgRect();
    return {
      x: clientX - rect.left,
      y: clientY - rect.top,
    };
  }

  private samplePiecewise(xs: number[], ys: number[], s: number): number {
    if (xs.length === 0) return 0;
    if (s <= xs[0]) return ys[0];
    if (s >= xs[xs.length - 1]) return ys[ys.length - 1];
    for (let i = 0; i < xs.length - 1; i++) {
      if (s >= xs[i] && s <= xs[i + 1]) {
        const t = (s - xs[i]) / Math.max(xs[i + 1] - xs[i], 1e-9);
        return ys[i] + t * (ys[i + 1] - ys[i]);
      }
    }
    return ys[ys.length - 1];
  }

  private evalExactNetPnl(state: ChartState, strike: number, fallback: number): number {
    const fit = state.fit;
    if (fit && fit.feasible && fit.analysis) {
      return (
        evaluateGrossAtSpot(
          fit.legs,
          fit.analysis.cash_offset,
          strike,
          fit.analysis.lot_size
        ) - fit.analysis.cost.total_entry_cost
      );
    }
    if (fit?.fitted_values && fit.spot_grid.length >= 2) {
      return this.samplePiecewise(fit.spot_grid, fit.fitted_values, strike);
    }
    return fallback;
  }

  private getCurveValueAt(strike: number, fallback: number): number {
    if (!this.state) return fallback;
    return this.evalExactNetPnl(this.state, strike, fallback);
  }

  /**
   * Builds the exact minimal analytical piecewise-linear vertices inside [d0, d1]:
   * window boundaries + true option-strike kinks + exact ₹0 break-even crossings.
   * Guarantees crisp straight segments with zero curved sampling or chamfered kinks.
   */
  private buildAnalyticalCurve(state: ChartState): Array<{ x: number; y: number }> {
    const sorted = [...state.nodes].sort((a, b) => a.strike - b.strike);
    if (sorted.length < 2) {
      return sorted.map((n) => ({ x: n.strike, y: n.value }));
    }
    const d0 = sorted[0].strike;
    const d1 = sorted[sorted.length - 1].strike;
    const fit = state.fit;

    let rawPts: Array<{ x: number; y: number }>;
    if (fit && fit.feasible && fit.analysis) {
      const xs: number[] = [d0, d1];
      for (const k of fit.analysis.kinks) {
        if (k.strike > d0 + 1e-6 && k.strike < d1 - 1e-6) {
          xs.push(k.strike);
        }
      }
      for (const be of fit.analysis.break_evens) {
        if (be > d0 + 1e-6 && be < d1 - 1e-6) {
          xs.push(be);
        }
      }
      xs.sort((a, b) => a - b);

      const uniqXs: number[] = [];
      for (const x of xs) {
        if (uniqXs.length === 0 || x - uniqXs[uniqXs.length - 1] > 1e-5) {
          uniqXs.push(x);
        }
      }

      rawPts = uniqXs.map((x) => {
        const y = this.evalExactNetPnl(state, x, 0);
        return { x, y: Math.abs(y) < 1e-5 ? 0 : y };
      });
    } else if (fit?.fitted_values && fit.spot_grid.length >= 2) {
      rawPts = fit.spot_grid.map((x, i) => ({ x, y: fit.fitted_values![i] }));
    } else {
      rawPts = sorted.map((n) => ({ x: n.strike, y: n.value }));
    }

    // Guarantee exact ₹0 vertices on every sign-crossing segment
    const pts: Array<{ x: number; y: number }> = [];
    for (let i = 0; i < rawPts.length; i++) {
      const curr = rawPts[i];
      if (pts.length > 0) {
        const prev = pts[pts.length - 1];
        if ((prev.y < -1e-5 && curr.y > 1e-5) || (prev.y > 1e-5 && curr.y < -1e-5)) {
          const xZero = prev.x - (prev.y * (curr.x - prev.x)) / (curr.y - prev.y);
          if (xZero > prev.x + 1e-5 && xZero < curr.x - 1e-5) {
            pts.push({ x: xZero, y: 0 });
          }
        }
      }
      pts.push(curr);
    }
    return pts;
  }

  private bindPointerEvents(): void {
    window.addEventListener("pointermove", this.handleWindowPointerMove);
    window.addEventListener("pointerup", this.handleWindowPointerUp);
    window.addEventListener("pointercancel", this.handleWindowPointerUp);
    window.addEventListener("scroll", this.handleInvalidateRect, { passive: true });
    window.addEventListener("resize", this.handleInvalidateRect, { passive: true });

    this.svg.addEventListener("lostpointercapture", () => this.endDrag());

    this.svg.addEventListener("pointerenter", () => {
      this.refreshSvgRect();
    });

    this.svg.addEventListener("pointermove", (e: PointerEvent) => {
      if (!this.state || this.draggingNodeId || this.draggingCurve) return;
      const pt = this.clientToSvg(e.clientX, e.clientY);
      const { x0, x1, y0, y1 } = this.plotBounds();
      if (pt.x >= x0 && pt.x <= x1 && pt.y >= y0 && pt.y <= y1) {
        this.hoverSpot = this.pxToX(pt.x);
        this.renderHover(pt.x, pt.y);
      } else {
        this.clearHover();
      }
    });

    this.svg.addEventListener("pointerleave", () => {
      if (!this.draggingNodeId && !this.draggingCurve) {
        this.clearHover();
      }
    });
  }

  private onDragMove(e: PointerEvent): void {
    if (!this.state) return;
    if (!this.draggingNodeId && !this.draggingCurve) return;

    const pt = this.clientToSvg(e.clientX, e.clientY);
    this.dragPointerSvg = pt;
    this.hoverSpot = null;
    this.tooltip.hidden = true;

    if (this.draggingNodeId) {
      const baseList =
        this.dragNodeBaseNodes.length > 0 ? this.dragNodeBaseNodes : this.state.nodes;
      const sorted = [...baseList].sort((a, b) => a.strike - b.strike);
      const idx = sorted.findIndex((n) => n.id === this.draggingNodeId);
      if (idx < 0) return;

      const targetNode = sorted[idx];
      const step = this.state.chain.contract.strike_step;
      const rawY = this.pxToY(pt.y, 70);
      const snapY = e.shiftKey ? 50 : 250;
      const attemptedValue = Math.round(rawY / snapY) * snapY;

      let attemptedStrike = targetNode.strike;
      const isBoundary = idx === 0 || idx === sorted.length - 1;
      if (!isBoundary && !targetNode.isSpotAnchor) {
        const minS = sorted[idx - 1].strike + step;
        const maxS = sorted[idx + 1].strike - step;
        if (minS <= maxS) {
          const rawX = snapToStrike(this.pxToX(pt.x), step);
          attemptedStrike = Math.max(minS, Math.min(maxS, rawX));
        }
      }

      const attemptKey = `${this.draggingNodeId}:${attemptedStrike}:${attemptedValue}`;
      if (attemptKey !== this.lastAttemptKey) {
        this.lastAttemptKey = attemptKey;
        this.callbacks.onNodeMove(
          this.draggingNodeId,
          attemptedStrike,
          attemptedValue,
          true,
          this.dragNodeBaseNodes
        );
      } else if (this.state.blocked) {
        this.renderGhostLayer();
      }
      return;
    }

    if (this.draggingCurve) {
      const { y0, y1 } = this.plotBounds();
      const dyPx = this.dragStartClientY - e.clientY;
      const dyVal = (dyPx / Math.max(y1 - y0, 1)) * this.dragStartYRange;
      const snapY = e.shiftKey ? 50 : 250;
      const snappedDy = Math.round(dyVal / snapY) * snapY;

      if (snappedDy !== this.lastShiftDelta) {
        this.lastShiftDelta = snappedDy;
        this.callbacks.onCurveShift(this.dragCurveBaseNodes, snappedDy, true);
      } else if (this.state.blocked) {
        this.renderDragPillLayer();
      }
    }
  }

  private endDrag(): void {
    if (!this.draggingNodeId && !this.draggingCurve) return;
    this.draggingNodeId = null;
    this.draggingCurve = false;
    this.dragPointerSvg = null;
    this.dragNodeBaseNodes = [];
    this.dragCurveBaseNodes = [];
    this.lastAttemptKey = null;
    this.lastShiftDelta = null;
    this.svg.classList.remove("is-dragging");
    this.callbacks.onDragEnd();
    this.render();
  }

  private clearHover(): void {
    this.hoverSpot = null;
    this.tooltip.hidden = true;
    const prev = this.svg.querySelector("#hover-layer");
    if (prev) prev.innerHTML = "";
  }

  private renderHover(px: number, py: number): void {
    if (!this.state || this.hoverSpot === null) return;
    const layer = this.svg.querySelector("#hover-layer");
    if (!layer) return;
    layer.innerHTML = "";

    const { y0, y1 } = this.plotBounds();
    const s = this.hoverSpot;
    const sorted = [...this.state.nodes].sort((a, b) => a.strike - b.strike);
    const fallbackVal = this.samplePiecewise(
      sorted.map((n) => n.strike),
      sorted.map((n) => n.value),
      s
    );
    const curveVal = this.getCurveValueAt(s, fallbackVal);
    const xPx = this.xToPx(s);
    const yPx = Math.max(y0, Math.min(y1, this.yToPx(curveVal)));

    layer.appendChild(
      el("line", {
        x1: xPx,
        x2: xPx,
        y1: y0,
        y2: y1,
        stroke: "#94A3B8",
        "stroke-width": 1,
        "stroke-dasharray": "3 3",
      })
    );
    layer.appendChild(
      el("circle", {
        cx: xPx,
        cy: yPx,
        r: 4.5,
        fill: curveVal >= 0 ? "#047857" : "#BE123C",
        stroke: "#FFFFFF",
        "stroke-width": 1.75,
      })
    );

    const pct = ((s - this.state.chain.spot) / this.state.chain.spot) * 100;
    const pctStr = Math.abs(pct) < 0.05 ? "0.0%" : `${pct > 0 ? "+" : ""}${pct.toFixed(1)}%`;

    this.tooltip.innerHTML = `
      <div class="tt-head">NIFTY ${Math.round(s).toLocaleString("en-IN")} <span>(${pctStr})</span></div>
      <div class="tt-row">
        <span>Expiry P&amp;L</span>
        <strong class="${curveVal >= 0 ? "is-profit" : "is-loss"}">${formatInrFull(curveVal)}</strong>
      </div>
    `;
    this.tooltip.hidden = false;
    const flipLeft = px > this.width * 0.65;
    const left = flipLeft ? Math.max(8, px - 190) : Math.min(this.width - 188, px + 14);
    const top = Math.max(10, Math.min(this.height - 84, py - 24));
    this.tooltip.style.transform = `translate(${Math.round(left)}px, ${Math.round(top)}px)`;
  }

  private renderGhostLayer(): void {
    const layer = this.svg.querySelector("#ghost-layer");
    if (!layer) return;
    layer.innerHTML = "";
    if (!this.state || !this.draggingNodeId || !this.state.blocked || !this.dragPointerSvg) return;

    const node = this.state.nodes.find((n) => n.id === this.draggingNodeId);
    if (!node) return;
    const { x0, x1, y0, y1 } = this.plotBounds();
    const curveVal = this.getCurveValueAt(node.strike, node.value);
    const cx = this.xToPx(node.strike);
    const cy = Math.max(y0, Math.min(y1, this.yToPx(curveVal)));

    const gx = Math.max(x0 + 8, Math.min(x1 - 8, this.dragPointerSvg.x));
    const gy = Math.max(y0 + 8, Math.min(y1 - 8, this.dragPointerSvg.y));
    const dist = Math.hypot(gx - cx, gy - cy);
    if (dist < 10) return;

    layer.appendChild(
      el("line", {
        x1: cx,
        y1: cy,
        x2: gx,
        y2: gy,
        stroke: "#BE123C",
        "stroke-width": 1.5,
        "stroke-dasharray": "3 3",
        opacity: 0.5,
      })
    );
    layer.appendChild(
      el("circle", {
        cx: gx,
        cy: gy,
        r: 5.5,
        fill: "#BE123C",
        "fill-opacity": 0.1,
        stroke: "#BE123C",
        "stroke-width": 1.25,
        opacity: 0.55,
      })
    );
  }

  private renderDragPillLayer(): void {
    const layer = this.svg.querySelector("#drag-pill-layer");
    if (!layer) return;
    layer.innerHTML = "";
    if (!this.state) return;
    const { x0, x1, y0, y1 } = this.plotBounds();

    if (this.draggingNodeId) {
      const node = this.state.nodes.find((n) => n.id === this.draggingNodeId);
      if (!node) return;
      const curveVal = this.getCurveValueAt(node.strike, node.value);
      const cx = this.xToPx(node.strike);
      const cy = Math.max(y0, Math.min(y1, this.yToPx(curveVal)));
      const pct = ((node.strike - this.state.chain.spot) / this.state.chain.spot) * 100;
      const pctStr = Math.abs(pct) < 0.05 ? "0.0%" : `${pct > 0 ? "+" : ""}${pct.toFixed(1)}%`;

      const textStr = this.state.blocked
        ? `Limit · ${formatInrFull(curveVal)}`
        : `${Math.round(node.strike).toLocaleString("en-IN")} (${pctStr}) · ${formatInrFull(curveVal)}`;
      const bgColor = this.state.blocked ? "#BE123C" : "#0F172A";
      const anchorY = cy < y0 + 54 ? cy + 36 : cy - 28;

      this.appendFloatingPill(layer, cx, anchorY, textStr, bgColor);
      return;
    }

    if (this.draggingCurve && this.state.blocked && this.dragPointerSvg) {
      const px = Math.max(x0 + 60, Math.min(x1 - 60, this.dragPointerSvg.x));
      const py = Math.max(y0 + 36, Math.min(y1 - 20, this.dragPointerSvg.y - 18));
      this.appendFloatingPill(layer, px, py, "Limit · Curve shift blocked", "#BE123C");
    }
  }

  private appendFloatingPill(
    parent: Element,
    centerX: number,
    centerY: number,
    label: string,
    bgFill: string
  ): void {
    const { x0, x1 } = this.plotBounds();
    const pillGroup = el("g", { class: "drag-pill", filter: "url(#pill-shadow)" });
    // Compute deterministic width without forced synchronous getBBox() layout reads during drag
    const pillWidth = Math.max(96, Math.ceil(label.length * 7.6 + 24));
    const pillHeight = 26;
    const clampedCx = Math.max(
      x0 + pillWidth / 2 + 4,
      Math.min(x1 - pillWidth / 2 - 4, centerX)
    );

    const rect = el("rect", {
      x: clampedCx - pillWidth / 2,
      y: centerY - pillHeight / 2,
      width: pillWidth,
      height: pillHeight,
      rx: 6,
      fill: bgFill,
    });
    const text = el("text", {
      x: clampedCx,
      y: centerY + 4.5,
      "text-anchor": "middle",
      class: "drag-pill-text",
    });
    text.textContent = label;
    pillGroup.appendChild(rect);
    pillGroup.appendChild(text);
    parent.appendChild(pillGroup);
  }

  public render(): void {
    if (!this.state) return;
    const activeEl = document.activeElement as Element | null;
    if (activeEl?.getAttribute("data-node-id")) {
      this.focusedNodeId = activeEl.getAttribute("data-node-id");
    }
    const restoreFocusId = this.focusedNodeId;

    const { chain, nodes, fit, blocked } = this.state;
    const sorted = [...nodes].sort((a, b) => a.strike - b.strike);
    const { x0, x1, y0, y1 } = this.plotBounds();
    const [d0, d1] = this.xDomain();
    const [yMin, yMax] = this.yDomain;
    const yZeroPx = Math.max(y0, Math.min(y1, this.yToPx(0)));

    this.isRendering = true;
    try {
      this.svg.setAttribute("viewBox", `0 0 ${this.width} ${this.height}`);
      this.svg.setAttribute("width", String(this.width));
      this.svg.setAttribute("height", String(this.height));
      this.svg.innerHTML = "";

    // Defs: plot clip path, subtle vertical profit/loss gradients, crisp handle/pill shadows
    const defs = el("defs");
    const clipPlot = el("clipPath", { id: "clip-plot" });
    clipPlot.appendChild(el("rect", { x: x0, y: y0, width: x1 - x0, height: y1 - y0 }));
    defs.appendChild(clipPlot);

    const gradProfit = el("linearGradient", {
      id: "grad-profit",
      x1: "0",
      y1: "0",
      x2: "0",
      y2: "1",
    });
    gradProfit.appendChild(
      el("stop", { offset: "0%", "stop-color": "#059669", "stop-opacity": 0.2 })
    );
    gradProfit.appendChild(
      el("stop", { offset: "100%", "stop-color": "#059669", "stop-opacity": 0.03 })
    );
    defs.appendChild(gradProfit);

    const gradLoss = el("linearGradient", {
      id: "grad-loss",
      x1: "0",
      y1: "0",
      x2: "0",
      y2: "1",
    });
    gradLoss.appendChild(
      el("stop", { offset: "0%", "stop-color": "#E11D48", "stop-opacity": 0.03 })
    );
    gradLoss.appendChild(
      el("stop", { offset: "100%", "stop-color": "#E11D48", "stop-opacity": 0.18 })
    );
    defs.appendChild(gradLoss);

    const nodeShadow = el("filter", {
      id: "node-shadow",
      x: "-50%",
      y: "-50%",
      width: "200%",
      height: "200%",
    });
    nodeShadow.appendChild(
      el("feDropShadow", {
        dx: 0,
        dy: 1.5,
        stdDeviation: 2,
        "flood-color": "#0F172A",
        "flood-opacity": 0.18,
      })
    );
    defs.appendChild(nodeShadow);

    const pillShadow = el("filter", {
      id: "pill-shadow",
      x: "-25%",
      y: "-25%",
      width: "150%",
      height: "180%",
    });
    pillShadow.appendChild(
      el("feDropShadow", {
        dx: 0,
        dy: 3,
        stdDeviation: 4,
        "flood-color": "#0F172A",
        "flood-opacity": 0.18,
      })
    );
    defs.appendChild(pillShadow);

    this.svg.appendChild(defs);

    // Crisp plot surface
    this.svg.appendChild(
      el("rect", {
        x: x0,
        y: y0,
        width: x1 - x0,
        height: y1 - y0,
        rx: 4,
        fill: "#FAFCFF",
        stroke: "#E2E8F0",
        "stroke-width": 1,
      })
    );

    // Horizontal Y gridlines & labels
    const yStep = niceStep(yMax - yMin, 5);
    const yStart = Math.ceil(yMin / yStep) * yStep;
    const gridGroup = el("g", { class: "chart-grid" });
    for (let yv = yStart; yv <= yMax + 1e-6; yv += yStep) {
      const py = this.yToPx(yv);
      if (py < y0 - 1 || py > y1 + 1) continue;
      const isZero = Math.abs(yv) < 1e-6;
      gridGroup.appendChild(
        el("line", {
          x1: x0,
          x2: x1,
          y1: py,
          y2: py,
          stroke: isZero ? "#475569" : "#E8EDF4",
          "stroke-width": isZero ? 1.35 : 1,
          "stroke-dasharray": isZero ? "none" : "2 4",
        })
      );
      const label = el("text", {
        x: x0 - 10,
        y: py + 4.5,
        "text-anchor": "end",
        class: isZero ? "axis-label is-zero" : "axis-label",
      });
      label.textContent = isZero ? "₹0" : formatInrCompact(yv);
      gridGroup.appendChild(label);
    }

    // Vertical X gridlines & strike labels centered symmetrically around spot
    const xStep = this.width < 460 ? 1000 : 500;
    const spotStrike = snapToStrike(chain.spot, chain.contract.strike_step);
    const xTicks: number[] = [];
    for (let xv = spotStrike; xv >= d0 - 1e-6; xv -= xStep) {
      xTicks.push(xv);
    }
    for (let xv = spotStrike + xStep; xv <= d1 + 1e-6; xv += xStep) {
      xTicks.push(xv);
    }
    xTicks.sort((a, b) => a - b);

    for (const xv of xTicks) {
      const px = this.xToPx(xv);
      if (px < x0 + 8 || px > x1 - 8) continue;
      gridGroup.appendChild(
        el("line", {
          x1: px,
          x2: px,
          y1: y0,
          y2: y1,
          stroke: "#F1F5F9",
          "stroke-width": 1,
        })
      );
      const tStrike = el("text", {
        x: px,
        y: y1 + 20,
        "text-anchor": "middle",
        class: "axis-label",
      });
      tStrike.textContent = Math.round(xv).toLocaleString("en-IN");
      gridGroup.appendChild(tStrike);

      const pct = ((xv - chain.spot) / chain.spot) * 100;
      const tPct = el("text", {
        x: px,
        y: y1 + 38,
        "text-anchor": "middle",
        class: "axis-sublabel",
      });
      tPct.textContent = Math.abs(pct) < 0.05 ? "0.0%" : `${pct > 0 ? "+" : ""}${pct.toFixed(1)}%`;
      gridGroup.appendChild(tPct);
    }
    this.svg.appendChild(gridGroup);

    // Spot 24,500 reference guide
    const spotPx = this.xToPx(chain.spot);
    if (spotPx >= x0 && spotPx <= x1) {
      const spotGroup = el("g", { class: "spot-guide" });
      spotGroup.appendChild(
        el("line", {
          x1: spotPx,
          x2: spotPx,
          y1: y0,
          y2: y1,
          stroke: "#334155",
          "stroke-width": 1.25,
          "stroke-dasharray": "4 4",
          opacity: 0.45,
        })
      );
      spotGroup.appendChild(
        el("path", {
          d: `M${(spotPx - 4).toFixed(1)},${y0 - 4} L${(spotPx + 4).toFixed(1)},${y0 - 4} L${spotPx.toFixed(1)},${y0 + 1} Z`,
          fill: "#334155",
          opacity: 0.75,
        })
      );
      const spotLabel = el("text", {
        x: spotPx,
        y: y0 - 11,
        "text-anchor": "middle",
        class: "spot-label",
      });
      spotLabel.textContent = `Spot ${Math.round(chain.spot).toLocaleString("en-IN")}`;
      spotGroup.appendChild(spotLabel);
      this.svg.appendChild(spotGroup);
    }

    // Unified exact analytical piecewise-linear expiry payoff curve
    const analyticalPts = this.buildAnalyticalCurve(this.state);

    const nodeScreenCoords = sorted.map((node) => {
      const val = this.getCurveValueAt(node.strike, node.value);
      return {
        node,
        val,
        cx: this.xToPx(node.strike),
        cy: Math.max(y0, Math.min(y1, this.yToPx(val))),
      };
    });

    if (analyticalPts.length >= 2) {
      const screenPts = analyticalPts.map((p) => ({
        x: this.xToPx(p.x),
        y: this.yToPx(p.y),
        val: p.y,
      }));
      const fullLineD = screenPts
        .map((p, i) => `${i === 0 ? "M" : "L"}${p.x.toFixed(2)},${p.y.toFixed(2)}`)
        .join(" ");

      // Split into contiguous >= 0 (profit) and <= 0 (loss) runs at exact ₹0 crossings
      const runs: Array<{ isProfit: boolean; pts: Array<{ x: number; y: number; val: number }> }> = [];
      for (let i = 0; i < screenPts.length - 1; i++) {
        const a = screenPts[i];
        const b = screenPts[i + 1];
        const segIsProfit = a.val + b.val >= -1e-5;
        const lastRun = runs[runs.length - 1];
        if (lastRun && lastRun.isProfit === segIsProfit) {
          lastRun.pts.push(b);
        } else {
          runs.push({ isProfit: segIsProfit, pts: [a, b] });
        }
      }

      const payoffGroup = el("g", { class: "payoff-layer" });

      // Render exact analytical profit/loss area polygons first, then crisp mitered straight strokes
      for (const run of runs) {
        const hasArea = run.pts.some((p) => Math.abs(p.val) > 1e-5);
        if (!hasArea) continue;
        const runLineD = run.pts
          .map((p, i) => `${i === 0 ? "M" : "L"}${p.x.toFixed(2)},${p.y.toFixed(2)}`)
          .join(" ");
        const first = run.pts[0];
        const last = run.pts[run.pts.length - 1];
        const runAreaD = `${runLineD} L${last.x.toFixed(2)},${yZeroPx.toFixed(2)} L${first.x.toFixed(
          2
        )},${yZeroPx.toFixed(2)} Z`;
        payoffGroup.appendChild(
          el("path", {
            d: runAreaD,
            fill: run.isProfit ? "url(#grad-profit)" : "url(#grad-loss)",
            "clip-path": "url(#clip-plot)",
          })
        );
      }

      for (const run of runs) {
        const runLineD = run.pts
          .map((p, i) => `${i === 0 ? "M" : "L"}${p.x.toFixed(2)},${p.y.toFixed(2)}`)
          .join(" ");
        payoffGroup.appendChild(
          el("path", {
            d: runLineD,
            fill: "none",
            stroke: run.isProfit ? "#047857" : "#BE123C",
            "stroke-width": 2.75,
            "stroke-linejoin": "miter",
            "stroke-miterlimit": 4,
            "stroke-linecap": "butt",
            "clip-path": "url(#clip-plot)",
          })
        );
      }

      // Wide invisible curve body hit target for vertical shift drag
      const curveHit = el("path", {
        d: fullLineD,
        fill: "none",
        stroke: "transparent",
        "stroke-width": 20,
        class: "curve-drag-hit",
        "clip-path": "url(#clip-plot)",
      });
      curveHit.addEventListener("pointerdown", (e: PointerEvent) => {
        if (!this.state || e.button !== 0) return;
        e.preventDefault();
        this.refreshSvgRect();
        this.draggingCurve = true;
        this.dragStartClientY = e.clientY;
        this.dragStartYRange = Math.max(this.yDomain[1] - this.yDomain[0], 1);
        this.dragCurveBaseNodes = [...this.state.nodes]
          .sort((a, b) => a.strike - b.strike)
          .map((n) => ({ ...n }));
        this.dragPointerSvg = this.clientToSvg(e.clientX, e.clientY);
        this.lastShiftDelta = 0;
        this.clearHover();
        this.svg.classList.add("is-dragging");
        try {
          this.svg.setPointerCapture(e.pointerId);
        } catch {
          // Ignore pointer capture errors on synthetic events
        }
      });
      payoffGroup.appendChild(curveHit);

      // Break-even markers on ₹0 placed in the open quadrant clear of curve slope & nodes
      if (fit?.analysis?.break_evens) {
        const beInWindow = fit.analysis.break_evens.filter((be) => be >= d0 && be <= d1);
        const placedBoxes: Array<{ x0: number; x1: number; y: number }> = [];

        for (const be of beInWindow) {
          const bx = this.xToPx(be);
          const eps = Math.max((d1 - d0) * 0.01, 1);
          const valRight = this.getCurveValueAt(be + eps, 0);
          const rising = valRight >= 0;
          const labelText = `BE ${Math.round(be).toLocaleString("en-IN")}`;
          const labelW = labelText.length * 7.4;

          // Rising slope leaves bottom-right & top-left open; falling leaves top-right & bottom-left open
          const candidates: Array<{ x: number; y: number; anchor: "start" | "end" }> = rising
            ? [
                { x: bx + 8, y: Math.min(y1 - 10, yZeroPx + 20), anchor: "start" },
                { x: bx - 8, y: Math.max(y0 + 18, yZeroPx - 12), anchor: "end" },
                { x: bx + 8, y: Math.max(y0 + 18, yZeroPx - 12), anchor: "start" },
              ]
            : [
                { x: bx + 8, y: Math.max(y0 + 18, yZeroPx - 12), anchor: "start" },
                { x: bx - 8, y: Math.min(y1 - 10, yZeroPx + 20), anchor: "end" },
                { x: bx - 8, y: Math.max(y0 + 18, yZeroPx - 12), anchor: "end" },
              ];

          const fits = (c: { x: number; y: number; anchor: "start" | "end" }) => {
            const left = c.anchor === "start" ? c.x : c.x - labelW;
            const right = c.anchor === "start" ? c.x + labelW : c.x;
            if (left < x0 + 4 || right > x1 - 4) return false;
            for (const nc of nodeScreenCoords) {
              if (nc.cx >= left - 14 && nc.cx <= right + 14 && Math.abs(nc.cy - c.y) < 18) {
                return false;
              }
            }
            for (const prev of placedBoxes) {
              if (right >= prev.x0 - 6 && left <= prev.x1 + 6 && Math.abs(prev.y - c.y) < 16) {
                return false;
              }
            }
            return true;
          };

          const chosen = candidates.find(fits) ?? candidates[0];
          const chosenLeft = chosen.anchor === "start" ? chosen.x : chosen.x - labelW;
          const chosenRight = chosen.anchor === "start" ? chosen.x + labelW : chosen.x;
          const clampedX =
            chosen.anchor === "start"
              ? Math.max(x0 + 4, Math.min(x1 - labelW - 4, chosen.x))
              : Math.max(x0 + labelW + 4, Math.min(x1 - 4, chosen.x));
          placedBoxes.push({ x0: chosenLeft, x1: chosenRight, y: chosen.y });

          payoffGroup.appendChild(
            el("circle", {
              cx: bx,
              cy: yZeroPx,
              r: 4,
              fill: "#0F172A",
              stroke: "#FFFFFF",
              "stroke-width": 1.75,
            })
          );
          const beLabel = el("text", {
            x: clampedX,
            y: chosen.y,
            "text-anchor": chosen.anchor,
            class: "be-label",
          });
          beLabel.textContent = labelText;
          payoffGroup.appendChild(beLabel);
        }
      }

      this.svg.appendChild(payoffGroup);
    }

    // Hover crosshair layer sits beneath draggable nodes so handles stay crisp on top
    this.svg.appendChild(el("g", { id: "hover-layer", "pointer-events": "none" }));

    // Ghost tether layer (populated during blocked node drag)
    this.svg.appendChild(el("g", { id: "ghost-layer", "pointer-events": "none" }));

    // Tactile draggable control nodes seated directly on the payoff curve
    const nodesGroup = el("g", { class: "nodes-layer" });
    const roundedYMin = Math.round(yMin);
    const roundedYMax = Math.round(yMax);

    nodeScreenCoords.forEach(({ node, val, cx, cy }, idx) => {
      const isDragged = this.draggingNodeId === node.id;
      const isNodeBlocked = isDragged && blocked;
      const isBoundary = idx === 0 || idx === nodeScreenCoords.length - 1;
      const strikeRounded = Math.round(node.strike);
      const valRounded = Math.round(val);

      const g = el("g", {
        class: `node-handle${node.isSpotAnchor ? " is-spot" : ""}${isDragged ? " is-active" : ""}${
          isNodeBlocked ? " is-blocked" : ""
        }`,
        tabindex: 0,
        role: "slider",
        "aria-label": `${
          node.isSpotAnchor ? "Spot anchor node" : "Payoff node"
        } at strike ${strikeRounded.toLocaleString("en-IN")}`,
        "aria-valuemin": roundedYMin,
        "aria-valuemax": roundedYMax,
        "aria-valuenow": valRounded,
        "aria-valuetext": `Strike ${strikeRounded.toLocaleString("en-IN")}, expiry P&L ${formatInrFull(
          val
        )}`,
        "data-node-id": node.id,
        "data-strike": strikeRounded,
      });

      // Generous invisible touch & pointer hit target
      g.appendChild(
        el("circle", {
          cx,
          cy,
          r: 18,
          fill: "transparent",
          class: "node-hit",
        })
      );

      // Interactive aura ring
      const auraR = isNodeBlocked ? 17 : isDragged ? 16 : node.isSpotAnchor ? 12.5 : 14;
      const auraFill = isNodeBlocked
        ? "#BE123C"
        : isDragged
          ? "#1D4ED8"
          : node.isSpotAnchor
            ? "#0F172A"
            : "#1D4ED8";
      const auraOpacity = isNodeBlocked
        ? 0.16
        : isDragged
          ? 0.18
          : node.isSpotAnchor
            ? 0.08
            : 0;
      g.appendChild(
        el("circle", {
          cx,
          cy,
          r: auraR,
          fill: auraFill,
          opacity: auraOpacity,
          class: "node-aura",
        })
      );

      // Crisp resistance ring when blocked at an unachievable boundary
      if (isNodeBlocked) {
        g.appendChild(
          el("circle", {
            cx,
            cy,
            r: 13.5,
            fill: "none",
            stroke: "#BE123C",
            "stroke-width": 1.5,
            "stroke-dasharray": "3 2",
            opacity: 0.85,
          })
        );
      }

      // Precision white collar with subtle shadow lifting cleanly off the curve
      const collarR = isDragged ? 9.5 : node.isSpotAnchor ? 9 : 8.5;
      const collarStroke = isNodeBlocked
        ? "#BE123C"
        : isDragged
          ? "#1D4ED8"
          : node.isSpotAnchor
            ? "#0F172A"
            : "#CBD5E1";
      g.appendChild(
        el("circle", {
          cx,
          cy,
          r: collarR,
          fill: "#FFFFFF",
          stroke: collarStroke,
          "stroke-width": isDragged || node.isSpotAnchor ? 1.5 : 1.15,
          filter: "url(#node-shadow)",
          class: "node-collar",
        })
      );

      // Semantic dark/cobalt/crimson handle core
      const coreR = isDragged ? 6 : 5.3;
      const coreFill = isNodeBlocked ? "#BE123C" : isDragged ? "#1D4ED8" : "#0F172A";
      g.appendChild(
        el("circle", {
          cx,
          cy,
          r: coreR,
          fill: coreFill,
          class: "node-core",
        })
      );

      // Tactile micro horizontal grip ticks signaling direct manipulation
      const tickHalf = 2.3;
      const tickOffset = 1.6;
      g.appendChild(
        el("line", {
          x1: cx - tickHalf,
          x2: cx + tickHalf,
          y1: cy - tickOffset,
          y2: cy - tickOffset,
          stroke: "#FFFFFF",
          "stroke-width": 1.25,
          "stroke-linecap": "round",
          opacity: 0.92,
          "pointer-events": "none",
        })
      );
      g.appendChild(
        el("line", {
          x1: cx - tickHalf,
          x2: cx + tickHalf,
          y1: cy + tickOffset,
          y2: cy + tickOffset,
          stroke: "#FFFFFF",
          "stroke-width": 1.25,
          "stroke-linecap": "round",
          opacity: 0.92,
          "pointer-events": "none",
        })
      );

      g.addEventListener("pointerdown", (e: PointerEvent) => {
        if (!this.state || e.button !== 0) return;
        e.preventDefault();
        e.stopPropagation();
        this.refreshSvgRect();
        this.draggingNodeId = node.id;
        this.dragNodeBaseNodes = [...this.state.nodes]
          .sort((a, b) => a.strike - b.strike)
          .map((n) => ({ ...n }));
        this.dragPointerSvg = this.clientToSvg(e.clientX, e.clientY);
        this.lastAttemptKey = null;
        this.clearHover();
        this.svg.classList.add("is-dragging");
        this.render();
        try {
          this.svg.setPointerCapture(e.pointerId);
        } catch {
          // Ignore pointer capture errors on synthetic events
        }
      });

      g.addEventListener("focus", () => {
        this.focusedNodeId = node.id;
      });
      g.addEventListener("blur", () => {
        if (!this.isRendering && this.focusedNodeId === node.id) {
          this.focusedNodeId = null;
        }
      });

      g.addEventListener("keydown", (e: KeyboardEvent) => {
        if (!this.state) return;
        const stepY = e.shiftKey ? 10000 : 4000;
        const strikeStep = this.state.chain.contract.strike_step;
        let nextY = val;
        let nextStrike = node.strike;
        let handled = true;

        if (e.key === "ArrowUp") nextY = Math.round((val + stepY) / 250) * 250;
        else if (e.key === "ArrowDown") nextY = Math.round((val - stepY) / 250) * 250;
        else if (e.key === "ArrowLeft" && !isBoundary && !node.isSpotAnchor) {
          nextStrike = Math.max(
            nodeScreenCoords[idx - 1].node.strike + strikeStep,
            node.strike - strikeStep
          );
        } else if (e.key === "ArrowRight" && !isBoundary && !node.isSpotAnchor) {
          nextStrike = Math.min(
            nodeScreenCoords[idx + 1].node.strike - strikeStep,
            node.strike + strikeStep
          );
        } else {
          handled = false;
        }

        if (handled) {
          e.preventDefault();
          this.focusedNodeId = node.id;
          this.callbacks.onNodeMove(node.id, nextStrike, nextY, false);
        }
      });

      nodesGroup.appendChild(g);
    });
    this.svg.appendChild(nodesGroup);

    // Floating drag pill layer above nodes
    this.svg.appendChild(el("g", { id: "drag-pill-layer", "pointer-events": "none" }));

    // Populate ghost tether & floating drag pill when actively dragging
    this.renderGhostLayer();
    this.renderDragPillLayer();
    } finally {
      this.isRendering = false;
    }

    // Restore keyboard focus cleanly after re-render
    if (restoreFocusId && !this.draggingNodeId) {
      const target = this.svg.querySelector<SVGGElement>(
        `[data-node-id="${restoreFocusId}"]`
      );
      if (target && document.activeElement !== target) {
        this.focusedNodeId = restoreFocusId;
        target.focus({ preventScroll: true });
      }
    }
  }
}
