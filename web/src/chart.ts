import type { ControlNode, FitResponse, OptionChain } from "./engine/types";
import { snapToStrike } from "./presets";

export interface ChartState {
  chain: OptionChain;
  nodes: ControlNode[];
  fit: FitResponse | null;
  mode: "net_pnl" | "gross_payoff";
}

export interface ChartCallbacks {
  onNodesChange: (nodes: ControlNode[], isDragging: boolean) => void;
  onAddNode: (strike: number, value: number) => void;
  onDeleteNode: (nodeId: string) => void;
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
  const sign = val < 0 ? "-" : val > 0 ? "+" : "";
  return `${sign}₹${Math.round(Math.abs(val)).toLocaleString("en-IN")}`;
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
  private height = 430;
  private pad = { top: 34, right: 26, bottom: 52, left: 70 };

  private yDomain: [number, number] = [-25_000, 25_000];
  private draggingNodeId: string | null = null;
  private draggingCurve = false;
  private dragStartClientY = 0;
  private dragStartValues: Map<string, number> = new Map();
  private hoverSpot: number | null = null;
  private resizeObserver: ResizeObserver;

  constructor(container: HTMLElement, callbacks: ChartCallbacks) {
    this.container = container;
    this.callbacks = callbacks;
    this.container.classList.add("chart-host");

    this.svg = el("svg", {
      class: "payoff-svg",
      role: "img",
      "aria-label": "Interactive NIFTY 50 expiry payoff chart",
    });
    this.container.appendChild(this.svg);

    this.tooltip = document.createElement("div");
    this.tooltip.className = "chart-tooltip";
    this.tooltip.hidden = true;
    this.container.appendChild(this.tooltip);

    this.bindPointerEvents();
    this.resizeObserver = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.floor(entry.contentRect.width);
        if (w > 120) {
          this.width = w;
          this.height = w < 520 ? 340 : 430;
          this.pad.left = w < 520 ? 58 : 70;
          this.pad.right = w < 520 ? 16 : 26;
          this.render();
        }
      }
    });
    this.resizeObserver.observe(this.container);
  }

  public destroy(): void {
    this.resizeObserver.disconnect();
  }

  public resetYDomain(state: ChartState): void {
    const vals: number[] = [0, ...state.nodes.map((n) => n.value)];
    if (state.fit?.fitted_values) vals.push(...state.fit.fitted_values);
    const minV = Math.min(...vals);
    const maxV = Math.max(...vals);
    const span = Math.max(maxV - minV, 16_000);
    const margin = Math.max(span * 0.25, 4_000);
    const lo = Math.min(minV - margin, -8_000);
    const hi = Math.max(maxV + margin, 8_000);
    const step = niceStep(hi - lo, 6);
    this.yDomain = [Math.floor(lo / step) * step, Math.ceil(hi / step) * step];
  }

  public update(state: ChartState, autoScaleY = false): void {
    this.state = state;
    if (autoScaleY && !this.draggingNodeId && !this.draggingCurve) {
      this.resetYDomain(state);
    } else if (!this.draggingNodeId && !this.draggingCurve) {
      // Gently expand if fitted curve or nodes escape current bounds
      const vals = [...state.nodes.map((n) => n.value), ...(state.fit?.fitted_values ?? [])];
      const minV = Math.min(...vals, 0);
      const maxV = Math.max(...vals, 0);
      if (minV < this.yDomain[0] * 0.96 || maxV > this.yDomain[1] * 0.96) {
        this.resetYDomain(state);
      }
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

  private pxToY(py: number): number {
    const [yMin, yMax] = this.yDomain;
    const { y0, y1 } = this.plotBounds();
    const clamped = Math.max(y0, Math.min(y1, py));
    const t = (y1 - clamped) / Math.max(y1 - y0, 1);
    return yMin + t * (yMax - yMin);
  }

  private clientToSvg(clientX: number, clientY: number): { x: number; y: number } {
    const rect = this.svg.getBoundingClientRect();
    return {
      x: clientX - rect.left,
      y: clientY - rect.top,
    };
  }

  private bindPointerEvents(): void {
    this.svg.addEventListener("pointermove", (e: PointerEvent) => {
      if (!this.state) return;
      const pt = this.clientToSvg(e.clientX, e.clientY);

      if (this.draggingNodeId) {
        const sorted = [...this.state.nodes].sort((a, b) => a.strike - b.strike);
        const idx = sorted.findIndex((n) => n.id === this.draggingNodeId);
        if (idx < 0) return;

        const targetNode = sorted[idx];
        const step = this.state.chain.contract.strike_step;
        const rawY = this.pxToY(pt.y);
        // Round to ₹250 increments for crisp control (or ₹50 if holding Shift)
        const snapY = e.shiftKey ? 50 : 250;
        const nextY = Math.round(rawY / snapY) * snapY;

        let nextStrike = targetNode.strike;
        const isBoundary = idx === 0 || idx === sorted.length - 1;
        if (!isBoundary && !targetNode.isSpotAnchor) {
          const minS = sorted[idx - 1].strike + step;
          const maxS = sorted[idx + 1].strike - step;
          if (minS <= maxS) {
            const rawX = snapToStrike(this.pxToX(pt.x), step);
            nextStrike = Math.max(minS, Math.min(maxS, rawX));
          }
        }

        const updated = sorted.map((n) =>
          n.id === this.draggingNodeId ? { ...n, strike: nextStrike, value: nextY } : n
        );
        this.hoverSpot = null;
        this.tooltip.hidden = true;
        this.callbacks.onNodesChange(updated, true);
        return;
      }

      if (this.draggingCurve) {
        const { y0, y1 } = this.plotBounds();
        const [yMin, yMax] = this.yDomain;
        const dyPx = this.dragStartClientY - e.clientY;
        const dyVal = (dyPx / Math.max(y1 - y0, 1)) * (yMax - yMin);
        const snappedDy = Math.round(dyVal / 250) * 250;
        const updated = this.state.nodes.map((n) => ({
          ...n,
          value: (this.dragStartValues.get(n.id) ?? n.value) + snappedDy,
        }));
        this.hoverSpot = null;
        this.tooltip.hidden = true;
        this.callbacks.onNodesChange(updated, true);
        return;
      }

      // Hover crosshair inspection
      const { x0, x1, y0, y1 } = this.plotBounds();
      if (pt.x >= x0 && pt.x <= x1 && pt.y >= y0 && pt.y <= y1) {
        this.hoverSpot = this.pxToX(pt.x);
        this.renderHover(pt.x, pt.y);
      } else {
        this.clearHover();
      }
    });

    const endDrag = () => {
      if (!this.state) return;
      if (this.draggingNodeId || this.draggingCurve) {
        this.draggingNodeId = null;
        this.draggingCurve = false;
        this.svg.classList.remove("is-dragging");
        this.callbacks.onNodesChange([...this.state.nodes], false);
      }
    };

    window.addEventListener("pointerup", endDrag);
    window.addEventListener("pointercancel", endDrag);
    this.svg.addEventListener("pointerleave", () => {
      if (!this.draggingNodeId && !this.draggingCurve) {
        this.clearHover();
      }
    });

    this.svg.addEventListener("dblclick", (e: MouseEvent) => {
      if (!this.state) return;
      const pt = this.clientToSvg(e.clientX, e.clientY);
      const { x0, x1, y0, y1 } = this.plotBounds();
      if (pt.x < x0 || pt.x > x1 || pt.y < y0 || pt.y > y1) return;
      const step = this.state.chain.contract.strike_step;
      const strike = snapToStrike(this.pxToX(pt.x), step);
      const val = Math.round(this.pxToY(pt.y) / 250) * 250;
      this.callbacks.onAddNode(strike, val);
    });
  }

  private clearHover(): void {
    this.hoverSpot = null;
    this.tooltip.hidden = true;
    const prev = this.svg.querySelector("#hover-layer");
    if (prev) prev.innerHTML = "";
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

  private renderHover(px: number, py: number): void {
    if (!this.state || this.hoverSpot === null) return;
    const layer = this.svg.querySelector("#hover-layer");
    if (!layer) return;
    layer.innerHTML = "";

    const { y0, y1 } = this.plotBounds();
    const s = this.hoverSpot;
    const sorted = [...this.state.nodes].sort((a, b) => a.strike - b.strike);
    const targetVal = this.samplePiecewise(
      sorted.map((n) => n.strike),
      sorted.map((n) => n.value),
      s
    );
    const fit = this.state.fit;
    const hasFit = Boolean(fit?.fitted_values && fit.spot_grid.length > 0);
    const fitVal = hasFit
      ? this.samplePiecewise(fit!.spot_grid, fit!.fitted_values!, s)
      : null;

    const xPx = this.xToPx(s);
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
        cy: this.yToPx(targetVal),
        r: 4,
        fill: "#1D4ED8",
        stroke: "#FFFFFF",
        "stroke-width": 1.5,
      })
    );
    if (fitVal !== null) {
      layer.appendChild(
        el("circle", {
          cx: xPx,
          cy: this.yToPx(fitVal),
          r: 4.5,
          fill: fitVal >= 0 ? "#047857" : "#BE123C",
          stroke: "#FFFFFF",
          "stroke-width": 1.5,
        })
      );
    }

    const pct = ((s - this.state.chain.spot) / this.state.chain.spot) * 100;
    const pctStr = `${pct >= 0 ? "+" : ""}${pct.toFixed(1)}%`;
    const gap = fitVal !== null ? fitVal - targetVal : null;

    this.tooltip.innerHTML = `
      <div class="tt-head">NIFTY ${Math.round(s).toLocaleString("en-IN")} <span>(${pctStr})</span></div>
      <div class="tt-row"><span class="tt-label"><span class="tt-dot target"></span>Target</span><strong>${formatInrFull(targetVal)}</strong></div>
      ${
        fitVal !== null
          ? `<div class="tt-row"><span class="tt-label"><span class="tt-dot ${
              fitVal >= 0 ? "profit" : "loss"
            }"></span>Achievable</span><strong class="${
              fitVal >= 0 ? "is-profit" : "is-loss"
            }">${formatInrFull(fitVal)}</strong></div>
            <div class="tt-row tt-gap"><span>Gap</span><strong>${formatInrFull(gap!)}</strong></div>`
          : ""
      }
    `;
    this.tooltip.hidden = false;
    const flipLeft = px > this.width * 0.64;
    const left = flipLeft ? Math.max(10, px - 188) : Math.min(this.width - 185, px + 14);
    const top = Math.max(12, Math.min(this.height - 110, py - 24));
    this.tooltip.style.transform = `translate(${Math.round(left)}px, ${Math.round(top)}px)`;
  }

  public render(): void {
    if (!this.state) return;
    const { chain, nodes, fit } = this.state;
    const sorted = [...nodes].sort((a, b) => a.strike - b.strike);
    const { x0, x1, y0, y1 } = this.plotBounds();
    const [d0, d1] = this.xDomain();
    const [yMin, yMax] = this.yDomain;
    const yZeroPx = Math.max(y0, Math.min(y1, this.yToPx(0)));

    this.svg.setAttribute("viewBox", `0 0 ${this.width} ${this.height}`);
    this.svg.setAttribute("width", String(this.width));
    this.svg.setAttribute("height", String(this.height));
    this.svg.innerHTML = "";

    // Clip paths for profit (above ₹0) and loss (below ₹0)
    const defs = el("defs");
    const clipPlot = el("clipPath", { id: "clip-plot" });
    clipPlot.appendChild(el("rect", { x: x0, y: y0, width: x1 - x0, height: y1 - y0 }));
    defs.appendChild(clipPlot);

    const clipProfit = el("clipPath", { id: "clip-profit" });
    clipProfit.appendChild(
      el("rect", { x: x0, y: y0, width: x1 - x0, height: Math.max(0, yZeroPx - y0) })
    );
    defs.appendChild(clipProfit);

    const clipLoss = el("clipPath", { id: "clip-loss" });
    clipLoss.appendChild(
      el("rect", { x: x0, y: yZeroPx, width: x1 - x0, height: Math.max(0, y1 - yZeroPx) })
    );
    defs.appendChild(clipLoss);
    this.svg.appendChild(defs);

    // Subtle plot background
    this.svg.appendChild(
      el("rect", {
        x: x0,
        y: y0,
        width: x1 - x0,
        height: y1 - y0,
        fill: "#FAFBFC",
        stroke: "#E2E6ED",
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
          stroke: isZero ? "#64748B" : "#E6EAF0",
          "stroke-width": isZero ? 1.4 : 1,
          "stroke-dasharray": isZero ? "none" : "2 4",
        })
      );
      const label = el("text", {
        x: x0 - 10,
        y: py + 4,
        "text-anchor": "end",
        class: isZero ? "axis-label is-zero" : "axis-label",
      });
      label.textContent = isZero ? "₹0" : formatInrCompact(yv);
      gridGroup.appendChild(label);
    }

    // Vertical X gridlines & strike labels
    const targetXCount = this.width < 520 ? 4 : 6;
    const rawXStep = niceStep(d1 - d0, targetXCount);
    const xStep = Math.max(chain.contract.strike_step, Math.round(rawXStep / chain.contract.strike_step) * chain.contract.strike_step);
    const xStart = Math.ceil(d0 / xStep) * xStep;
    for (let xv = xStart; xv <= d1 + 1e-6; xv += xStep) {
      const px = this.xToPx(xv);
      gridGroup.appendChild(
        el("line", {
          x1: px,
          x2: px,
          y1: y0,
          y2: y1,
          stroke: "#EDF0F5",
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
        y: y1 + 36,
        "text-anchor": "middle",
        class: "axis-sublabel",
      });
      tPct.textContent = `${pct >= 0 ? "+" : ""}${pct.toFixed(1)}%`;
      gridGroup.appendChild(tPct);
    }
    this.svg.appendChild(gridGroup);

    // Current spot reference line
    const spotPx = this.xToPx(chain.spot);
    if (spotPx >= x0 && spotPx <= x1) {
      const spotGroup = el("g", { class: "spot-guide" });
      spotGroup.appendChild(
        el("line", {
          x1: spotPx,
          x2: spotPx,
          y1: y0,
          y2: y1,
          stroke: "#0F172A",
          "stroke-width": 1.25,
          "stroke-dasharray": "5 4",
          opacity: 0.45,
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

    // Achievable (fitted) curve with split profit/loss shading & stroke
    if (fit?.fitted_values && fit.spot_grid.length >= 2) {
      const pts = fit.spot_grid.map((s, i) => [this.xToPx(s), this.yToPx(fit.fitted_values![i])]);
      const lineD = pts
        .map(([px, py], i) => `${i === 0 ? "M" : "L"}${px.toFixed(1)},${py.toFixed(1)}`)
        .join(" ");
      const areaD = `${lineD} L${pts[pts.length - 1][0].toFixed(1)},${yZeroPx.toFixed(
        1
      )} L${pts[0][0].toFixed(1)},${yZeroPx.toFixed(1)} Z`;

      const fitGroup = el("g", { class: "achievable-layer" });
      fitGroup.appendChild(
        el("path", {
          d: areaD,
          fill: "#047857",
          opacity: 0.11,
          "clip-path": "url(#clip-profit)",
        })
      );
      fitGroup.appendChild(
        el("path", {
          d: areaD,
          fill: "#BE123C",
          opacity: 0.1,
          "clip-path": "url(#clip-loss)",
        })
      );
      fitGroup.appendChild(
        el("path", {
          d: lineD,
          fill: "none",
          stroke: "#047857",
          "stroke-width": 2.75,
          "stroke-linejoin": "round",
          "stroke-linecap": "round",
          "clip-path": "url(#clip-profit)",
        })
      );
      fitGroup.appendChild(
        el("path", {
          d: lineD,
          fill: "none",
          stroke: "#BE123C",
          "stroke-width": 2.75,
          "stroke-linejoin": "round",
          "stroke-linecap": "round",
          "clip-path": "url(#clip-loss)",
        })
      );

      // Active leg strike kink dots on achievable curve
      if (fit.analysis?.kinks) {
        for (const k of fit.analysis.kinks) {
          if (k.strike < d0 || k.strike > d1) continue;
          const kVal = this.state.mode === "net_pnl" ? k.net_pnl : k.gross_payoff;
          const kx = this.xToPx(k.strike);
          const ky = this.yToPx(kVal);
          if (ky < y0 || ky > y1) continue;
          fitGroup.appendChild(
            el("circle", {
              cx: kx,
              cy: ky,
              r: 3.5,
              fill: kVal >= 0 ? "#047857" : "#BE123C",
              stroke: "#FFFFFF",
              "stroke-width": 1.25,
            })
          );
        }
      }

      // Break-even markers on ₹0 line (placed cleanly away from the curve slope with white halo)
      if (fit.analysis?.break_evens && this.state.mode === "net_pnl") {
        const beInWindow = fit.analysis.break_evens.filter((be) => be >= d0 && be <= d1);
        for (const be of beInWindow) {
          const bx = this.xToPx(be);
          const eps = Math.max((d1 - d0) * 0.01, 1);
          const valRight = this.samplePiecewise(fit.spot_grid, fit.fitted_values!, be + eps);
          // If curve rises into profit on the right, place BE label below ₹0; otherwise above
          const labelY = valRight >= 0 ? Math.min(y1 - 8, yZeroPx + 20) : Math.max(y0 + 16, yZeroPx - 12);
          const clampedX = Math.max(x0 + 38, Math.min(x1 - 38, bx));

          fitGroup.appendChild(
            el("circle", {
              cx: bx,
              cy: yZeroPx,
              r: 4,
              fill: "#0F172A",
              stroke: "#FFFFFF",
              "stroke-width": 1.5,
            })
          );
          const beLabel = el("text", {
            x: clampedX,
            y: labelY,
            "text-anchor": "middle",
            class: "be-label",
          });
          beLabel.textContent = `BE ${Math.round(be).toLocaleString("en-IN")}`;
          fitGroup.appendChild(beLabel);
        }
      }

      this.svg.appendChild(fitGroup);
    }

    // Target curve line (dashed cobalt + wide invisible vertical-shift drag hit area)
    const targetPts = sorted.map((n) => [this.xToPx(n.strike), this.yToPx(n.value)]);
    const targetD = targetPts
      .map(([px, py], i) => `${i === 0 ? "M" : "L"}${px.toFixed(1)},${py.toFixed(1)}`)
      .join(" ");

    const targetGroup = el("g", { class: "target-layer" });
    const curveHit = el("path", {
      d: targetD,
      fill: "none",
      stroke: "transparent",
      "stroke-width": 18,
      class: "curve-drag-hit",
      "clip-path": "url(#clip-plot)",
    });
    curveHit.addEventListener("pointerdown", (e: PointerEvent) => {
      e.preventDefault();
      this.draggingCurve = true;
      this.dragStartClientY = e.clientY;
      this.dragStartValues = new Map(sorted.map((n) => [n.id, n.value]));
      this.svg.classList.add("is-dragging");
      try {
        (e.target as Element).setPointerCapture(e.pointerId);
      } catch {
        // Ignore capture errors on synthetic pointer events
      }
    });
    targetGroup.appendChild(curveHit);

    targetGroup.appendChild(
      el("path", {
        d: targetD,
        fill: "none",
        stroke: "#1D4ED8",
        "stroke-width": 2.25,
        "stroke-dasharray": "6 4",
        "stroke-linejoin": "round",
        "pointer-events": "none",
        "clip-path": "url(#clip-plot)",
      })
    );
    this.svg.appendChild(targetGroup);

    // Draggable control nodes on both sides of spot
    const nodesGroup = el("g", { class: "nodes-layer" });
    sorted.forEach((node, idx) => {
      const cx = this.xToPx(node.strike);
      const cy = this.yToPx(node.value);
      const isDragged = this.draggingNodeId === node.id;
      const isBoundary = idx === 0 || idx === sorted.length - 1;

      const g = el("g", {
        class: `node-handle${node.isSpotAnchor ? " is-spot" : ""}${isDragged ? " is-active" : ""}`,
        tabindex: 0,
        role: "slider",
        "aria-label": `Target node at strike ${node.strike}, payoff ${formatInrFull(node.value)}`,
        "aria-valuenow": Math.round(node.value),
        "data-node-id": node.id,
      });

      // Invisible touch-friendly target
      g.appendChild(
        el("circle", {
          cx,
          cy,
          r: 18,
          fill: "transparent",
          class: "node-hit",
        })
      );

      if (isDragged || node.isSpotAnchor) {
        g.appendChild(
          el("circle", {
            cx,
            cy,
            r: isDragged ? 12 : 10,
            fill: "#1D4ED8",
            opacity: isDragged ? 0.2 : 0.12,
          })
        );
      }

      g.appendChild(
        el("circle", {
          cx,
          cy,
          r: isDragged ? 7.5 : node.isSpotAnchor ? 7 : 6,
          fill: isDragged ? "#1D4ED8" : "#FFFFFF",
          stroke: "#1D4ED8",
          "stroke-width": 2.5,
          class: "node-dot",
        })
      );

      if (isDragged) {
        const tagY = cy < y0 + 44 ? cy + 28 : cy - 16;
        const pct = ((node.strike - chain.spot) / chain.spot) * 100;
        const pillText = `${Math.round(node.strike).toLocaleString("en-IN")} (${
          pct >= 0 ? "+" : ""
        }${pct.toFixed(1)}%) · ${formatInrFull(node.value)}`;
        const txt = el("text", {
          x: Math.max(x0 + 75, Math.min(x1 - 75, cx)),
          y: tagY,
          "text-anchor": "middle",
          class: "drag-readout",
        });
        txt.textContent = pillText;
        g.appendChild(txt);
      }

      g.addEventListener("pointerdown", (e: PointerEvent) => {
        e.preventDefault();
        e.stopPropagation();
        this.draggingNodeId = node.id;
        this.svg.classList.add("is-dragging");
        this.render();
        try {
          g.setPointerCapture(e.pointerId);
        } catch {
          // Ignore capture errors
        }
      });

      g.addEventListener("keydown", (e: KeyboardEvent) => {
        if (!this.state) return;
        const stepY = e.shiftKey ? 5000 : 1000;
        const strikeStep = this.state.chain.contract.strike_step;
        let nextY = node.value;
        let nextStrike = node.strike;
        let handled = true;

        if (e.key === "ArrowUp") nextY += stepY;
        else if (e.key === "ArrowDown") nextY -= stepY;
        else if (e.key === "ArrowLeft" && !isBoundary && !node.isSpotAnchor) {
          nextStrike = Math.max(sorted[idx - 1].strike + strikeStep, node.strike - strikeStep);
        } else if (e.key === "ArrowRight" && !isBoundary && !node.isSpotAnchor) {
          nextStrike = Math.min(sorted[idx + 1].strike - strikeStep, node.strike + strikeStep);
        } else if ((e.key === "Delete" || e.key === "Backspace") && !isBoundary && !node.isSpotAnchor && sorted.length > 3) {
          e.preventDefault();
          this.callbacks.onDeleteNode(node.id);
          return;
        } else {
          handled = false;
        }

        if (handled) {
          e.preventDefault();
          const updated = sorted.map((n) =>
            n.id === node.id ? { ...n, strike: nextStrike, value: nextY } : n
          );
          this.callbacks.onNodesChange(updated, false);
        }
      });

      nodesGroup.appendChild(g);
    });
    this.svg.appendChild(nodesGroup);

    // Hover crosshair layer
    this.svg.appendChild(el("g", { id: "hover-layer", "pointer-events": "none" }));
  }
}
