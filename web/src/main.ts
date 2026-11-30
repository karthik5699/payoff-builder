import "./styles.css";
import { PayoffChart } from "./chart";
import { DEFAULT_APP_CONFIG, generateSyntheticChain } from "./engine/chain";
import { fitFastPreview } from "./engine/milp";
import type { WorkerRequest, WorkerResponse } from "./engine/solver.worker";
import type {
  ContractConfig,
  ControlNode,
  DrawMode,
  FitRequest,
  FitResponse,
  OptionChain,
} from "./engine/types";
import {
  PRESETS,
  type PresetId,
  buildEvaluationGrid,
  buildPresetNodes,
  interpolateNodes,
} from "./presets";

interface AppState {
  contract: ContractConfig;
  chain: OptionChain;
  windowPct: number;
  preset: PresetId;
  nodes: ControlNode[];
  mode: DrawMode;
  maxLegs: number;
  allowShortOptions: boolean;
  allowLinearLeg: boolean;
  maxNetDebit: number | null;
  maxLoss: number | null;
  forbidUnlimitedLoss: boolean;
  fit: FitResponse | null;
  isSolving: boolean;
  pythonApiAvailable: boolean;
}

function formatInr(val: number | "infinity" | "-infinity" | null | undefined, signed = false): string {
  if (val === null || val === undefined) return "None";
  if (val === "infinity" || val === Number.POSITIVE_INFINITY) return "Unlimited";
  if (val === "-infinity" || val === Number.NEGATIVE_INFINITY) return "Unlimited";
  const sign = val < 0 ? "-" : signed && val > 0 ? "+" : "";
  return `${sign}₹${Math.round(Math.abs(val)).toLocaleString("en-IN")}`;
}

function formatNum(val: number, decimals = 2): string {
  return val.toLocaleString("en-IN", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
}

class PayoffBuilderApp {
  private root: HTMLElement;
  private state: AppState;
  private chart!: PayoffChart;
  private worker: Worker | null = null;
  private nextJobId = 1;
  private activeJobId = 0;
  private settleTimer: number | null = null;

  constructor(root: HTMLElement) {
    this.root = root;
    const contract: ContractConfig = { ...DEFAULT_APP_CONFIG.contract };
    const chain = generateSyntheticChain(contract);
    const windowPct = DEFAULT_APP_CONFIG.proposed_defaults.window_pct_around_spot; // 0.05 (+-5%)
    const preset: PresetId = "bull_spread";
    const nodes = buildPresetNodes(chain, windowPct, preset);

    this.state = {
      contract,
      chain,
      windowPct,
      preset,
      nodes,
      mode: DEFAULT_APP_CONFIG.proposed_defaults.draw_mode,
      maxLegs: 4,
      allowShortOptions: true,
      allowLinearLeg: false,
      maxNetDebit: null,
      maxLoss: null,
      forbidUnlimitedLoss: false,
      fit: null,
      isSolving: false,
      pythonApiAvailable: false,
    };

    this.initWorker();
    this.renderShell();
    this.chart = new PayoffChart(
      this.root.querySelector<HTMLElement>("#chart-mount")!,
      {
        onNodesChange: (updated, isDragging) => this.handleNodesChange(updated, isDragging),
        onAddNode: (strike, value) => this.handleAddNode(strike, value),
        onDeleteNode: (id) => this.handleDeleteNode(id),
      }
    );

    void this.detectPythonApiAndSolve();
  }

  private initWorker(): void {
    try {
      this.worker = new Worker(new URL("./engine/solver.worker.ts", import.meta.url), {
        type: "module",
      });
      this.worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
        const { jobId, result, error } = event.data;
        if (jobId !== this.activeJobId) return;
        this.state.isSolving = false;
        if (result) {
          this.state.fit = result;
        } else if (error) {
          console.error("HiGHS worker error:", error);
        }
        this.syncUI(false);
      };
    } catch (err) {
      console.warn("Web worker unavailable, falling back to inline preview:", err);
      this.worker = null;
    }
  }

  private async detectPythonApiAndSolve(): Promise<void> {
    const apiMeta = document.querySelector('meta[name="payoff-api"]')?.getAttribute("content");
    if (apiMeta === "enabled") {
      try {
        const resp = await fetch("/api/bootstrap", { method: "GET" });
        if (resp.ok) {
          const data = await resp.json();
          if (data?.engine === "python-highs") {
            this.state.pythonApiAvailable = true;
          }
        }
      } catch {
        this.state.pythonApiAvailable = false;
      }
    }
    this.runInstantAndExactSolve(true);
  }

  private buildFitRequest(): FitRequest {
    const spotGrid = buildEvaluationGrid(this.state.nodes, this.state.contract.strike_step);
    const targetValues = interpolateNodes(this.state.nodes, spotGrid);
    return {
      spot_grid: spotGrid,
      target_values: targetValues,
      mode: this.state.mode,
      max_legs: this.state.maxLegs,
      allow_short_options: this.state.allowShortOptions,
      allow_linear_leg: this.state.allowLinearLeg,
      max_net_debit: this.state.maxNetDebit,
      max_loss: this.state.maxLoss,
      forbid_unlimited_loss: this.state.forbidUnlimitedLoss,
      contract_overrides: {
        lot_size: this.state.contract.lot_size,
        strike_step: this.state.contract.strike_step,
        tick_size: this.state.contract.tick_size,
      },
      time_limit_seconds: 0.9,
    };
  }

  private handleNodesChange(updated: ControlNode[], isDragging: boolean): void {
    this.state.nodes = updated;
    const req = this.buildFitRequest();

    // Instant sub-10ms preview during drag so the curve follows smoothly at 60fps
    this.state.fit = fitFastPreview(this.state.chain, req);
    this.syncUI(false);

    if (this.settleTimer !== null) {
      window.clearTimeout(this.settleTimer);
      this.settleTimer = null;
    }

    if (!isDragging) {
      void this.triggerExactSolve(req);
    } else {
      // Also refine if user pauses mid-drag for 220ms
      this.settleTimer = window.setTimeout(() => {
        void this.triggerExactSolve(this.buildFitRequest());
      }, 220);
    }
  }

  private handleAddNode(strike: number, value: number): void {
    const exists = this.state.nodes.some((n) => Math.abs(n.strike - strike) < 1e-6);
    if (exists) return;
    const next: ControlNode = {
      id: `n-user-${Date.now()}-${strike}`,
      strike,
      value,
    };
    this.state.nodes = [...this.state.nodes, next].sort((a, b) => a.strike - b.strike);
    this.runInstantAndExactSolve(false);
  }

  private handleDeleteNode(id: string): void {
    if (this.state.nodes.length <= 3) return;
    this.state.nodes = this.state.nodes.filter((n) => n.id !== id);
    this.runInstantAndExactSolve(false);
  }

  private runInstantAndExactSolve(autoScaleY: boolean): void {
    const req = this.buildFitRequest();
    this.state.fit = fitFastPreview(this.state.chain, req);
    this.syncUI(autoScaleY);
    void this.triggerExactSolve(req);
  }

  private async triggerExactSolve(req: FitRequest): Promise<void> {
    const jobId = ++this.nextJobId;
    this.activeJobId = jobId;
    this.state.isSolving = true;
    this.updateStatusLine();

    if (this.state.pythonApiAvailable) {
      try {
        const resp = await fetch("/api/fit", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(req),
        });
        if (resp.ok) {
          const data: FitResponse = await resp.json();
          if (jobId !== this.activeJobId) return;
          this.state.isSolving = false;
          this.state.fit = { ...data, solver_backend: "python-highs" };
          this.syncUI(false);
          return;
        }
      } catch {
        this.state.pythonApiAvailable = false;
      }
    }

    if (this.worker) {
      const msg: WorkerRequest = { jobId, chain: this.state.chain, req };
      this.worker.postMessage(msg);
    } else {
      this.state.isSolving = false;
      this.updateStatusLine();
    }
  }

  private shiftAllNodes(deltaInr: number): void {
    this.state.nodes = this.state.nodes.map((n) => ({ ...n, value: n.value + deltaInr }));
    this.runInstantAndExactSolve(false);
  }

  private rebuildChainFromContract(): void {
    this.state.chain = generateSyntheticChain(this.state.contract);
    this.state.nodes = buildPresetNodes(this.state.chain, this.state.windowPct, this.state.preset);
    this.runInstantAndExactSolve(true);
  }

  private renderShell(): void {
    this.root.innerHTML = `
      <header class="topbar">
        <div class="topbar-inner">
          <div class="brand">
            <h1 class="brand-title">Payoff Builder</h1>
            <span class="brand-context" id="brand-context"></span>
          </div>
          <div class="topbar-meta" id="topbar-meta"></div>
        </div>
      </header>

      <main class="shell">
        <section class="workbench" aria-label="Interactive payoff builder">
          <div class="chart-pane">
            <div class="chart-header">
              <div>
                <h2 class="section-title">Shape your expiry payoff</h2>
                <p class="section-sub">Drag any node on either side of spot, or drag the blue line vertically to shift the entire curve.</p>
              </div>
              <div class="legend-inline">
                <span class="legend-item"><span class="swatch target"></span>Target curve</span>
                <span class="legend-item"><span class="swatch achievable"></span>Achievable legs</span>
              </div>
            </div>

            <div class="toolbar-row">
              <div class="segmented" id="preset-bar" role="group" aria-label="Starting payoff shapes">
                ${PRESETS.map(
                  (p) =>
                    `<button type="button" data-preset="${p.id}" aria-pressed="${
                      p.id === this.state.preset
                    }">${p.label}</button>`
                ).join("")}
              </div>
              <div class="curve-tools">
                <span class="tool-label">Move curve</span>
                <button type="button" class="subtle-btn" id="btn-shift-down">-₹2.5k</button>
                <button type="button" class="subtle-btn" id="btn-shift-up">+₹2.5k</button>
                <button type="button" class="subtle-btn" id="btn-reset">Reset</button>
              </div>
            </div>

            <div id="chart-mount"></div>

            <div class="chart-hint">
              <span>Double-click chart to add a node at a listed strike · Arrow keys adjust focused node</span>
              <span class="solver-status" id="solver-status"></span>
            </div>
          </div>

          <aside class="controls-pane" aria-label="Strategy constraints">
            <h2 class="section-title">Leg constraints</h2>

            <div class="control-group">
              <div class="control-header">
                <label for="max-legs-range">Max option legs</label>
                <span class="control-value" id="max-legs-val">4 legs</span>
              </div>
              <input id="max-legs-range" type="range" min="1" max="8" step="1" value="${
                this.state.maxLegs
              }" />
            </div>

            <div class="control-group">
              <div class="control-header">
                <span>Spot window</span>
                <span class="control-value" id="window-val">±5%</span>
              </div>
              <div class="segmented full" id="window-bar" role="group" aria-label="Spot range around NIFTY spot">
                ${[0.03, 0.05, 0.08, 0.1]
                  .map(
                    (w) =>
                      `<button type="button" data-window="${w}" aria-pressed="${
                        Math.abs(w - this.state.windowPct) < 1e-6
                      }">±${Math.round(w * 100)}%</button>`
                  )
                  .join("")}
              </div>
            </div>

            <div class="control-group">
              <div class="control-header">
                <span>Curve represents</span>
              </div>
              <div class="segmented full" id="mode-bar" role="group" aria-label="Target curve mode">
                <button type="button" data-mode="net_pnl" aria-pressed="true">Net P&amp;L</button>
                <button type="button" data-mode="gross_payoff" aria-pressed="false">Gross payoff</button>
              </div>
            </div>

            <div class="toggle-list">
              <label class="toggle-row">
                <span>Allow selling options</span>
                <input type="checkbox" id="chk-short" checked />
              </label>
              <label class="toggle-row">
                <span>Include NIFTY futures leg</span>
                <input type="checkbox" id="chk-linear" />
              </label>
              <label class="toggle-row">
                <span>Cap right-tail unlimited loss</span>
                <input type="checkbox" id="chk-no-unlim" />
              </label>
            </div>

            <details class="advanced-drawer">
              <summary>Optional limits &amp; contract params</summary>
              <div class="advanced-fields">
                <div class="field-pair">
                  <label class="field-label">
                    Max debit (₹)
                    <input type="number" class="field-input" id="inp-max-debit" placeholder="No cap" step="1000" />
                  </label>
                  <label class="field-label">
                    Max loss (₹)
                    <input type="number" class="field-input" id="inp-max-loss" placeholder="No cap" min="0" step="1000" />
                  </label>
                </div>
                <div class="field-pair">
                  <label class="field-label">
                    Lot size
                    <input type="number" class="field-input" id="inp-lot-size" min="1" step="1" value="${
                      this.state.contract.lot_size
                    }" />
                  </label>
                  <label class="field-label">
                    Strike step
                    <input type="number" class="field-input" id="inp-strike-step" min="10" step="50" value="${
                      this.state.contract.strike_step
                    }" />
                  </label>
                </div>
                <p class="asof-note" id="contract-asof"></p>
              </div>
            </details>
          </aside>
        </section>

        <section class="metrics-strip" id="metrics-strip" aria-label="Portfolio summary metrics"></section>

        <section class="analysis-grid" aria-label="Matched legs and analytical risk">
          <div class="legs-panel">
            <h2 class="section-title">Identified option legs</h2>
            <p class="section-sub" id="legs-subtitle"></p>
            <div id="legs-mount"></div>
          </div>

          <div class="tails-panel">
            <h2 class="section-title">Tail risk &amp; funding</h2>
            <div id="tails-mount"></div>
          </div>
        </section>

        <footer class="footer-bar">
          <span id="footer-chain-note"></span>
          <span>Analysis only. Not investment advice, not an executable order, and not a claim of positive expected value.</span>
        </footer>
      </main>
    `;

    this.bindControlEvents();
  }

  private bindControlEvents(): void {
    this.root.querySelectorAll<HTMLButtonElement>("#preset-bar button").forEach((btn) => {
      btn.addEventListener("click", () => {
        const preset = btn.dataset.preset as PresetId;
        this.state.preset = preset;
        this.state.nodes = buildPresetNodes(this.state.chain, this.state.windowPct, preset);
        this.root.querySelectorAll<HTMLButtonElement>("#preset-bar button").forEach((b) => {
          b.setAttribute("aria-pressed", String(b.dataset.preset === preset));
        });
        this.runInstantAndExactSolve(true);
      });
    });

    this.root.querySelector("#btn-shift-down")!.addEventListener("click", () => this.shiftAllNodes(-2500));
    this.root.querySelector("#btn-shift-up")!.addEventListener("click", () => this.shiftAllNodes(2500));
    this.root.querySelector("#btn-reset")!.addEventListener("click", () => {
      this.state.nodes = buildPresetNodes(this.state.chain, this.state.windowPct, this.state.preset);
      this.runInstantAndExactSolve(true);
    });

    const maxLegsInput = this.root.querySelector<HTMLInputElement>("#max-legs-range")!;
    maxLegsInput.addEventListener("input", () => {
      this.state.maxLegs = Number(maxLegsInput.value);
      this.runInstantAndExactSolve(false);
    });

    this.root.querySelectorAll<HTMLButtonElement>("#window-bar button").forEach((btn) => {
      btn.addEventListener("click", () => {
        const w = Number(btn.dataset.window);
        this.state.windowPct = w;
        this.state.nodes = buildPresetNodes(this.state.chain, w, this.state.preset);
        this.root.querySelectorAll<HTMLButtonElement>("#window-bar button").forEach((b) => {
          b.setAttribute("aria-pressed", String(Number(b.dataset.window) === w));
        });
        this.runInstantAndExactSolve(true);
      });
    });

    this.root.querySelectorAll<HTMLButtonElement>("#mode-bar button").forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.dataset.mode as DrawMode;
        this.state.mode = mode;
        this.root.querySelectorAll<HTMLButtonElement>("#mode-bar button").forEach((b) => {
          b.setAttribute("aria-pressed", String(b.dataset.mode === mode));
        });
        this.runInstantAndExactSolve(false);
      });
    });

    const chkShort = this.root.querySelector<HTMLInputElement>("#chk-short")!;
    chkShort.addEventListener("change", () => {
      this.state.allowShortOptions = chkShort.checked;
      this.runInstantAndExactSolve(false);
    });

    const chkLinear = this.root.querySelector<HTMLInputElement>("#chk-linear")!;
    chkLinear.addEventListener("change", () => {
      this.state.allowLinearLeg = chkLinear.checked;
      this.runInstantAndExactSolve(false);
    });

    const chkNoUnlim = this.root.querySelector<HTMLInputElement>("#chk-no-unlim")!;
    chkNoUnlim.addEventListener("change", () => {
      this.state.forbidUnlimitedLoss = chkNoUnlim.checked;
      this.runInstantAndExactSolve(false);
    });

    const inpMaxDebit = this.root.querySelector<HTMLInputElement>("#inp-max-debit")!;
    inpMaxDebit.addEventListener("change", () => {
      const v = inpMaxDebit.value.trim();
      this.state.maxNetDebit = v === "" ? null : Number(v);
      this.runInstantAndExactSolve(false);
    });

    const inpMaxLoss = this.root.querySelector<HTMLInputElement>("#inp-max-loss")!;
    inpMaxLoss.addEventListener("change", () => {
      const v = inpMaxLoss.value.trim();
      this.state.maxLoss = v === "" ? null : Number(v);
      this.runInstantAndExactSolve(false);
    });

    const inpLot = this.root.querySelector<HTMLInputElement>("#inp-lot-size")!;
    inpLot.addEventListener("change", () => {
      const v = Math.max(1, Math.round(Number(inpLot.value) || this.state.contract.lot_size));
      inpLot.value = String(v);
      this.state.contract = { ...this.state.contract, lot_size: v };
      this.rebuildChainFromContract();
    });

    const inpStep = this.root.querySelector<HTMLInputElement>("#inp-strike-step")!;
    inpStep.addEventListener("change", () => {
      const v = Math.max(10, Number(inpStep.value) || this.state.contract.strike_step);
      inpStep.value = String(v);
      this.state.contract = { ...this.state.contract, strike_step: v };
      this.rebuildChainFromContract();
    });
  }

  private updateStatusLine(): void {
    const el = this.root.querySelector<HTMLElement>("#solver-status");
    if (!el) return;
    if (this.state.isSolving) {
      el.textContent = "Optimizing integer lots (HiGHS)...";
      return;
    }
    const fit = this.state.fit;
    if (!fit) {
      el.textContent = "";
      return;
    }
    if (!fit.feasible) {
      el.textContent = "No feasible basket under current limits";
      return;
    }
    const ms = Math.round(fit.solve_time_seconds * 1000);
    const engineLabel =
      fit.solver_backend === "python-highs"
        ? "Python HiGHS"
        : fit.solver_backend === "wasm-highs"
          ? "Browser HiGHS"
          : "Live preview";
    el.textContent = `${engineLabel} · ${ms} ms · ${fit.legs.length} leg${
      fit.legs.length === 1 ? "" : "s"
    }`;
  }

  private syncUI(autoScaleY: boolean): void {
    const { chain, contract, fit } = this.state;

    // Header & metadata
    this.root.querySelector("#brand-context")!.textContent = `${contract.display_name} (${contract.exchange})`;
    this.root.querySelector("#topbar-meta")!.innerHTML = `
      <span>Spot <strong>${Math.round(chain.spot).toLocaleString("en-IN")}</strong></span>
      <span>Expiry <strong>${chain.expiry_date}</strong></span>
      <span>Lot size <strong>${contract.lot_size}</strong></span>
      <span>Synthetic chain</span>
    `;

    this.root.querySelector("#max-legs-val")!.textContent = `${this.state.maxLegs} leg${
      this.state.maxLegs === 1 ? "" : "s"
    }`;
    this.root.querySelector("#window-val")!.textContent = `±${Math.round(
      this.state.windowPct * 100
    )}%`;
    this.root.querySelector("#contract-asof")!.textContent = `Contract defaults as of ${contract.as_of_date} (tick ₹${contract.tick_size}). Brokerage/charges set to ₹0.`;
    this.root.querySelector("#footer-chain-note")!.textContent = `${chain.source_note} Lot size ${contract.lot_size} (as of ${contract.as_of_date}).`;

    // Update SVG chart
    this.chart.update(
      {
        chain: this.state.chain,
        nodes: this.state.nodes,
        fit: this.state.fit,
        mode: this.state.mode,
      },
      autoScaleY
    );
    this.updateStatusLine();

    // Update metrics strip
    const metricsEl = this.root.querySelector("#metrics-strip")!;
    if (!fit || !fit.feasible || !fit.analysis) {
      metricsEl.innerHTML = `
        <div class="metric-cell"><span class="metric-label">Entry cost</span><span class="metric-value">No fit</span><span class="metric-sub">Adjust limits</span></div>
        <div class="metric-cell"><span class="metric-label">Max loss</span><span class="metric-value">No fit</span><span class="metric-sub">Analytical [0, +∞)</span></div>
        <div class="metric-cell"><span class="metric-label">Max profit</span><span class="metric-value">No fit</span><span class="metric-sub">Analytical [0, +∞)</span></div>
        <div class="metric-cell"><span class="metric-label">Break-evens</span><span class="metric-value">None</span><span class="metric-sub">Expiry net P&amp;L = ₹0</span></div>
        <div class="metric-cell"><span class="metric-label">Average fit gap</span><span class="metric-value">No fit</span><span class="metric-sub">Target vs achievable</span></div>
      `;
    } else {
      const a = fit.analysis;
      const cost = a.cost.total_entry_cost;
      const costType = cost > 1 ? "Net debit paid" : cost < -1 ? "Net credit received" : "Zero net premium";
      const beList =
        a.break_evens.length > 0
          ? a.break_evens.map((b) => Math.round(b).toLocaleString("en-IN")).join(", ")
          : "None";

      metricsEl.innerHTML = `
        <div class="metric-cell">
          <span class="metric-label">Entry cost</span>
          <span class="metric-value">${formatInr(Math.abs(cost))}</span>
          <span class="metric-sub">${costType}${
            Math.abs(a.cash_offset) > 1 ? ` (incl. ${formatInr(a.cash_offset, true)} cash)` : ""
          }</span>
        </div>
        <div class="metric-cell">
          <span class="metric-label">Max loss</span>
          <span class="metric-value is-loss">${
            a.is_max_loss_unlimited ? "Unlimited" : formatInr(a.max_loss)
          }</span>
          <span class="metric-sub">${
            a.is_max_loss_unlimited ? "Uncapped upside risk" : "Checked at S=0 & all kinks"
          }</span>
        </div>
        <div class="metric-cell">
          <span class="metric-label">Max profit</span>
          <span class="metric-value is-profit">${
            a.is_max_profit_unlimited ? "Unlimited" : formatInr(a.max_profit)
          }</span>
          <span class="metric-sub">${
            a.is_max_profit_unlimited ? "Open upside tail" : "Analytical expiry cap"
          }</span>
        </div>
        <div class="metric-cell">
          <span class="metric-label">Break-evens</span>
          <span class="metric-value">${beList}</span>
          <span class="metric-sub">Exact expiry levels</span>
        </div>
        <div class="metric-cell">
          <span class="metric-label">Average fit gap</span>
          <span class="metric-value">${formatInr(fit.mae)}</span>
          <span class="metric-sub">Max gap ${formatInr(fit.max_abs_error)}</span>
        </div>
      `;
    }

    // Update Identified Option Legs table
    const legsSub = this.root.querySelector("#legs-subtitle")!;
    const legsMount = this.root.querySelector("#legs-mount")!;
    if (!fit || !fit.feasible) {
      legsSub.textContent = "Constraint conflict on listed strikes.";
      legsMount.innerHTML = `<div class="empty-state is-error">${
        fit?.infeasibility_reason ?? "No feasible integer basket found."
      }</div>`;
    } else if (fit.legs.length === 0) {
      legsSub.textContent = "Zero active legs best matches a flat zero target.";
      legsMount.innerHTML = `<div class="empty-state">Drag any node above or below ₹0 to generate matching NIFTY 50 calls or puts.</div>`;
    } else {
      legsSub.textContent = `Integer lots priced at ask for buys and bid for sells (1 lot = ${contract.lot_size} units).`;
      legsMount.innerHTML = `
        <div class="table-scroll">
          <table class="legs-table">
            <thead>
              <tr>
                <th>Side</th>
                <th>Contract</th>
                <th class="num">Lots</th>
                <th class="num">Qty</th>
                <th class="num">Price</th>
                <th class="num">Premium flow</th>
              </tr>
            </thead>
            <tbody>
              ${fit.legs
                .map(
                  (leg) => `
                <tr>
                  <td><span class="side-pill ${leg.side === "BUY" ? "buy" : "sell"}">${
                    leg.side === "BUY" ? "Buy" : "Sell"
                  }</span></td>
                  <td class="contract-name">${leg.label}</td>
                  <td class="num">${leg.lots}</td>
                  <td class="num">${leg.units > 0 ? "+" : ""}${leg.units.toLocaleString("en-IN")}</td>
                  <td class="num">₹${formatNum(leg.entry_price)}<span class="quote-tag">${
                    leg.quote_side
                  }</span></td>
                  <td class="num">${
                    leg.instrument === "linear"
                      ? "Futures"
                      : formatInr(leg.cashflow, true)
                  }</td>
                </tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>
      `;
    }

    // Update Tail Risk & Margin panel
    const tailsMount = this.root.querySelector("#tails-mount")!;
    if (!fit || !fit.feasible || !fit.analysis) {
      tailsMount.innerHTML = `<div class="notice-box">Margin not computed. Adjust limits to view analytical tail behaviour.</div>`;
    } else {
      const a = fit.analysis;
      const t = a.tails;
      const ws = a.window_summary;
      const rightTailClass = t.right_tail_unbounded_loss
        ? "is-loss"
        : t.right_tail_unbounded_profit
          ? "is-profit"
          : "";
      const leftTailClass = t.left_tail_adverse ? "is-loss" : t.left_tail_slope < 0 ? "is-profit" : "";

      tailsMount.innerHTML = `
        <div class="tail-rows">
          <div class="tail-row">
            <span>Left tail slope (below lowest strike)</span>
            <strong class="${leftTailClass}">${
              t.left_tail_slope === 0
                ? "Flat (₹0/pt)"
                : `${t.left_tail_slope > 0 ? "+" : ""}₹${Math.round(t.left_tail_slope)}/pt`
            }</strong>
          </div>
          <div class="tail-row">
            <span>Exact net P&amp;L at NIFTY = 0</span>
            <strong class="${t.net_pnl_at_zero < 0 ? "is-loss" : "is-profit"}">${formatInr(
              t.net_pnl_at_zero,
              true
            )}</strong>
          </div>
          <div class="tail-row">
            <span>Right tail slope (S → +∞)</span>
            <strong class="${rightTailClass}">${
              t.right_tail_slope === 0
                ? "Flat (₹0/pt)"
                : `${t.right_tail_slope > 0 ? "+" : ""}₹${Math.round(t.right_tail_slope)}/pt`
            }</strong>
          </div>
        </div>
        ${
          t.right_tail_unbounded_loss
            ? `<div class="notice-box is-danger"><strong>Unlimited upside loss:</strong> short call/futures exposure exceeds long calls. Enable "Cap right-tail unlimited loss" to protect the upside tail.</div>`
            : ws?.global_loss_exceeds_window
              ? `<div class="notice-box is-warn"><strong>Risk outside ±${Math.round(
                  this.state.windowPct * 100
                )}% window:</strong> ${ws.note}</div>`
              : `<div class="notice-box">${
                  ws?.note ?? "Tail slopes checked analytically across S in [0, +∞)."
                }</div>`
        }
        <div class="notice-box ${a.requires_margin ? "is-warn" : ""}">
          <strong>Margin not computed:</strong> ${
            a.requires_margin
              ? "short options or futures require exchange margin that varies with volatility and NSE rules."
              : "long-only option risk is limited to entry premium, though exchange rules are not modelled."
          }
        </div>
      `;
    }
  }
}

const mount = document.getElementById("app");
if (mount) {
  new PayoffBuilderApp(mount);
}
