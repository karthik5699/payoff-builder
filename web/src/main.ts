import "./styles.css";
import { PayoffChart } from "./chart";
import { DEFAULT_APP_CONFIG, generateSyntheticChain, loadLiveChain } from "./engine/chain";
import {
  projectAchievableCurveShift,
  projectAchievableNodeMove,
  solveInitialPreset,
} from "./engine/milp";
import type {
  AchievableMoveResult,
  ContractConfig,
  ControlNode,
  FitResponse,
  FittedLeg,
  OptionChain,
} from "./engine/types";
import { PRESETS, type PresetId, buildPresetNodes } from "./presets";

const MAX_OPTION_LEGS = 6;

interface AppState {
  contract: ContractConfig;
  chain: OptionChain;
  windowPct: number;
  preset: PresetId;
  nodes: ControlNode[];
  fit: FitResponse | null;
  blocked: boolean;
  blockReason: string | null;
}

function formatInr(
  val: number | "infinity" | "-infinity" | null | undefined,
  signed = false
): string {
  if (val === null || val === undefined) return "None";
  if (val === "infinity" || val === Number.POSITIVE_INFINITY) return "Unlimited";
  if (val === "-infinity" || val === Number.NEGATIVE_INFINITY) return "Unlimited";
  const rounded = Math.round(val);
  if (rounded === 0) return "₹0";
  const sign = rounded < 0 ? "-" : signed ? "+" : "";
  return `${sign}₹${Math.abs(rounded).toLocaleString("en-IN")}`;
}

function formatNum(val: number, decimals = 2): string {
  return val.toLocaleString("en-IN", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
}

function sortLegsForDisplay(legs: FittedLeg[]): FittedLeg[] {
  return [...legs].sort(
    (a, b) => a.strike - b.strike || a.instrument.localeCompare(b.instrument)
  );
}

/**
 * Roving-tabindex fallback for role="toolbar" when native focusgroup is unavailable.
 */
function initToolbarRovingTabindex(toolbar: HTMLElement): void {
  if ("focusGroup" in HTMLElement.prototype) return;

  const getItems = () =>
    Array.from(toolbar.querySelectorAll<HTMLButtonElement>("button:not(:disabled)"));

  const items = getItems();
  if (items.length === 0) return;

  const initialIdx = Math.max(
    0,
    items.findIndex((b) => b.getAttribute("aria-pressed") === "true")
  );
  items.forEach((btn, idx) => {
    btn.tabIndex = idx === initialIdx ? 0 : -1;
  });

  toolbar.addEventListener("focusin", (e: FocusEvent) => {
    const target = (e.target as HTMLElement | null)?.closest<HTMLButtonElement>("button");
    if (!target || !toolbar.contains(target)) return;
    getItems().forEach((btn) => {
      btn.tabIndex = btn === target ? 0 : -1;
    });
  });

  toolbar.addEventListener("keydown", (e: KeyboardEvent) => {
    const target = (e.target as HTMLElement | null)?.closest<HTMLButtonElement>("button");
    if (!target || !toolbar.contains(target)) return;
    const currentItems = getItems();
    const idx = currentItems.indexOf(target);
    if (idx < 0) return;

    const isRtl = getComputedStyle(toolbar).direction === "rtl";
    const prevKey = isRtl ? "ArrowRight" : "ArrowLeft";
    const nextKey = isRtl ? "ArrowLeft" : "ArrowRight";

    let nextIdx = -1;
    if (e.key === nextKey) nextIdx = (idx + 1) % currentItems.length;
    else if (e.key === prevKey) nextIdx = (idx - 1 + currentItems.length) % currentItems.length;
    else if (e.key === "Home") nextIdx = 0;
    else if (e.key === "End") nextIdx = currentItems.length - 1;

    if (nextIdx >= 0) {
      e.preventDefault();
      currentItems.forEach((btn, i) => {
        btn.tabIndex = i === nextIdx ? 0 : -1;
      });
      currentItems[nextIdx].focus();
    }
  });
}

class PayoffBuilderApp {
  private root: HTMLElement;
  private state: AppState;
  private chart!: PayoffChart;
  private lastLegsSig = "";
  private lastSummarySig = "";
  private lastAnnouncedStatus = "";
  private announceTimer: number | null = null;
  private hasManualEdit = false;
  private pendingChain: OptionChain | null = null;

  constructor(root: HTMLElement, initialChain?: OptionChain) {
    this.root = root;
    const chain = initialChain ?? generateSyntheticChain({ ...DEFAULT_APP_CONFIG.contract });
    const contract: ContractConfig = { ...chain.contract };
    const windowPct = DEFAULT_APP_CONFIG.proposed_defaults.window_pct_around_spot;
    const preset: PresetId = PRESETS[0].id;
    const initialRaw = buildPresetNodes(chain, windowPct, preset);
    const initialSolved = solveInitialPreset(chain, initialRaw, MAX_OPTION_LEGS);

    this.state = {
      contract,
      chain,
      windowPct,
      preset,
      nodes: initialSolved.nodes,
      fit: initialSolved.fit,
      blocked: false,
      blockReason: null,
    };

    this.renderShell();
    this.chart = new PayoffChart(this.root.querySelector<HTMLElement>("#chart-mount")!, {
      onNodeMove: (nodeId, attemptedStrike, attemptedValue, _isDragging, baseNodes) =>
        this.handleNodeMove(nodeId, attemptedStrike, attemptedValue, baseNodes),
      onCurveShift: (baseNodes, deltaValue) => this.handleCurveShift(baseNodes, deltaValue),
      onDragEnd: () => {
        // Keep any boundary block reason visible after release until next valid move or reset
      },
    });

    this.renderMetadata();
    this.syncUI(true);
  }

  public applyLoadedChain(liveChain: OptionChain): void {
    if (this.hasManualEdit) {
      this.pendingChain = liveChain;
      return;
    }
    this.state.chain = liveChain;
    this.state.contract = { ...liveChain.contract };
    const raw = buildPresetNodes(this.state.chain, this.state.windowPct, this.state.preset);
    const solved = solveInitialPreset(this.state.chain, raw, MAX_OPTION_LEGS);
    this.state.nodes = solved.nodes;
    this.state.fit = solved.fit;
    this.state.blocked = false;
    this.state.blockReason = null;
    this.lastLegsSig = "";
    this.lastSummarySig = "";
    this.renderMetadata();
    this.syncUI(true);
  }

  private scheduleStatusAnnouncement(message: string): void {
    if (message === this.lastAnnouncedStatus) return;
    if (this.announceTimer !== null) {
      window.clearTimeout(this.announceTimer);
    }
    this.announceTimer = window.setTimeout(() => {
      const srEl = this.root.querySelector<HTMLElement>("#sr-status");
      if (srEl) {
        srEl.textContent = message;
        this.lastAnnouncedStatus = message;
      }
      this.announceTimer = null;
    }, 220);
  }

  private applyMoveResult(result: AchievableMoveResult): void {
    this.state.nodes = result.nodes;
    this.state.fit = result.fit;
    this.state.blocked = result.blocked;
    this.state.blockReason = result.blocked
      ? result.blockReason ?? "Payoff exceeds achievable option range"
      : null;
    this.syncUI(false);
  }

  private handleNodeMove(
    nodeId: string,
    attemptedStrike: number,
    attemptedValue: number,
    baseNodes?: ControlNode[]
  ): void {
    this.hasManualEdit = true;
    const sourceNodes = baseNodes && baseNodes.length > 0 ? baseNodes : this.state.nodes;
    const res = projectAchievableNodeMove(
      this.state.chain,
      sourceNodes,
      nodeId,
      attemptedStrike,
      attemptedValue,
      MAX_OPTION_LEGS
    );
    this.applyMoveResult(res);
  }

  private handleCurveShift(baseNodes: ControlNode[], deltaValue: number): void {
    this.hasManualEdit = true;
    const res = projectAchievableCurveShift(
      this.state.chain,
      baseNodes,
      deltaValue,
      MAX_OPTION_LEGS
    );
    this.applyMoveResult(res);
  }

  private applyPreset(preset: PresetId): void {
    this.hasManualEdit = false;
    if (this.pendingChain) {
      this.state.chain = this.pendingChain;
      this.state.contract = { ...this.pendingChain.contract };
      this.pendingChain = null;
      this.lastLegsSig = "";
      this.lastSummarySig = "";
      this.renderMetadata();
    }
    this.state.preset = preset;
    const raw = buildPresetNodes(this.state.chain, this.state.windowPct, preset);
    const solved = solveInitialPreset(this.state.chain, raw, MAX_OPTION_LEGS);
    this.state.nodes = solved.nodes;
    this.state.fit = solved.fit;
    this.state.blocked = false;
    this.state.blockReason = null;

    this.root.querySelectorAll<HTMLButtonElement>("#preset-bar button").forEach((btn) => {
      btn.setAttribute("aria-pressed", String(btn.dataset.preset === preset));
    });
    this.syncUI(true);
  }

  private renderMetadata(): void {
    const { contract, chain, windowPct } = this.state;
    const spotFmt = Math.round(chain.spot).toLocaleString("en-IN");
    const winPct = Math.round(windowPct * 100);
    const sourceBadge = chain.is_synthetic ? "Synthetic" : "NSE Snapshot";

    const topMeta = this.root.querySelector<HTMLElement>("#topbar-meta");
    if (topMeta) {
      topMeta.innerHTML = `${contract.display_name} · Spot <strong>${spotFmt}</strong> · ±${winPct}% · Lot <strong>${contract.lot_size}</strong> · ${sourceBadge}`;
    }

    const honestNote = this.root.querySelector<HTMLElement>("#honest-note");
    if (honestNote) {
      const cleanSource = (chain.source_note || "Synthetic NIFTY 50 chain").replace(/\.+$/, "");
      honestNote.textContent = `Margin not computed. ${cleanSource}. Analysis only, not advice or an order.`;
    }
  }

  private renderShell(): void {
    const { contract, chain, windowPct, preset } = this.state;
    const spotFmt = Math.round(chain.spot).toLocaleString("en-IN");
    const winPct = Math.round(windowPct * 100);

    this.root.innerHTML = `
      <header class="topbar">
        <div class="topbar-inner">
          <h1 class="brand-title">Payoff Builder</h1>
          <p class="topbar-meta" id="topbar-meta">
            ${contract.display_name} · Spot <strong>${spotFmt}</strong> · ±${winPct}% · Lot <strong>${contract.lot_size}</strong> · ${
              chain.is_synthetic ? "Synthetic" : "NSE Snapshot"
            }
          </p>
        </div>
      </header>

      <main class="shell">
        <section class="workbench">
          <div class="chart-pane">
            <div class="chart-header">
              <div class="chart-heading-group">
                <h2 class="section-title">Expiry payoff</h2>
                <p class="section-sub">Drag nodes on either side of spot, or drag the curve vertically.</p>
              </div>
              <div class="blocked-pill" id="blocked-pill" hidden>
                <svg viewBox="0 0 16 16" fill="none" aria-hidden="true">
                  <circle cx="8" cy="8" r="6.5" stroke="currentColor" stroke-width="1.5" />
                  <path d="M5.2 10.8L10.8 5.2" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" />
                </svg>
                <span id="blocked-text"></span>
              </div>
            </div>

            <div
              class="toolbar-row"
              id="shape-toolbar"
              role="toolbar"
              focusgroup="toolbar wrap"
              aria-label="Payoff shape controls"
              aria-controls="chart-mount"
            >
              <div class="segmented" id="preset-bar" role="group" aria-label="Starter payoff shapes">
                ${PRESETS.map(
                  (p) =>
                    `<button type="button" data-preset="${p.id}" aria-pressed="${
                      p.id === preset
                    }">${p.label}</button>`
                ).join("")}
              </div>
              <button type="button" class="subtle-btn" id="btn-reset">Reset</button>
            </div>

            <div id="chart-mount"></div>

            <div class="chart-footer">
              <span>Drag handles on either side of spot · Arrow keys nudge focused node</span>
              <span class="num" id="chart-meta"></span>
            </div>

            <div class="visually-hidden" id="sr-status" role="status" aria-live="polite" aria-atomic="true"></div>
          </div>

          <aside class="legs-pane" aria-label="Identified option legs">
            <div class="legs-top">
              <div class="legs-head">
                <h2 class="section-title">Identified option legs</h2>
                <p class="section-sub" id="legs-subtitle"></p>
              </div>
              <div id="legs-mount"></div>
            </div>

            <div class="legs-bottom">
              <div class="summary-grid" id="summary-mount"></div>
              <p class="honest-note" id="honest-note">
                Margin not computed. Synthetic NIFTY 50 chain (analysis only, not advice or an order).
              </p>
            </div>
          </aside>
        </section>
      </main>
    `;

    this.bindEvents();
  }

  private bindEvents(): void {
    const toolbar = this.root.querySelector<HTMLElement>("#shape-toolbar");
    if (toolbar) {
      initToolbarRovingTabindex(toolbar);
    }

    this.root.querySelectorAll<HTMLButtonElement>("#preset-bar button").forEach((btn) => {
      btn.addEventListener("click", () => {
        const nextPreset = btn.dataset.preset as PresetId;
        this.applyPreset(nextPreset);
      });
    });

    this.root.querySelector<HTMLButtonElement>("#btn-reset")!.addEventListener("click", () => {
      this.applyPreset(this.state.preset);
    });
  }

  private syncUI(autoScaleY: boolean): void {
    const { chain, contract, nodes, fit, blocked, blockReason } = this.state;

    // Inline visual blocked feedback pill (shown ONLY when blocked === true)
    const blockedPill = this.root.querySelector<HTMLElement>("#blocked-pill")!;
    const blockedText = this.root.querySelector<HTMLElement>("#blocked-text")!;
    if (blocked && blockReason) {
      blockedText.textContent = blockReason;
      blockedPill.hidden = false;
      this.scheduleStatusAnnouncement(`Move limit reached: ${blockReason}`);
    } else {
      blockedPill.hidden = true;
      blockedText.textContent = "";
      this.scheduleStatusAnnouncement("");
    }

    // Update interactive SVG chart
    this.chart.update(
      {
        chain,
        nodes,
        fit,
        blocked,
        blockReason,
      },
      autoScaleY
    );

    const activeLegs = fit && fit.feasible ? sortLegsForDisplay(fit.legs) : [];
    const legCountLabel = `${activeLegs.length} ${activeLegs.length === 1 ? "leg" : "legs"}`;

    const chartMeta = this.root.querySelector<HTMLElement>("#chart-meta")!;
    chartMeta.textContent = `${legCountLabel} · Ask/Bid quotes`;

    const legsSubtitle = this.root.querySelector<HTMLElement>("#legs-subtitle")!;
    legsSubtitle.textContent =
      activeLegs.length > 0
        ? `${legCountLabel} · Updates live as you drag nodes · 1 lot = ${contract.lot_size} units`
        : `Updates live as you drag nodes · 1 lot = ${contract.lot_size} units`;

    this.renderLegsTable(activeLegs);
    this.renderSummary(fit);
  }

  private renderLegsTable(legs: FittedLeg[]): void {
    const sig = legs
      .map((l) => `${l.side}:${l.label}:${l.lots}:${l.entry_price}:${Math.round(l.cashflow)}`)
      .join("|");
    if (sig === this.lastLegsSig) return;
    this.lastLegsSig = sig;

    const mount = this.root.querySelector<HTMLElement>("#legs-mount")!;
    if (legs.length === 0) {
      mount.innerHTML = `
        <div class="empty-state">
          No active option legs for a flat ₹0 payoff. Drag any node above or below ₹0 to generate matching NIFTY 50 calls or puts.
        </div>
      `;
      return;
    }

    mount.innerHTML = `
      <table class="legs-table">
        <caption class="visually-hidden">Identified NIFTY 50 option legs</caption>
        <thead>
          <tr>
            <th scope="col">Option leg</th>
            <th scope="col" class="num">Premium · Price</th>
          </tr>
        </thead>
        <tbody>
          ${legs
            .map((leg) => {
              const isBuy = leg.side === "BUY";
              const sideClass = isBuy ? "buy" : "sell";
              const sideText = isBuy ? "Buy" : "Sell";
              const lotWord = leg.lots === 1 ? "lot" : "lots";
              const qtySigned = `${leg.units > 0 ? "+" : ""}${leg.units.toLocaleString("en-IN")}`;
              const premiumClass = leg.cashflow > 0 ? "is-credit" : "is-debit";
              return `
                <tr>
                  <th scope="row">
                    <div class="leg-main">
                      <span class="side-badge ${sideClass}">${sideText}</span>
                      <span class="leg-contract">${leg.label}</span>
                    </div>
                    <span class="leg-meta-left">${leg.lots} ${lotWord} · ${qtySigned}</span>
                  </th>
                  <td class="num">
                    <span class="leg-premium ${premiumClass}">${formatInr(leg.cashflow, true)}</span>
                    <span class="leg-meta-right">₹${formatNum(leg.entry_price)} ${leg.quote_side}</span>
                  </td>
                </tr>
              `;
            })
            .join("")}
        </tbody>
      </table>
    `;
  }

  private renderSummary(fit: FitResponse | null): void {
    const a = fit?.feasible ? fit.analysis : null;
    const sig = a
      ? `${Math.round(a.cost.total_entry_cost)}|${a.is_max_loss_unlimited ? "U" : a.max_loss}|${
          a.is_max_profit_unlimited ? "U" : a.max_profit
        }|${a.break_evens.map((b) => Math.round(b)).join(",")}`
      : "none";
    if (sig === this.lastSummarySig) return;
    this.lastSummarySig = sig;

    const mount = this.root.querySelector<HTMLElement>("#summary-mount")!;
    if (!a) {
      mount.innerHTML = `
        <div class="summary-item">
          <span class="summary-label">Net cost</span>
          <span class="summary-value">₹0</span>
        </div>
        <div class="summary-item">
          <span class="summary-label">Max loss</span>
          <span class="summary-value">₹0</span>
        </div>
        <div class="summary-item">
          <span class="summary-label">Max profit</span>
          <span class="summary-value">₹0</span>
        </div>
        <div class="summary-item">
          <span class="summary-label">Break-even(s)</span>
          <span class="summary-value">None</span>
        </div>
      `;
      return;
    }

    const totalCost = a.cost.total_entry_cost;
    const costTag = totalCost > 1 ? "Debit" : totalCost < -1 ? "Credit" : "Flat";
    const costVal = Math.abs(totalCost) <= 1 ? "₹0" : formatInr(Math.abs(totalCost));
    const maxLossVal = a.is_max_loss_unlimited ? "Unlimited" : formatInr(a.max_loss);
    const maxProfitVal = a.is_max_profit_unlimited ? "Unlimited" : formatInr(a.max_profit);
    const beVal =
      a.break_evens.length > 0
        ? a.break_evens.map((b) => Math.round(b).toLocaleString("en-IN")).join(", ")
        : "None";

    mount.innerHTML = `
      <div class="summary-item">
        <span class="summary-label">Net cost</span>
        <span class="summary-value">${costVal}<span class="summary-tag">${costTag}</span></span>
      </div>
      <div class="summary-item">
        <span class="summary-label">Max loss</span>
        <span class="summary-value ${
          a.is_max_loss_unlimited || (typeof a.max_loss === "number" && a.max_loss > 0)
            ? "is-loss"
            : ""
        }">${maxLossVal}</span>
      </div>
      <div class="summary-item">
        <span class="summary-label">Max profit</span>
        <span class="summary-value ${
          a.is_max_profit_unlimited || (typeof a.max_profit === "number" && a.max_profit > 0)
            ? "is-profit"
            : ""
        }">${maxProfitVal}</span>
      </div>
      <div class="summary-item">
        <span class="summary-label">Break-even(s)</span>
        <span class="summary-value">${beVal}</span>
      </div>
    `;
  }
}

async function bootstrap(root: HTMLElement): Promise<void> {
  const fallbackContract: ContractConfig = { ...DEFAULT_APP_CONFIG.contract };
  const livePromise = loadLiveChain(fallbackContract);
  const fastChain = await Promise.race<OptionChain | null>([
    livePromise,
    new Promise<null>((resolve) => window.setTimeout(() => resolve(null), 250)),
  ]);

  if (fastChain) {
    new PayoffBuilderApp(root, fastChain);
    return;
  }

  const app = new PayoffBuilderApp(root, generateSyntheticChain(fallbackContract));
  const lateChain = await livePromise;
  if (!lateChain.is_synthetic) {
    app.applyLoadedChain(lateChain);
  }
}

const mount = document.getElementById("app");
if (mount) {
  void bootstrap(mount);
}
