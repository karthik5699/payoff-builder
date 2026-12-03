export type OptionType = "call" | "put";
export type DrawMode = "net_pnl" | "gross_payoff";
export type QuoteSide = "ask" | "bid";
export type ChainDataMode =
  | "live_quotes"
  | "delayed_quotes"
  | "nse_snapshot"
  | "modelled_spot_vix"
  | "synthetic";

export interface ContractConfig {
  symbol: string;
  display_name: string;
  exchange: string;
  currency: string;
  exercise_style: "european";
  lot_size: number;
  strike_step: number;
  tick_size: number;
  as_of_date: string;
  notes?: string;
}

export interface SyntheticChainConfig {
  spot: number;
  risk_free_rate: number;
  dividend_yield: number;
  days_to_expiry: number;
  base_iv: number;
  skew_per_10pct_otm: number;
  smile_curvature: number;
  window_pct: number;
  base_spread_pct: number;
  min_spread_ticks: number;
  futures_spread_ticks: number;
}

export interface NiftyAppConfig {
  schema_version: string;
  contract: ContractConfig;
  proposed_defaults: {
    status: string;
    draw_mode: DrawMode;
    max_legs: number;
    allow_short_options: boolean;
    allow_linear_leg: boolean;
    window_pct_around_spot: number;
    synthetic_chain: SyntheticChainConfig;
  };
}

export interface OptionQuote {
  strike: number;
  call_bid: number;
  call_ask: number;
  put_bid: number;
  put_ask: number;
  call_oi: number;
  call_volume: number;
  put_oi: number;
  put_volume: number;
}

export interface OptionChain {
  contract: ContractConfig;
  spot: number;
  forward: number;
  futures_bid: number;
  futures_ask: number;
  expiry_date: string;
  as_of_date: string;
  quotes: OptionQuote[];
  is_synthetic: boolean;
  source_note: string;
  schema_version?: string;
  updated_at?: string;
  data_mode?: ChainDataMode | string;
}

export interface ControlNode {
  id: string;
  strike: number;
  value: number;
  isSpotAnchor?: boolean;
}

export interface FittedLeg {
  instrument: "call" | "put" | "linear";
  label: string;
  strike: number;
  side: "BUY" | "SELL";
  lots: number;
  signed_lots: number;
  units: number;
  entry_price: number;
  quote_side: QuoteSide;
  cashflow: number;
}

export interface KinkPoint {
  strike: number;
  gross_payoff: number;
  net_pnl: number;
  slope_left: number;
  slope_right: number;
  slope_change: number;
}

export interface TailAnalysis {
  left_tail_slope: number;
  right_tail_slope: number;
  gross_payoff_at_zero: number;
  net_pnl_at_zero: number;
  left_tail_adverse: boolean;
  right_tail_unbounded_loss: boolean;
  right_tail_unbounded_profit: boolean;
  warnings: string[];
}

export interface WindowSummary {
  s_min: number;
  s_max: number;
  window_min_net_pnl: number;
  window_max_net_pnl: number;
  global_loss_exceeds_window: boolean;
  note: string;
}

export interface BasketAnalysisDTO {
  lot_size: number;
  currency: string;
  cash_offset: number;
  cost: {
    option_premium_net: number;
    cash_offset_cost: number;
    estimated_charges: number;
    total_entry_cost: number;
  };
  kinks: KinkPoint[];
  tails: TailAnalysis;
  min_net_pnl: number | "infinity" | "-infinity";
  max_net_pnl: number | "infinity" | "-infinity";
  max_loss: number | "infinity" | "-infinity";
  max_profit: number | "infinity" | "-infinity";
  is_max_loss_unlimited: boolean;
  is_max_profit_unlimited: boolean;
  break_evens: number[];
  window_summary: WindowSummary | null;
  requires_margin: boolean;
}

export interface FitRequest {
  spot_grid: number[];
  target_values: number[];
  mode: DrawMode;
  max_legs: number;
  allow_short_options: boolean;
  allow_linear_leg: boolean;
  max_net_debit: number | null;
  max_loss: number | null;
  forbid_unlimited_loss: boolean;
  contract_overrides?: Partial<Pick<ContractConfig, "lot_size" | "strike_step" | "tick_size">>;
  time_limit_seconds?: number;
}

export interface FitResponse {
  success: boolean;
  feasible: boolean;
  is_optimal: boolean;
  status_message: string;
  infeasibility_reason: string | null;
  mode: DrawMode;
  spot_grid: number[];
  target_values: number[];
  fitted_values: number[] | null;
  mae: number | null;
  weighted_mae: number | null;
  max_abs_error: number | null;
  solve_time_seconds: number;
  candidate_strike_count: number;
  margin_computed: boolean;
  margin_note: string;
  disclaimer: string;
  legs: FittedLeg[];
  analysis: BasketAnalysisDTO | null;
  solver_backend?: "python-highs" | "wasm-highs" | "fast-preview";
}

export interface AchievableMoveResult {
  accepted: boolean;
  blocked: boolean;
  blockReason: string | null;
  nodes: ControlNode[];
  fit: FitResponse;
}

export const ANALYSIS_DISCLAIMER =
  "Analysis only. Not investment advice, not an executable order, and not a claim of positive expected value.";
