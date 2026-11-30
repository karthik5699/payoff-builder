"""Stage 4 local HTTP server exposing the Stage 0-3 Python engine and static web UI.

Uses only the Python standard library (`http.server`) so no extra web framework
dependencies are required. Serves `web/dist` if built, plus JSON endpoints:
- GET  /api/bootstrap
- POST /api/fit
"""

from __future__ import annotations

from dataclasses import asdict
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
from typing import Any

from payoff_builder.config import (
    AppConfig,
    ChargesConfig,
    ContractConfig,
    LiquidityFilterConfig,
    default_nifty50_config_path,
    load_app_config,
)
from payoff_builder.fitter_milp import MILPFitOptions, MILPFitResult, fit_integer_milp
from payoff_builder.models import OptionChain, TargetCurve
from payoff_builder.synthetic import generate_synthetic_chain
from payoff_builder.validation import ValidationError


def _clean_json_number(val: float | None) -> float | str | None:
    if val is None:
        return None
    if isinstance(val, float):
        if math.isinf(val):
            return "infinity" if val > 0 else "-infinity"
        if math.isnan(val):
            return None
    return val


def serialize_chain(chain: OptionChain) -> dict[str, Any]:
    return {
        "contract": {
            "symbol": chain.contract.symbol,
            "display_name": chain.contract.display_name,
            "exchange": chain.contract.exchange,
            "currency": chain.contract.currency,
            "exercise_style": chain.contract.exercise_style,
            "lot_size": chain.contract.lot_size,
            "strike_step": chain.contract.strike_step,
            "tick_size": chain.contract.tick_size,
            "as_of_date": chain.contract.as_of_date.isoformat(),
            "notes": chain.contract.notes,
        },
        "spot": chain.spot,
        "forward": chain.forward,
        "futures_bid": chain.futures_bid,
        "futures_ask": chain.futures_ask,
        "expiry_date": chain.expiry_date.isoformat(),
        "as_of_date": chain.as_of_date.isoformat(),
        "is_synthetic": chain.is_synthetic,
        "source_note": chain.source_note,
        "quotes": [asdict(q) for q in chain.quotes],
    }


def serialize_fit_result(res: MILPFitResult) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "success": res.success,
        "feasible": res.feasible,
        "is_optimal": res.is_optimal,
        "status_message": res.status_message,
        "infeasibility_reason": res.infeasibility_reason,
        "mode": res.mode,
        "spot_grid": list(res.spot_grid),
        "target_values": list(res.target_values),
        "fitted_values": list(res.fitted_values) if res.fitted_values is not None else None,
        "mae": _clean_json_number(res.mae),
        "weighted_mae": _clean_json_number(res.weighted_mae),
        "max_abs_error": _clean_json_number(res.max_abs_error),
        "solve_time_seconds": round(res.solve_time_seconds, 4),
        "candidate_strike_count": res.candidate_strike_count,
        "margin_computed": res.margin_computed,
        "margin_note": res.margin_note,
        "disclaimer": res.disclaimer,
        "legs": [],
        "analysis": None,
    }

    if res.basket is not None and res.analysis is not None:
        lot = res.basket.contract.lot_size
        legs: list[dict[str, Any]] = []
        for leg in res.basket.option_legs:
            legs.append(
                {
                    "instrument": "call" if leg.option_type == "call" else "put",
                    "label": f"{res.basket.contract.symbol} {int(leg.strike)} {'CE' if leg.option_type == 'call' else 'PE'}",
                    "strike": leg.strike,
                    "side": "BUY" if leg.quantity > 0 else "SELL",
                    "lots": abs(leg.quantity),
                    "signed_lots": leg.quantity,
                    "units": leg.quantity * lot,
                    "entry_price": leg.entry_price,
                    "quote_side": leg.quote_side,
                    "cashflow": -lot * leg.quantity * leg.entry_price,
                }
            )
        for leg in res.basket.linear_legs:
            legs.append(
                {
                    "instrument": "linear",
                    "label": leg.label,
                    "strike": leg.entry_price,
                    "side": "BUY" if leg.quantity > 0 else "SELL",
                    "lots": abs(leg.quantity),
                    "signed_lots": leg.quantity,
                    "units": leg.quantity * lot,
                    "entry_price": leg.entry_price,
                    "quote_side": leg.quote_side,
                    "cashflow": 0.0,
                }
            )
        legs.sort(key=lambda item: (item["instrument"] == "linear", item["strike"], item["instrument"]))
        payload["legs"] = legs

        a = res.analysis
        payload["analysis"] = {
            "lot_size": lot,
            "currency": res.basket.contract.currency,
            "cash_offset": res.basket.cash_offset,
            "cost": {
                "option_premium_net": a.cost.option_premium_net,
                "cash_offset_cost": a.cost.cash_offset_cost,
                "estimated_charges": a.cost.estimated_charges,
                "total_entry_cost": a.cost.total_entry_cost,
            },
            "kinks": [asdict(k) for k in a.kinks],
            "tails": {
                "left_tail_slope": a.tails.left_tail_slope,
                "right_tail_slope": a.tails.right_tail_slope,
                "gross_payoff_at_zero": a.tails.gross_payoff_at_zero,
                "net_pnl_at_zero": a.tails.net_pnl_at_zero,
                "left_tail_adverse": a.tails.left_tail_adverse,
                "right_tail_unbounded_loss": a.tails.right_tail_unbounded_loss,
                "right_tail_unbounded_profit": a.tails.right_tail_unbounded_profit,
                "warnings": list(a.tails.warnings),
            },
            "min_net_pnl": _clean_json_number(a.min_net_pnl),
            "max_net_pnl": _clean_json_number(a.max_net_pnl),
            "max_loss": _clean_json_number(a.max_loss),
            "max_profit": _clean_json_number(a.max_profit),
            "is_max_loss_unlimited": a.is_max_loss_unlimited,
            "is_max_profit_unlimited": a.is_max_profit_unlimited,
            "break_evens": list(a.break_evens),
            "window_summary": asdict(a.window_summary) if a.window_summary is not None else None,
            "requires_margin": res.basket.requires_margin,
        }

    return payload


def handle_fit_request(body: dict[str, Any], app_config: AppConfig) -> dict[str, Any]:
    """Process a JSON `/api/fit` request using the Stage 0-3 Python engine."""
    contract_overrides = body.get("contract_overrides") or {}
    contract: ContractConfig = app_config.contract.with_overrides(
        lot_size=contract_overrides.get("lot_size"),
        strike_step=contract_overrides.get("strike_step"),
        tick_size=contract_overrides.get("tick_size"),
    )
    chain = generate_synthetic_chain(contract, app_config.proposed_defaults.synthetic_chain)

    target = TargetCurve(
        spot_grid=tuple(float(x) for x in body["spot_grid"]),
        target_values=tuple(float(y) for y in body["target_values"]),
        mode=body.get("mode", "net_pnl"),
    )

    lf_raw = body.get("liquidity_filters")
    lf = (
        LiquidityFilterConfig(
            min_open_interest=int(lf_raw.get("min_open_interest", 0)),
            max_spread_pct=lf_raw.get("max_spread_pct"),
            max_spread_abs=lf_raw.get("max_spread_abs"),
        )
        if lf_raw
        else None
    )

    opts = MILPFitOptions(
        max_legs=int(body.get("max_legs", app_config.proposed_defaults.max_legs)),
        min_legs=int(body.get("min_legs", 0)),
        max_net_debit=float(body["max_net_debit"]) if body.get("max_net_debit") is not None else None,
        max_loss=float(body["max_loss"]) if body.get("max_loss") is not None else None,
        forbid_unlimited_loss=bool(body.get("forbid_unlimited_loss", False)),
        allow_short_options=bool(body.get("allow_short_options", True)),
        allow_linear_leg=bool(body.get("allow_linear_leg", False)),
        weighting=body.get("weighting", "spot_gaussian"),
        liquidity_filters=lf,
        charges=ChargesConfig.zero(contract.as_of_date),
        strike_padding_steps=int(body.get("strike_padding_steps", 3)),
        otm_band_steps=int(body.get("otm_band_steps", 4)),
        time_limit_seconds=float(body.get("time_limit_seconds", 1.5)),
    )

    result = fit_integer_milp(chain, target, opts)
    return serialize_fit_result(result)


def make_handler(app_config: AppConfig, static_dir: Path):
    class PayoffBuilderHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, directory=str(static_dir), **kwargs)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, data: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
            encoded = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(encoded)

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                index_file = static_dir / "index.html"
                if index_file.exists():
                    html = index_file.read_text(encoding="utf-8").replace(
                        "</head>",
                        '  <meta name="payoff-api" content="enabled" />\n  </head>',
                        1,
                    )
                    encoded = html.encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(encoded)))
                    self.end_headers()
                    self.wfile.write(encoded)
                    return
            if self.path == "/api/bootstrap":
                chain = generate_synthetic_chain(
                    app_config.contract,
                    app_config.proposed_defaults.synthetic_chain,
                )
                self._send_json(
                    {
                        "engine": "python-highs",
                        "chain": serialize_chain(chain),
                        "proposed_defaults": {
                            "draw_mode": app_config.proposed_defaults.draw_mode,
                            "max_legs": app_config.proposed_defaults.max_legs,
                            "allow_short_options": app_config.proposed_defaults.allow_short_options,
                            "allow_linear_leg": False,
                            "window_pct_around_spot": app_config.proposed_defaults.window_pct_around_spot,
                        },
                    }
                )
                return
            super().do_GET()

        def do_POST(self) -> None:
            if self.path == "/api/fit":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                try:
                    body = json.loads(raw.decode("utf-8"))
                    response = handle_fit_request(body, app_config)
                    self._send_json(response)
                except (ValidationError, ValueError, KeyError) as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

    return PayoffBuilderHandler


def run_server(host: str = "127.0.0.1", port: int = 8765) -> None:
    app_config = load_app_config(default_nifty50_config_path())
    static_dir = Path(__file__).resolve().parents[2] / "web" / "dist"
    static_dir.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((host, port), make_handler(app_config, static_dir))
    print(f"Payoff Builder running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    run_server()
