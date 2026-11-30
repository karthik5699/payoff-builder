"""Stage 4 API handler tests (contract overrides, fit serialization, error handling)."""

from __future__ import annotations

import numpy as np
import pytest

from payoff_builder.config import default_nifty50_config_path, load_app_config
from payoff_builder.server import handle_fit_request


def test_api_fit_handler_returns_legs_and_analysis() -> None:
    cfg = load_app_config(default_nifty50_config_path())
    grid = np.linspace(23250.0, 25750.0, 26).tolist()
    # Bullish spread shape around 24,500
    target_y = [float(np.clip((s - 24500.0) * 65.0, -10_000.0, 15_000.0)) for s in grid]

    resp = handle_fit_request(
        {
            "spot_grid": grid,
            "target_values": target_y,
            "mode": "net_pnl",
            "max_legs": 4,
            "allow_short_options": True,
            "allow_linear_leg": False,
        },
        cfg,
    )
    assert resp["success"] is True
    assert resp["feasible"] is True
    assert resp["margin_computed"] is False
    assert "Margin not computed" in resp["margin_note"]
    assert len(resp["legs"]) <= 4
    assert resp["analysis"] is not None
    assert resp["analysis"]["lot_size"] == 65
    for leg in resp["legs"]:
        assert isinstance(leg["lots"], int) and leg["lots"] > 0
        assert leg["quote_side"] == ("ask" if leg["side"] == "BUY" else "bid")


def test_api_fit_respects_lot_size_override() -> None:
    cfg = load_app_config(default_nifty50_config_path())
    grid = np.linspace(23500.0, 25500.0, 21).tolist()
    target_y = [float(max(s - 24500.0, 0.0) * 75.0 - 15_000.0) for s in grid]

    resp = handle_fit_request(
        {
            "spot_grid": grid,
            "target_values": target_y,
            "max_legs": 2,
            "contract_overrides": {"lot_size": 75},
        },
        cfg,
    )
    assert resp["success"] is True
    assert resp["analysis"]["lot_size"] == 75
    for leg in resp["legs"]:
        assert abs(leg["units"]) == leg["lots"] * 75
