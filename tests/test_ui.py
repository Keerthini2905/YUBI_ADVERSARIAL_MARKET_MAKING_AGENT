"""Tests for FastAPI UI server endpoints and static assets."""

import asyncio
from pathlib import Path

from mm.ui.server import STATIC_DIR, create_app


def test_ui_static_assets_and_palette_constraints() -> None:
    css = (STATIC_DIR / "style.css").read_text(encoding="utf-8")
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")

    # Palette: graphite + amber, no blue
    assert "#14120F" in css
    assert "#E3A13A" in css
    assert "prefers-reduced-motion" in css
    assert (STATIC_DIR / "fonts" / "mono.ttf").exists()
    assert "DEPTH LADDER" in html
    assert "INVENTORY RULER" in html
    assert "/ws/live" in js


def test_ui_app_endpoints(tmp_path: Path) -> None:
    app = create_app(out_dir=tmp_path)
    routes = {r.path: r.endpoint for r in app.routes if hasattr(r, "endpoint")}
    assert "/" in routes
    assert "/api/health" in routes
    assert "/metrics" in routes
    assert "/api/league" in routes
    assert "/api/replay" in routes
    assert "/ws/live" in routes

    health_res = asyncio.run(routes["/api/health"]())
    assert health_res.status_code == 200
    idx_res = asyncio.run(routes["/"]())
    assert idx_res.status_code == 200
    assert b"Adversarial Market-Making Ledger" in idx_res.body
