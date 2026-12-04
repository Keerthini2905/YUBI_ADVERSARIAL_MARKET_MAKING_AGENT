"""FastAPI server for Live simulation stream, League standings, Autopsy replay, and /metrics."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import orjson
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from mm.analytics.metrics import latency_percentiles_us, max_drawdown, sharpe_ratio
from mm.risk.limits import RiskLimits, StrategyParams
from mm.sim.engine import SimEngine, replay_event_log
from mm.sim.scenarios import SCENARIO_NAMES, get_scenario
from mm.strategy.agent import MarketMakerAgent

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(
    out_dir: Path | str = "out",
    params_path: Path | str = "config/params.json",
    limits_path: Path | str = "config/limits.json",
) -> FastAPI:
    """Create and configure the FastAPI UI and WebSocket application."""
    app = FastAPI(title="Yubi Problem 3 — Adversarial Market Maker")
    out_path = Path(out_dir)

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        html_file = STATIC_DIR / "index.html"
        return HTMLResponse(html_file.read_text(encoding="utf-8"))

    @app.get("/api/health")
    async def health() -> JSONResponse:
        return JSONResponse({"status": "ok", "scenarios": list(SCENARIO_NAMES)})

    @app.get("/metrics")
    async def metrics() -> JSONResponse:
        report_file = out_path / "report.json"
        if report_file.exists():
            data = orjson.loads(report_file.read_bytes())
            return JSONResponse(data)
        return JSONResponse({"status": "no_report_yet"})

    @app.get("/api/league")
    async def league() -> JSONResponse:
        league_file = out_path / "league.json"
        if league_file.exists():
            return JSONResponse(orjson.loads(league_file.read_bytes()))
        return JSONResponse({"standings": [], "match_count": 0})

    @app.get("/api/replay")
    async def replay_frames(limit: int = 400) -> JSONResponse:
        replay_file = out_path / "replay_sample.json"
        if not replay_file.exists():
            return JSONResponse({"frames": [], "summary": {}})
        events = orjson.loads(replay_file.read_bytes())[:limit]
        summary = replay_event_log(events)
        return JSONResponse({"events": events, "summary": summary})

    @app.websocket("/ws/live")
    async def ws_live(websocket: WebSocket) -> None:
        await websocket.accept()
        scenario_name = websocket.query_params.get("scenario", "informed-burst")
        if scenario_name not in SCENARIO_NAMES:
            scenario_name = "informed-burst"

        params = StrategyParams.from_file(params_path)
        limits = RiskLimits.from_file(limits_path)
        agent = MarketMakerAgent("mm", params=params, limits=limits)
        sc = get_scenario(scenario_name, duration_ms=15_000)
        sim = SimEngine(sc, seed=101)

        # Step simulation in chunks and stream frames to the browser
        try:
            _, init_ticks, _, _ = sim.fv.step()
            sim._seed_initial_book(init_ticks)
            agents_by_id = {"mm": agent}
            sim._get_ledger("mm")
            pnl_hist: list[int] = []
            last_mark = init_ticks

            for t_ms in range(1, sc.duration_ms + 1):
                for owner_id, action in sim.latency.pop_ready(t_ms):
                    sim._exec_agent_action(t_ms, owner_id, action, agents_by_id)
                _, fair_ticks, regime, jump = sim.fv.step()
                future_move = sim.fv.peek_future_move(5)
                last_mark = fair_ticks
                for cmd in sim.flow.step(t_ms, sim.matching.book, fair_ticks, future_move, jump):
                    sim._exec_cmd(t_ms, cmd, agents_by_id)

                if t_ms % 20 == 0:
                    bids, asks = sim.matching.book.l2_snapshot(depth=8)
                    sim._seq += 1
                    from mm.core.types import BookUpdate

                    upd = BookUpdate(
                        timestamp_ms=t_ms,
                        bids=bids,
                        asks=asks,
                        best_bid=sim.matching.book.best_bid(),
                        best_ask=sim.matching.book.best_ask(),
                        seq=sim._seq,
                    )
                    agent.on_book_update(upd)
                    for action in agent.decide(t_ms):
                        sim.latency.schedule(t_ms, ("mm", action))

                if t_ms % 100 == 0:
                    net = agent.ledger.net_pnl(last_mark)
                    pnl_hist.append(net)
                    bids, asks = sim.matching.book.l2_snapshot(depth=8)
                    resting_orders = sim.matching.book.orders_for_owner("mm")
                    our_bids = [o.price_ticks for o in resting_orders if o.side.value == "BUY"]
                    our_asks = [o.price_ticks for o in resting_orders if o.side.value == "SELL"]
                    lat = latency_percentiles_us(agent.decision_latencies_ns)

                    frame: dict[str, Any] = {
                        "t_ms": t_ms,
                        "scenario": scenario_name,
                        "status": agent.last_status,
                        "regime": regime.value,
                        "mid": sim.matching.book.mid_ticks() or float(last_mark),
                        "bids": bids,
                        "asks": asks,
                        "our_bids": our_bids,
                        "our_asks": our_asks,
                        "pnl": net,
                        "realized": agent.ledger.realized_pnl,
                        "unrealized": agent.ledger.unrealized_pnl(last_mark),
                        "drawdown": max_drawdown(pnl_hist),
                        "sharpe": round(sharpe_ratio(pnl_hist), 2),
                        "fill_rate": round(agent.ledger.fill_count / max(1, t_ms // 20), 3),
                        "markout": round(agent.toxicity._markout_ewma, 3),
                        "pos": agent.ledger.position,
                        "q_max": limits.max_position,
                        "soft_cap": int(limits.max_position * params.soft_limit_ratio),
                        "toxicity": round(agent.toxicity.score, 3),
                        "p99_us": lat["p99_us"],
                        "tape": list(agent.decision_tape)[:25],
                    }
                    await websocket.send_text(orjson.dumps(frame).decode("utf-8"))
                    await asyncio.sleep(0.03)
        except WebSocketDisconnect:
            return

    return app
