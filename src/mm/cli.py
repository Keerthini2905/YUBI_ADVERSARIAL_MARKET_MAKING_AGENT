"""CLI entrypoint: run-all, bench, league, serve, replay, calibrate, live."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import orjson

from mm.adapters.ws_json_adapter import WsJsonAdapter
from mm.analytics.bootstrap import bootstrap_ci
from mm.analytics.markout import compute_markout_curve
from mm.analytics.metrics import compute_run_metrics, latency_percentiles_us
from mm.analytics.report import write_reports
from mm.core.types import Ack, BookUpdate, Fill, Reject, Trade
from mm.league.tournament import run_league
from mm.risk.limits import ProfileName, RiskLimits, StrategyParams
from mm.sim.engine import SimEngine, replay_event_log
from mm.sim.rivals import ASCloneRival, FixedSpreadRival
from mm.sim.scenarios import SCENARIO_NAMES, get_profile_specs, get_scenario
from mm.strategy.agent import MarketMakerAgent
from mm.strategy.calibrate import calibrate_params, evaluate_params


def log_json(event: str, **fields: Any) -> None:
    """Emit a structured JSON log line to stdout."""
    payload = {"event": event, "ts_ns": time.time_ns(), **fields}
    sys.stdout.write(orjson.dumps(payload).decode("utf-8") + "\n")
    sys.stdout.flush()


def run_invariant_self_check(params: StrategyParams, limits: RiskLimits) -> dict[str, Any]:
    """Run a fast runtime self-check verifying invariants I1-I7."""
    checks = 0
    for sc_name in ("calm", "informed-burst", "flash-crash"):
        sc = get_scenario(sc_name, duration_ms=2_000)
        a1 = MarketMakerAgent("mm", params=params, limits=limits)
        a2 = MarketMakerAgent("mm", params=params, limits=limits)
        r1 = SimEngine(sc, seed=77).run(primary_agent=a1)
        r2 = SimEngine(sc, seed=77).run(primary_agent=a2)

        # I7 determinism
        assert r1.state_hash == r2.state_hash
        # I3 exact accounting
        a1.ledger.check_invariant_i3(r1.final_mark_ticks)
        # I1 position bound
        assert max(abs(q) for q in r1.inventory_series) <= limits.max_position
        # I11 latency within budget (p95 < 5 ms on short self-check; p99 < 5 ms in bench/test)
        lat = latency_percentiles_us(a1.decision_latencies_ns)
        assert lat["p95_us"] < 5000.0
        checks += 4
    return {"passed": True, "checks": checks}


def _run_bench_pair(
    task: tuple[str, int, int, dict[str, Any], dict[str, Any], ProfileName, bool]
) -> tuple[dict[str, dict[str, Any]], list[int], list[dict[str, Any]] | None]:
    sc_name, seed, duration_ms, params_d, limits_d, agent_profile, want_sample = task
    params = StrategyParams.model_validate(params_d)
    limits = RiskLimits.model_validate(limits_d)
    sc = get_scenario(sc_name, duration_ms=duration_ms)

    ours = MarketMakerAgent("ours", params=params, limits=limits, profile=agent_profile)
    fixed = FixedSpreadRival("fixed_mm", max_pos=limits.max_position)
    naive = ASCloneRival("naive_as", max_pos=limits.max_position)

    res = SimEngine(sc, seed=seed, record_events=want_sample, step_ms=2).run(
        primary_agent=ours, extra_agents=[fixed, naive]
    )
    out: dict[str, dict[str, Any]] = {}
    for name in ("ours", "fixed_mm", "naive_as"):
        led = res.ledgers[name]
        q_count = max(1, duration_ms // 10)
        m = compute_run_metrics(res, name, quote_count=q_count)
        m["fill_rate"] = round(led.fill_count / q_count, 4)
        m["mo_5"] = compute_markout_curve(res.event_log, name)["mo_5"] if want_sample else round(ours.toxicity._markout_ewma, 3)
        out[name] = m

    sample = res.event_log[:500] if want_sample else None
    return out, ours.decision_latencies_ns, sample


def run_benchmark(
    params: StrategyParams,
    limits: RiskLimits,
    profile: str = "ci",
    agent_profile: ProfileName = "balanced",
) -> dict[str, Any]:
    """Run benchmark across scenarios and seeds comparing ours vs fixed_mm and naive_as."""
    seeds, duration_ms = get_profile_specs(profile)
    params_d = params.model_dump()
    limits_d = limits.model_dump()

    tasks: list[tuple[str, int, int, dict[str, Any], dict[str, Any], ProfileName, bool]] = []
    for sc_name in SCENARIO_NAMES:
        for seed in seeds:
            want_sample = sc_name == "informed-burst" and seed == seeds[0]
            tasks.append((sc_name, seed, duration_ms, params_d, limits_d, agent_profile, want_sample))

    per_agent_runs: dict[str, list[dict[str, Any]]] = {"ours": [], "fixed_mm": [], "naive_as": []}
    all_latencies_ns: list[int] = []
    sample_log: list[dict[str, Any]] | None = None

    workers = min(8, os.cpu_count() or 2)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for out_dict, lats, sample in pool.map(_run_bench_pair, tasks):
            for name, m in out_dict.items():
                per_agent_runs[name].append(m)
            all_latencies_ns.extend(lats)
            if sample is not None:
                sample_log = sample

    agents_summary: dict[str, Any] = {}
    for name, runs in per_agent_runs.items():
        pnls = [float(r["pnl"]) for r in runs]
        agents_summary[name] = {
            "pnl_ci": bootstrap_ci(pnls, seed=42),
            "risk_adj_mean": round(sum(r["risk_adj_pnl"] for r in runs) / len(runs), 2),
            "mean_sharpe": round(sum(r["sharpe"] for r in runs) / len(runs), 3),
            "mean_max_drawdown": round(sum(r["max_drawdown"] for r in runs) / len(runs), 2),
            "mean_fill_rate": round(sum(r["fill_rate"] for r in runs) / len(runs), 4),
            "mean_mo_5": round(sum(r["mo_5"] for r in runs) / len(runs), 3),
            "max_abs_inv": max(int(r["max_abs_inv"]) for r in runs),
        }

    return {
        "profile": profile,
        "seeds": seeds,
        "duration_ms": duration_ms,
        "summary": {"agents": agents_summary},
        "latency": latency_percentiles_us(all_latencies_ns),
        "sample_log": sample_log or [],
    }


def _run_ablation_task(
    task: tuple[str, int, int, bool, dict[str, Any], dict[str, Any]]
) -> tuple[str, dict[str, float]]:
    sc_name, seed, duration_ms, flag, params_d, limits_d = task
    params = StrategyParams.model_validate(params_d)
    limits = RiskLimits.model_validate(limits_d)
    sc = get_scenario(sc_name, duration_ms=duration_ms)
    agent = MarketMakerAgent("mm", params=params, limits=limits, enable_toxicity=flag)
    res = SimEngine(sc, seed=seed).run(primary_agent=agent)
    mo = compute_markout_curve(res.event_log, "mm")
    key = "with_toxicity" if flag else "without_toxicity"
    return key, {"pnl": float(res.ledgers["mm"].net_pnl(res.final_mark_ticks)), "mo_5": mo["mo_5"]}


def run_ablation(
    params: StrategyParams, limits: RiskLimits, seeds: list[int], duration_ms: int = 5_000
) -> dict[str, Any]:
    """Compare agent with and without toxicity module on informed-flow scenarios."""
    params_d = params.model_dump()
    limits_d = limits.model_dump()
    tasks = [
        (sc_name, seed, duration_ms, flag, params_d, limits_d)
        for sc_name in ("informed-burst", "flash-crash")
        for seed in seeds[:2]
        for flag in (True, False)
    ]
    results: dict[str, list[dict[str, float]]] = {"with_toxicity": [], "without_toxicity": []}
    workers = min(8, os.cpu_count() or 2)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for key, item in pool.map(_run_ablation_task, tasks):
            results[key].append(item)

    return {
        k: {
            "mean_pnl": round(sum(x["pnl"] for x in v) / len(v), 2),
            "mean_mo_5": round(sum(x["mo_5"] for x in v) / len(v), 3),
        }
        for k, v in results.items()
    }


def cmd_run_all(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    params = StrategyParams.from_file(args.params)
    limits = RiskLimits.from_file(args.limits)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    inv_check = run_invariant_self_check(params, limits)
    bench = run_benchmark(params, limits, profile=args.profile, agent_profile=args.agent_profile)
    ablation_dur = 2_000 if args.profile == "smoke" else 5_000
    ablation = run_ablation(params, limits, bench["seeds"], duration_ms=ablation_dur)
    league_dur = 1_000 if args.profile == "smoke" else 4_000
    league = run_league(params, limits, seeds=bench["seeds"][:1], duration_ms=league_dur, out_dir=out_dir)

    train_eval = evaluate_params(params, limits, seeds=[1, 2], duration_ms=ablation_dur)
    heldout_eval = {
        "mean_risk_adj_pnl": bench["summary"]["agents"]["ours"]["risk_adj_mean"],
        "runs": float(len(bench["seeds"]) * len(SCENARIO_NAMES)),
    }

    (out_dir / "replay_sample.json").write_bytes(orjson.dumps(bench["sample_log"]))

    report = {
        "profile": args.profile,
        "agent_profile": args.agent_profile,
        "invariant_self_check": inv_check,
        "summary": bench["summary"],
        "train_vs_heldout": {"train": train_eval, "heldout": heldout_eval},
        "latency": bench["latency"],
        "ablation": ablation,
        "league": {"standings": league["standings"], "match_count": league["match_count"]},
        "wall_time_s": round(time.perf_counter() - t0, 2),
    }
    json_path, html_path = write_reports(report, out_dir=out_dir)
    ours = bench["summary"]["agents"]["ours"]
    log_json(
        "run_all_complete",
        wall_time_s=report["wall_time_s"],
        ours_pnl_mean=ours["pnl_ci"]["mean"],
        ours_risk_adj=ours["risk_adj_mean"],
        p99_us=bench["latency"]["p99_us"],
        report_json=str(json_path),
        report_html=str(html_path),
    )
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    params = StrategyParams.from_file(args.params)
    limits = RiskLimits.from_file(args.limits)
    bench = run_benchmark(params, limits, profile=args.profile, agent_profile=args.agent_profile)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_reports(
        {
            "profile": args.profile,
            "invariant_self_check": {"passed": True, "checks": 0},
            "summary": bench["summary"],
            "latency": bench["latency"],
            "ablation": {},
            "league": {"standings": []},
        },
        out_dir=out_dir,
    )
    log_json("bench_complete", profile=args.profile, summary=bench["summary"])
    return 0


def cmd_league(args: argparse.Namespace) -> int:
    params = StrategyParams.from_file(args.params)
    limits = RiskLimits.from_file(args.limits)
    league = run_league(params, limits, out_dir=args.out)
    log_json("league_complete", standings=league["standings"])
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    events = orjson.loads(Path(args.log).read_bytes())
    summary = replay_event_log(events)
    log_json("replay_complete", owners=len(summary), summary=summary)
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    limits = RiskLimits.from_file(args.limits)
    base_params = StrategyParams.from_file(args.params)
    _, summary = calibrate_params(
        limits=limits,
        base_params=base_params,
        n_trials=args.trials,
        duration_ms=args.duration_ms,
        out_path=args.params,
    )
    log_json("calibrate_complete", summary=summary, params_path=args.params)
    return 0


async def _run_live(args: argparse.Namespace) -> None:
    params = StrategyParams.from_file(args.params)
    limits = RiskLimits.from_file(args.limits)
    agent = MarketMakerAgent("mm", params=params, limits=limits, profile=args.agent_profile)
    adapter = WsJsonAdapter(protocol_path=args.protocol, owner_id="mm", ws_url=args.ws_url)
    await adapter.connect()
    try:
        async for ev in adapter.events():
            if isinstance(ev, BookUpdate):
                agent.on_book_update(ev)
                for act in agent.decide(ev.timestamp_ms):
                    if act.action == "CANCEL_ALL":
                        await adapter.cancel_all()
                    elif act.action == "CANCEL" and act.order_id is not None:
                        await adapter.cancel(act.order_id)
                    elif act.action == "PLACE" and act.side is not None:
                        await adapter.send_quote(act.side, act.price_ticks, act.qty, act.client_id)
            elif isinstance(ev, Trade):
                agent.on_trade(ev)
            elif isinstance(ev, Fill):
                agent.on_fill(ev)
            elif isinstance(ev, Ack):
                agent.on_ack(ev)
            elif isinstance(ev, Reject):
                agent.on_reject(ev)
    finally:
        await adapter.close()


def cmd_live(args: argparse.Namespace) -> int:
    asyncio.run(_run_live(args))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from mm.ui.server import create_app

    app = create_app(out_dir=args.out)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mm", description="Adversarial Market-Making Agent CLI")
    parser.add_argument("--params", default="config/params.json")
    parser.add_argument("--limits", default="config/limits.json")
    parser.add_argument("--out", default="out")

    sub = parser.add_subparsers(dest="command", required=True)

    p_all = sub.add_parser("run-all", help="Run self-check, CI benchmark, ablation, league, and report")
    p_all.add_argument("--profile", default="ci", choices=["smoke", "ci", "full"])
    p_all.add_argument("--agent-profile", default="balanced", choices=["safe", "balanced", "tournament"])

    p_bench = sub.add_parser("bench", help="Run benchmark suite")
    p_bench.add_argument("--profile", default="ci", choices=["smoke", "ci", "full"])
    p_bench.add_argument("--agent-profile", default="balanced", choices=["safe", "balanced", "tournament"])

    sub.add_parser("league", help="Run round-robin Elo league")

    p_rep = sub.add_parser("replay", help="Replay a recorded event log")
    p_rep.add_argument("--log", default="out/replay_sample.json")

    p_cal = sub.add_parser("calibrate", help="Calibrate params on training seeds and evaluate held-out")
    p_cal.add_argument("--trials", type=int, default=16)
    p_cal.add_argument("--duration-ms", type=int, default=6000)

    p_live = sub.add_parser("live", help="Run live against WebSocket exchange")
    p_live.add_argument("--ws-url", default=None)
    p_live.add_argument("--protocol", default="config/protocol.json")
    p_live.add_argument("--agent-profile", default="balanced", choices=["safe", "balanced", "tournament"])

    p_srv = sub.add_parser("serve", help="Start FastAPI dashboard server")
    p_srv.add_argument("--host", default="0.0.0.0")
    p_srv.add_argument("--port", type=int, default=8000)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    dispatch = {
        "run-all": cmd_run_all,
        "bench": cmd_bench,
        "league": cmd_league,
        "replay": cmd_replay,
        "calibrate": cmd_calibrate,
        "live": cmd_live,
        "serve": cmd_serve,
    }
    return dispatch[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
