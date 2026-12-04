"""JSON and standalone HTML report generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import orjson


def write_reports(report: dict[str, Any], out_dir: Path | str = "out") -> tuple[Path, Path]:
    """Write out/report.json and standalone out/report.html."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "report.json"
    html_path = out / "report.html"

    json_path.write_bytes(orjson.dumps(report, option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS))
    html_path.write_text(_render_html(report), encoding="utf-8")
    return json_path, html_path


def _render_html(report: dict[str, Any]) -> str:
    summary = report.get("summary", {})
    agents = summary.get("agents", {})
    ablation = report.get("ablation", {})
    tvh = report.get("train_vs_heldout", {})
    league = report.get("league", {})
    latency = report.get("latency", {})
    inv_check = report.get("invariant_self_check", {})

    agent_rows = "".join(
        f"<tr><td>{name}</td>"
        f"<td>{d.get('pnl_ci', {}).get('mean', 0):.2f} "
        f"[{d.get('pnl_ci', {}).get('ci_low', 0):.2f}, {d.get('pnl_ci', {}).get('ci_high', 0):.2f}]</td>"
        f"<td>{d.get('risk_adj_mean', 0):.2f}</td>"
        f"<td>{d.get('mean_sharpe', 0):.2f}</td>"
        f"<td>{d.get('mean_max_drawdown', 0):.1f}</td>"
        f"<td>{d.get('mean_fill_rate', 0):.3f}</td>"
        f"<td>{d.get('max_abs_inv', 0)}</td></tr>"
        for name, d in agents.items()
    )

    league_rows = "".join(
        f"<tr><td>#{i + 1}</td><td>{row['agent']}</td><td>{row['elo']:.1f}</td>"
        f"<td>{row['wins']}-{row['losses']}-{row['draws']}</td><td>{row['mean_pnl']:.1f}</td></tr>"
        for i, row in enumerate(league.get("standings", []))
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Yubi Challenge Problem 3 — Benchmark Report</title>
<style>
  body {{ background:#14120F; color:#EAE3D4; font-family: Georgia, serif; margin: 2rem 3rem; }}
  h1, h2 {{ color:#E3A13A; font-weight: normal; border-bottom: 1px solid #3A342B; padding-bottom: 0.4rem; }}
  table {{ width:100%; border-collapse: collapse; margin: 1rem 0 2rem 0; font-family: ui-monospace, monospace; font-size: 0.9rem; }}
  th, td {{ border-bottom: 1px solid #3A342B; padding: 0.5rem 0.75rem; text-align: left; }}
  th {{ color:#8F8677; }}
  .meta {{ color:#8F8677; font-family: ui-monospace, monospace; font-size: 0.85rem; }}
</style>
</head>
<body>
  <h1>Adversarial Market-Making Agent — Evaluation Report</h1>
  <p class="meta">Profile: {report.get("profile", "ci")} | Invariant self-check: {"PASS" if inv_check.get("passed") else "FAIL"} ({inv_check.get("checks", 0)} checks) | Decision latency p50={latency.get("p50_us", 0)} us, p99={latency.get("p99_us", 0)} us</p>

  <h2>Benchmark vs Baselines</h2>
  <table>
    <thead><tr><th>Agent</th><th>PnL Mean [95% CI]</th><th>Risk-Adj PnL</th><th>Sharpe</th><th>Max DD</th><th>Fill Rate</th><th>Max |Inv|</th></tr></thead>
    <tbody>{agent_rows}</tbody>
  </table>

  <h2>Ablation (Informed Flow: Toxicity ON vs OFF)</h2>
  <p class="meta">With toxicity: mean PnL = {ablation.get("with_toxicity", {}).get("mean_pnl", 0):.2f}, mean markout(+5) = {ablation.get("with_toxicity", {}).get("mean_mo_5", 0):.3f} | Without toxicity: mean PnL = {ablation.get("without_toxicity", {}).get("mean_pnl", 0):.2f}, mean markout(+5) = {ablation.get("without_toxicity", {}).get("mean_mo_5", 0):.3f}</p>

  <h2>Train vs Held-Out Evaluation</h2>
  <p class="meta">Train mean risk-adj PnL: {tvh.get("train", {}).get("mean_risk_adj_pnl", 0):.2f} | Held-out mean risk-adj PnL: {tvh.get("heldout", {}).get("mean_risk_adj_pnl", 0):.2f}</p>

  <h2>League Standings (Elo)</h2>
  <table>
    <thead><tr><th>Rank</th><th>Agent</th><th>Elo</th><th>W-L-D</th><th>Mean PnL</th></tr></thead>
    <tbody>{league_rows}</tbody>
  </table>
</body>
</html>
"""
