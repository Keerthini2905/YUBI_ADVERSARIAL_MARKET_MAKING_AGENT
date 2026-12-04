"""Smoke test for CLI run-all, replay, and report generation."""

from pathlib import Path

import orjson

from mm.cli import main


def test_cli_run_all_smoke_and_replay(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    rc = main(["--out", str(out_dir), "run-all", "--profile", "smoke"])
    assert rc == 0

    report_json = out_dir / "report.json"
    report_html = out_dir / "report.html"
    league_json = out_dir / "league.json"
    replay_sample = out_dir / "replay_sample.json"

    assert report_json.exists()
    assert report_html.exists()
    assert league_json.exists()
    assert replay_sample.exists()

    data = orjson.loads(report_json.read_bytes())
    assert data["invariant_self_check"]["passed"] is True
    assert "ours" in data["summary"]["agents"]
    assert "fixed_mm" in data["summary"]["agents"]
    assert "naive_as" in data["summary"]["agents"]
    assert "with_toxicity" in data["ablation"]
    assert "without_toxicity" in data["ablation"]

    rc_rep = main(["replay", "--log", str(replay_sample)])
    assert rc_rep == 0
