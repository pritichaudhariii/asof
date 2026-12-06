from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import pytest

from asof import report
from asof.cli import main
from asof.experiment import Split, run
from asof.sim.payments import SimConfig, SimData, simulate


def test_simulation_is_deterministic(world: SimData) -> None:
    again = simulate(world.config)
    pd.testing.assert_frame_equal(world.transactions, again.transactions)
    pd.testing.assert_frame_equal(world.chargebacks, again.chargebacks)
    other = simulate(SimConfig(seed=4, cards=300, merchants=60, days=45))
    assert len(other.transactions) != len(world.transactions)


def test_simulated_world_obeys_its_own_clocks(world: SimData) -> None:
    txns, disputes = world.transactions, world.chargebacks
    assert txns["event_id"].is_unique and txns["event_time"].is_monotonic_increasing
    assert (txns["available_time"] > txns["event_time"]).all()
    assert 0.003 < txns["is_fraud"].mean() < 0.03
    fraud_ids = set(txns.loc[txns["is_fraud"], "event_id"])
    assert set(disputes["txn_id"]) <= fraud_ids
    delay = disputes["available_time"] - disputes["event_time"]
    assert delay.min() >= pd.Timedelta(days=1) and delay.max() <= pd.Timedelta(days=60)
    # Some merchants settle in batch: their events arrive hours after they happen.
    assert ((txns["available_time"] - txns["event_time"]) > pd.Timedelta(hours=1)).mean() > 0.02


@pytest.fixture(scope="module")
def result() -> dict[str, object]:
    return run(SimConfig(seed=5, cards=500, merchants=80, days=70), Split(20, 25, 10))


def test_experiment_supports_its_claims(result: dict) -> None:  # type: ignore[type-arg]
    modes = {m["mode"]: m for m in result["modes"]}
    assert list(modes) == ["correct", "event_time", "snapshot"]
    assert modes["correct"]["audit"]["rows_wrong"] == 0
    assert modes["event_time"]["audit"]["rows_wrong"] > 0
    assert modes["snapshot"]["audit"]["rows_wrong"] > 0
    assert result["production"]["skew"]["rows_mismatched"] == 0
    # The leak is the label: with event-time joins most fraud rows already "know" a dispute.
    leaky = modes["event_time"]["fraud_rows_with_known_chargeback_training"]
    assert leaky > 5 * result["production"]["fraud_rows_with_known_chargeback"]
    for fault in result["skew_faults"]:
        assert fault["guard_off"]["rows_mismatched"] > 0
    assert result["skew_faults"][0]["guard_on"]["rows_mismatched"] == 0
    json.dumps(result)


def test_report_renders(result: dict, tmp_path: Path) -> None:  # type: ignore[type-arg]
    text = report.render_markdown(result, "results.svg")
    assert "| point-in-time (event time and availability) |" in text
    assert "![" in text and "Train/serve skew" in text
    root = ET.fromstring(report.render_chart(result))
    assert root.tag.endswith("svg")
    assert sum(1 for el in root.iter() if el.tag.endswith("rect")) >= 9


def test_cli_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data = tmp_path / "data"
    assert main(["simulate", "--out", str(data), "--cards", "200", "--days", "40"]) == 0
    good, bad = str(tmp_path / "good.parquet"), str(tmp_path / "bad.parquet")
    assert main(["build", "--data", str(data), "--out", good]) == 0
    assert main(["build", "--data", str(data), "--mode", "event_time", "--out", bad]) == 0
    assert main(["audit", good, "--data", str(data)]) == 0
    assert main(["audit", bad, "--data", str(data), "--json"]) == 1
    assert main(["skew", "--data", str(data), "--last", "500"]) == 0
    capsys.readouterr()

    dispute = pd.read_parquet(data / "chargebacks.parquet").iloc[0]
    at = (dispute["event_time"] + pd.Timedelta(hours=1)).isoformat()
    args = ["explain", "--data", str(data), "--key", dispute["card_id"], "--at", at]
    assert main([*args, "--feature", "card_chargebacks_30d"]) == 0
    assert "1 events in the window, 0 known at prediction time" in capsys.readouterr().out
    assert main([*args, "--feature", "nope"]) == 2


def test_cli_experiment_report_and_check(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "experiment.json"
    assert main(["experiment", "--out", str(out), "--cards", "400", "--days", "120"]) == 0
    md, chart = tmp_path / "RESULTS.md", tmp_path / "results.svg"
    assert main(["report", str(out), "--out", str(md), "--chart", str(chart)]) == 0
    assert "(results.svg)" in md.read_text() and chart.read_text().startswith("<svg")
    assert main(["check", str(out), "--against", str(out)]) == 0

    broken = json.loads(out.read_text())
    broken["production"]["skew"]["rows_mismatched"] = 3
    broken["modes"][0]["validation_ap"] += 0.2
    bad = tmp_path / "broken.json"
    bad.write_text(json.dumps(broken))
    capsys.readouterr()
    assert main(["check", str(bad), "--against", str(out)]) == 1
    printed = capsys.readouterr().out
    assert "disagrees with the offline engine" in printed and "CHECK FAILED" in printed
