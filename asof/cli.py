"""Command line entry point."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from asof import __version__
from asof.definitions import FeatureView, Source, feature_names
from asof.offline import MODES, OfflineStore

DEFAULT_FEATURES = "asof.sim.features:VIEWS"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="asof", description="A point-in-time feature store.")
    parser.add_argument("--version", action="version", version=f"asof {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sim = sub.add_parser("simulate", help="write the simulated payments world as Parquet")
    sim.add_argument("--out", type=Path, required=True)
    _sim_args(sim)
    sim.set_defaults(fn=_simulate)

    build = sub.add_parser("build", help="build a training set")
    _data_args(build)
    build.add_argument("--spine", type=Path, help="Parquet with keys and a ts column")
    build.add_argument("--mode", default="correct", choices=MODES)
    build.add_argument("--snapshot-at", type=datetime.fromisoformat)
    build.add_argument("--out", type=Path, required=True)
    build.set_defaults(fn=_build)

    aud = sub.add_parser("audit", help="exit 1 if a training set is not point-in-time correct")
    aud.add_argument("training", type=Path)
    _data_args(aud)
    aud.add_argument("--json", action="store_true")
    aud.set_defaults(fn=_audit)

    exp = sub.add_parser("explain", help="list the events behind one feature value")
    _data_args(exp)
    exp.add_argument("--feature", required=True)
    exp.add_argument("--key", required=True)
    exp.add_argument("--at", required=True, type=datetime.fromisoformat)
    exp.set_defaults(fn=_explain)

    skew = sub.add_parser("skew", help="exit 1 if served values differ from training values")
    _data_args(skew)
    skew.add_argument("--spine", type=Path)
    skew.add_argument("--last", type=int, default=20_000, help="serve the last N spine rows")
    skew.set_defaults(fn=_skew)

    run = sub.add_parser("experiment", help="run the leakage experiment")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--also-seeds", type=int, nargs="*", default=[], help="repeat the comparison")
    _sim_args(run)
    run.set_defaults(fn=_experiment)

    rep = sub.add_parser("report", help="render an experiment result")
    rep.add_argument("result", type=Path)
    rep.add_argument("--out", type=Path)
    rep.add_argument("--chart", type=Path)
    rep.set_defaults(fn=_report)

    check = sub.add_parser("check", help="exit 1 if a result breaks the release rules")
    check.add_argument("result", type=Path)
    check.add_argument("--against", type=Path, help="a committed result to compare with")
    check.add_argument("--tolerance", type=float, default=0.03)
    check.set_defaults(fn=_check)

    args = parser.parse_args(argv)
    return int(args.fn(args))


def _sim_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--cards", type=int, default=4000)
    parser.add_argument("--days", type=int, default=150)


def _data_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data", type=Path, required=True, help="folder of <source>.parquet")
    parser.add_argument(
        "--features", default=DEFAULT_FEATURES, help="feature views as <module>:<attribute>"
    )


def _config(args: argparse.Namespace) -> Any:
    from asof.sim.payments import SimConfig

    return SimConfig(seed=args.seed, cards=args.cards, days=args.days)


def _views(spec: str) -> tuple[FeatureView, ...]:
    module, _, attribute = spec.partition(":")
    return tuple(getattr(importlib.import_module(module), attribute))


def _sources(views: Sequence[FeatureView]) -> list[Source]:
    return list({view.source.name: view.source for view in views}.values())


def _offline(args: argparse.Namespace, views: Sequence[FeatureView]) -> OfflineStore:
    store = OfflineStore()
    for source in _sources(views):
        store.register(source, args.data / f"{source.name}.parquet")
    return store


def _spine(args: argparse.Namespace) -> pd.DataFrame:
    if args.spine:
        return pd.read_parquet(args.spine)
    from asof.sim.payments import spine

    return spine(pd.read_parquet(args.data / "transactions.parquet"))


def _simulate(args: argparse.Namespace) -> int:
    from asof.sim.payments import simulate

    data = simulate(_config(args))
    args.out.mkdir(parents=True, exist_ok=True)
    data.transactions.to_parquet(args.out / "transactions.parquet", index=False)
    data.chargebacks.to_parquet(args.out / "chargebacks.parquet", index=False)
    print(
        f"{len(data.transactions):,} transactions and {len(data.chargebacks):,} chargebacks "
        f"in {args.out}"
    )
    return 0


def _build(args: argparse.Namespace) -> int:
    views = _views(args.features)
    frame = _offline(args, views).training_set(
        _spine(args), views, mode=args.mode, snapshot_at=args.snapshot_at
    )
    frame.to_parquet(args.out, index=False)
    print(
        f"{len(frame):,} rows, {len(feature_names(views))} features, {args.mode} join: {args.out}"
    )
    return 0


def _audit(args: argparse.Namespace) -> int:
    from asof.audit import audit

    views = _views(args.features)
    report = audit(pd.read_parquet(args.training), views, _offline(args, views))
    print(json.dumps(report.to_dict(), indent=1) if args.json else report.render())
    return 0 if report.ok else 1


def _explain(args: argparse.Namespace) -> int:
    views = _views(args.features)
    for view in views:
        for agg in view.aggregations:
            if agg.name == args.feature:
                events = _offline(args, views).window_events(view, agg, args.key, args.at)
                known = int(events["known_at_prediction"].sum())
                print(
                    f"{agg.name} for {view.key}={args.key} at {args.at.isoformat()}: "
                    f"{len(events)} events in the window, {known} known at prediction time"
                )
                if len(events):
                    print(events.to_string(index=False))
                return 0
    print(f"no feature named {args.feature}", file=sys.stderr)
    return 2


def _skew(args: argparse.Namespace) -> int:
    from asof.online import OnlineStore
    from asof.replay import replay
    from asof.skew import compare

    views = _views(args.features)
    offline = _offline(args, views)
    spine = _spine(args).sort_values("ts", kind="stable").reset_index(drop=True)
    read = np.zeros(len(spine), dtype=np.bool_)
    read[-args.last :] = True
    history = [(source, offline.frame(source)) for source in _sources(views)]
    served = replay(OnlineStore(views), history, spine, read=read)
    expected = offline.training_set(spine[read].reset_index(drop=True), views)
    report = compare(served.reset_index(drop=True), expected, feature_names(views))
    print(report.render())
    return 0 if report.ok else 1


def _experiment(args: argparse.Namespace) -> int:
    from asof.experiment import run

    result = run(_config(args))
    result["other_seeds"] = []
    for seed in args.also_seeds:
        args.seed = seed
        again = run(_config(args), with_faults=False)
        result["other_seeds"].append(
            {
                "seed": seed,
                "skew_rows_mismatched": again["production"]["skew"]["rows_mismatched"],
                "modes": [
                    {k: m[k] for k in ("mode", "validation_ap", "production_ap")}
                    for m in again["modes"]
                ],
            }
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for mode in result["modes"]:
        print(
            f"{mode['mode']:<11} validation AP {mode['validation_ap']:.3f}   "
            f"production AP {mode['production_ap']:.3f}"
        )
    print(f"written to {args.out}")
    return 0


def _report(args: argparse.Namespace) -> int:
    from asof import report

    result = json.loads(args.result.read_text(encoding="utf-8"))
    chart = None
    if args.chart:
        args.chart.write_text(report.render_chart(result) + "\n", encoding="utf-8")
        chart = args.chart.name
    text = report.render_markdown(result, chart)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


def _check(args: argparse.Namespace) -> int:
    result = json.loads(args.result.read_text(encoding="utf-8"))
    modes = {m["mode"]: m for m in result["modes"]}
    failures: list[str] = []
    if modes["correct"]["audit"]["rows_wrong"]:
        failures.append("the point-in-time training set fails its own audit")
    if result["production"]["skew"]["rows_mismatched"]:
        failures.append("the online store disagrees with the offline engine")
    for name in ("event_time", "snapshot"):
        if not modes[name]["audit"]["rows_wrong"]:
            failures.append(f"the audit missed the leak in the {name} join")
    for fault in result["skew_faults"]:
        if not fault["guard_off"]["rows_mismatched"]:
            failures.append(f"the skew test missed: {fault['fault']}")
    if args.against:
        committed = {
            m["mode"]: m for m in json.loads(args.against.read_text(encoding="utf-8"))["modes"]
        }
        for name, mode in modes.items():
            for metric in ("validation_ap", "production_ap"):
                gap = abs(mode[metric] - committed[name][metric])
                if gap > args.tolerance:
                    failures.append(
                        f"{name} {metric} is {mode[metric]:.3f}, committed "
                        f"{committed[name][metric]:.3f}"
                    )
    for failure in failures:
        print(f"FAIL  {failure}")
    print("CHECK FAILED" if failures else "check passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
