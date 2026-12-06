"""Reference implementation: the definition of a feature value, as loops.

Slow and obviously correct. The property tests hold the DuckDB engine and the SQLite
store to it, and ``explain`` uses it to show which events produced one value.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from asof.definitions import Aggregation, FeatureView


@dataclass(frozen=True)
class Event:
    event_id: str
    event_us: int
    available_us: int
    values: Mapping[str, Any]


def visible(
    events: Sequence[Event], key_column: str, key: Any, ts_us: int, window_us: int, *, correct: bool
) -> list[Event]:
    """Events a prediction at ``ts_us`` may use, in (event time, id) order."""
    chosen = [
        e
        for e in events
        if e.values[key_column] == key
        and ts_us - window_us <= e.event_us < ts_us
        and (not correct or e.available_us <= ts_us)
    ]
    return sorted(chosen, key=lambda e: (e.event_us, e.event_id))


def aggregate(agg: Aggregation, events: Sequence[Event]) -> float | None:
    if agg.fn == "count":
        return float(len(events))
    if not events:
        return None
    assert agg.column is not None
    values = [e.values[agg.column] for e in events]
    match agg.fn:
        case "sum":
            return float(sum(values))
        case "mean":
            return float(sum(values)) / len(values)
        case "min":
            return float(min(values))
        case "max":
            return float(max(values))
        case "last":
            return float(values[-1])
    raise AssertionError(agg.fn)


def compute(
    view: FeatureView, events: Sequence[Event], key: Any, ts_us: int, *, correct: bool = True
) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for agg in view.aggregations:
        window = visible(events, view.key, key, ts_us, agg.window_us, correct=correct)
        out[agg.name] = aggregate(agg, window)
    return out
