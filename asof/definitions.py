"""Feature definitions.

A definition is data, not code: a source, an entity key, and windowed aggregations.
The offline engine compiles it to DuckDB SQL, the online store compiles it to SQLite
SQL, and the reference implementation interprets it directly. Nothing else describes
a feature, so there is nowhere for the training and serving paths to disagree except
in the engines themselves, and those are tested against each other.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta
from typing import Literal, get_args

Fn = Literal["count", "sum", "mean", "min", "max", "last"]
FUNCTIONS: tuple[str, ...] = get_args(Fn)

_IDENT = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


def check_identifier(value: str, what: str) -> str:
    """Names are interpolated into SQL, so they are restricted rather than escaped."""
    if not _IDENT.match(value):
        raise ValueError(f"{what} {value!r} must match {_IDENT.pattern}")
    return value


def micros(delta: timedelta) -> int:
    return delta // timedelta(microseconds=1)


@dataclass(frozen=True)
class Source:
    """An append-only event table with two clocks.

    ``event_time`` is when the thing happened. ``available_time`` is when the system
    could first have read it: ingestion time for a late event, report time for a
    label. Point-in-time correctness is a statement about the second clock.
    """

    name: str
    event_id: str = "event_id"
    event_time: str = "event_time"
    available_time: str = "available_time"

    def __post_init__(self) -> None:
        check_identifier(self.name, "source name")
        for column in (self.event_id, self.event_time, self.available_time):
            check_identifier(column, "source column")


@dataclass(frozen=True)
class Aggregation:
    """One feature: ``fn(column)`` over the trailing ``window``.

    The window is ``[t - window, t)`` in event time. An empty window gives 0 for
    ``count`` and a missing value for everything else.
    """

    name: str
    fn: Fn
    window: timedelta
    column: str | None = None

    def __post_init__(self) -> None:
        check_identifier(self.name, "feature name")
        if self.fn not in FUNCTIONS:
            raise ValueError(f"unknown function {self.fn!r}; expected one of {FUNCTIONS}")
        if micros(self.window) <= 0:
            raise ValueError(f"{self.name}: window must be positive")
        if self.fn == "count":
            if self.column is not None:
                raise ValueError(f"{self.name}: count takes no column")
        elif self.column is None:
            raise ValueError(f"{self.name}: {self.fn} needs a column")
        else:
            check_identifier(self.column, "aggregation column")

    @property
    def window_us(self) -> int:
        return micros(self.window)


@dataclass(frozen=True)
class FeatureView:
    """Aggregations over one source, grouped by one entity key."""

    name: str
    source: Source
    key: str
    aggregations: tuple[Aggregation, ...]

    def __post_init__(self) -> None:
        check_identifier(self.name, "view name")
        check_identifier(self.key, "key column")
        if not self.aggregations:
            raise ValueError(f"{self.name}: a view needs at least one aggregation")
        names = [a.name for a in self.aggregations]
        if len(set(names)) != len(names):
            raise ValueError(f"{self.name}: duplicate feature names")

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(a.name for a in self.aggregations)

    @property
    def value_columns(self) -> tuple[str, ...]:
        seen: dict[str, None] = {}
        for agg in self.aggregations:
            if agg.column is not None:
                seen.setdefault(agg.column)
        return tuple(seen)

    def by_window(self) -> dict[int, tuple[Aggregation, ...]]:
        """Aggregations grouped by window length, so one scan serves each group."""
        groups: dict[int, list[Aggregation]] = {}
        for agg in self.aggregations:
            groups.setdefault(agg.window_us, []).append(agg)
        return {window: tuple(aggs) for window, aggs in sorted(groups.items())}

    @property
    def max_window_us(self) -> int:
        return max(a.window_us for a in self.aggregations)


def feature_names(views: Sequence[FeatureView]) -> list[str]:
    names = [name for view in views for name in view.feature_names]
    if len(set(names)) != len(names):
        raise ValueError("feature names must be unique across views")
    return names
