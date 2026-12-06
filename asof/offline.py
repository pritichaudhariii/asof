"""Offline engine: training sets from event history, on DuckDB.

For every row of a spine (entity keys plus a prediction time ``ts``) it computes each
feature from the events that satisfy the join's visibility rule. Three rules exist so
the wrong ones can be measured, not because they are options to choose from:

``correct``     event_time in [ts - window, ts) and available_time <= ts
``event_time``  event_time in [ts - window, ts); ignores when the event became known
``snapshot``    one value per entity as of an extraction time, joined on the key alone
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Literal

import duckdb
import numpy as np
import pandas as pd

from asof.definitions import Aggregation, FeatureView, Source, check_identifier, feature_names
from asof.timeutil import FloatArray, datetime_us, series_us

Mode = Literal["correct", "event_time", "snapshot"]
MODES: tuple[Mode, ...] = ("correct", "event_time", "snapshot")


def _expression(agg: Aggregation, source: Source) -> str:
    column = f'e."{agg.column}"'
    match agg.fn:
        case "count":
            return "CAST(count(e._et) AS DOUBLE)"
        case "sum":
            return f"CAST(sum({column}) AS DOUBLE)"
        case "mean":
            return f"CAST(avg({column}) AS DOUBLE)"
        case "min":
            return f"CAST(min({column}) AS DOUBLE)"
        case "max":
            return f"CAST(max({column}) AS DOUBLE)"
        case "last":
            return f'CAST(last({column} ORDER BY e._et, e."{source.event_id}") AS DOUBLE)'


def visibility(mode: Mode, window_us: int, snapshot_us: int | None) -> str:
    """The predicate that decides which events a spine row may see."""
    if mode == "snapshot":
        if snapshot_us is None:
            raise ValueError("snapshot mode needs snapshot_at")
        at = str(snapshot_us)
        return f"e._et < {at} AND e._et >= {at} - {window_us} AND e._at <= {at}"
    clause = f"e._et < s._ts AND e._et >= s._ts - {window_us}"
    if mode == "correct":
        clause += " AND e._at <= s._ts"
    return clause


def group_sql(
    view: FeatureView,
    window_us: int,
    aggs: Sequence[Aggregation],
    mode: Mode,
    snapshot_us: int | None = None,
) -> str:
    select = ",\n       ".join(f'{_expression(a, view.source)} AS "{a.name}"' for a in aggs)
    return (
        f"SELECT s._row AS _row,\n       {select}\n"
        f'FROM _spine s LEFT JOIN "{view.source.name}" e\n'
        f'  ON e."{view.key}" = s."{view.key}" AND {visibility(mode, window_us, snapshot_us)}\n'
        "GROUP BY s._row ORDER BY s._row"
    )


class OfflineStore:
    def __init__(self) -> None:
        self._con = duckdb.connect(":memory:")
        self._sources: dict[str, Source] = {}

    def register(self, source: Source, data: pd.DataFrame | Path | str) -> None:
        """Load a source's history from a DataFrame or a Parquet file."""
        raw = f"_raw_{source.name}"
        if isinstance(data, pd.DataFrame):
            self._con.register(raw, data)
            relation = raw
        else:
            path = str(data).replace("'", "''")
            relation = f"read_parquet('{path}')"
        self._con.execute(
            f'CREATE OR REPLACE TABLE "{source.name}" AS '
            f'SELECT *, epoch_us(CAST("{source.event_time}" AS TIMESTAMP)) AS _et, '
            f'epoch_us(CAST("{source.available_time}" AS TIMESTAMP)) AS _at FROM {relation}'
        )
        self._sources[source.name] = source

    def frame(self, source: Source) -> pd.DataFrame:
        self._require(source)
        return self._con.execute(f'SELECT * EXCLUDE (_et, _at) FROM "{source.name}"').df()

    def training_set(
        self,
        spine: pd.DataFrame,
        views: Sequence[FeatureView],
        *,
        ts: str = "ts",
        mode: Mode = "correct",
        snapshot_at: datetime | None = None,
    ) -> pd.DataFrame:
        """The spine with one column per feature, in the spine's row order."""
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
        names = feature_names(views)
        clash = sorted(set(names) & set(spine.columns))
        if clash:
            raise ValueError(f"spine already has columns {clash}")
        snapshot_us = datetime_us(snapshot_at) if snapshot_at is not None else None
        self._load_spine(spine, views, ts)
        out = spine.reset_index(drop=True).copy()
        for view in views:
            for window_us, aggs in view.by_window().items():
                result = self._con.execute(group_sql(view, window_us, aggs, mode, snapshot_us)).df()
                for agg in aggs:
                    out[agg.name] = result[agg.name].to_numpy(dtype=np.float64)
        return out

    def knowledge_lead_us(
        self, spine: pd.DataFrame, view: FeatureView, window_us: int, *, ts: str = "ts"
    ) -> FloatArray:
        """For each row: how long after ``ts`` the last in-window event became known.

        Positive means a value built on event time alone uses information that did not
        exist at prediction time. NaN means the window is empty.
        """
        self._load_spine(spine, [view], ts)
        result = self._con.execute(
            "SELECT s._row AS _row, CAST(max(e._at) - s._ts AS DOUBLE) AS lead\n"
            f'FROM _spine s LEFT JOIN "{view.source.name}" e\n'
            f'  ON e."{view.key}" = s."{view.key}" '
            f"AND {visibility('event_time', window_us, None)}\n"
            "GROUP BY s._row, s._ts ORDER BY s._row"
        ).df()
        lead: FloatArray = result["lead"].to_numpy(dtype=np.float64)
        return lead

    def window_events(
        self, view: FeatureView, agg: Aggregation, key: object, at: datetime
    ) -> pd.DataFrame:
        """The events inside one feature's window, and whether each was known at ``at``."""
        self._require(view.source)
        src = view.source
        value = f', "{agg.column}"' if agg.column else ""
        at_us = datetime_us(at)
        return self._con.execute(
            f'SELECT "{src.event_id}", "{src.event_time}", "{src.available_time}"{value}, '
            f"_at <= {at_us} AS known_at_prediction "
            f'FROM "{src.name}" WHERE "{view.key}" = ? AND _et < {at_us} '
            f'AND _et >= {at_us} - {agg.window_us} ORDER BY _et, "{src.event_id}"',
            [key],
        ).df()

    def _load_spine(self, spine: pd.DataFrame, views: Sequence[FeatureView], ts: str) -> None:
        check_identifier(ts, "timestamp column")
        keys = sorted({view.key for view in views})
        for view in views:
            self._require(view.source)
        missing = [c for c in [ts, *keys] if c not in spine.columns]
        if missing:
            raise ValueError(f"spine is missing columns {missing}")
        frame = spine[keys].reset_index(drop=True).copy()
        frame["_row"] = np.arange(len(frame), dtype=np.int64)
        frame["_ts"] = series_us(spine[ts])
        self._con.register("_spine_frame", frame)
        self._con.execute("CREATE OR REPLACE TEMP TABLE _spine AS SELECT * FROM _spine_frame")
        self._con.unregister("_spine_frame")

    def _require(self, source: Source) -> None:
        if self._sources.get(source.name) != source:
            raise ValueError(f"source {source.name!r} is not registered")
