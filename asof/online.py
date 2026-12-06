"""Online store: the serving path, on SQLite.

Events are written as they arrive and features are aggregated at read time from the
same definitions the offline engine uses. Two properties carry the correctness:

* Writes are idempotent on ``event_id``, so at-least-once delivery cannot double count.
* The window's upper bound is strict (``event_time < now``), so it does not matter
  whether the event being scored is written before or after its features are read.

Each has a switch that turns it off. The switches exist for the skew test, which has to
show that it catches the bug each one guards against.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timedelta
from typing import Any

import pandas as pd

from asof.definitions import Aggregation, FeatureView, Source, feature_names, micros
from asof.timeutil import datetime_us, series_us

Row = tuple[Any, ...]


def _expression(agg: Aggregation) -> str:
    column = f'"{agg.column}"'
    match agg.fn:
        case "count":
            return "count(*)"
        case "sum":
            return f"sum({column})"
        case "mean":
            return f"avg({column})"
        case "min":
            return f"min({column})"
        case "max":
            return f"max({column})"
        case "last":
            raise AssertionError("last is read with its own query")


class OnlineStore:
    def __init__(
        self,
        views: Sequence[FeatureView],
        path: str = ":memory:",
        *,
        dedupe: bool = True,
        upper_inclusive: bool = False,
        allowed_lateness: timedelta | None = None,
    ) -> None:
        feature_names(views)
        self.views = tuple(views)
        self._upper = "<=" if upper_inclusive else "<"
        self._lateness_us = micros(allowed_lateness) if allowed_lateness is not None else None
        self._db = sqlite3.connect(path)
        self._db.execute("PRAGMA synchronous = OFF")
        self._sources: dict[str, Source] = {}
        self._columns: dict[str, tuple[str, ...]] = {}
        self._insert: dict[str, str] = {}
        self._retention_us: dict[str, int] = {}
        self._plans: dict[str, list[tuple[str, tuple[Aggregation, ...], int]]] = {}
        self.dropped_late = 0

        for view in self.views:
            source = view.source
            if self._sources.setdefault(source.name, source) != source:
                raise ValueError(f"two different sources are named {source.name!r}")
            wanted = dict.fromkeys(self._columns.get(source.name, ()))
            wanted.update(dict.fromkeys((view.key, *view.value_columns)))
            self._columns[source.name] = tuple(wanted)
            self._retention_us[source.name] = max(
                self._retention_us.get(source.name, 0), view.max_window_us
            )

        for name, columns in self._columns.items():
            cols = "".join(f', "{c}"' for c in columns)
            key = " PRIMARY KEY" if dedupe else ""
            self._db.execute(
                f'CREATE TABLE IF NOT EXISTS "{name}" (event_id{key}, _et INTEGER NOT NULL{cols})'
            )
            marks = ", ".join("?" * (2 + len(columns)))
            verb = "INSERT OR IGNORE" if dedupe else "INSERT"
            self._insert[name] = f'{verb} INTO "{name}" VALUES ({marks})'

        for view in self.views:
            table = view.source.name
            self._db.execute(
                f'CREATE INDEX IF NOT EXISTS "ix_{table}_{view.key}" ON "{table}" ("{view.key}", _et)'
            )
            where = f'FROM "{table}" WHERE "{view.key}" = ? AND _et >= ? AND _et {self._upper} ?'
            plans: list[tuple[str, tuple[Aggregation, ...], int]] = []
            for window_us, aggs in view.by_window().items():
                plain = tuple(a for a in aggs if a.fn != "last")
                if plain:
                    select = ", ".join(_expression(a) for a in plain)
                    plans.append((f"SELECT {select} {where}", plain, window_us))
                for agg in aggs:
                    if agg.fn == "last":
                        sql = f'SELECT "{agg.column}" {where} ORDER BY _et DESC, event_id DESC LIMIT 1'
                        plans.append((sql, (agg,), window_us))
            self._plans[view.name] = plans

    # -- writes ---------------------------------------------------------------------

    def columns(self, source: str) -> tuple[str, ...]:
        """The source columns the store keeps, in row order after (event_id, event_time)."""
        return self._columns[source]

    def write(
        self, source: str, rows: Sequence[Row], available_us: Sequence[int] | None = None
    ) -> None:
        """Write rows shaped ``(event_id, event_time_us, *columns(source))``.

        With ``allowed_lateness`` set, a row that arrives later than that after its
        event time is dropped, as a stream processor drops it past its watermark.
        """
        if self._lateness_us is not None and available_us is not None:
            kept = [
                r
                for r, at in zip(rows, available_us, strict=True)
                if at - r[1] <= self._lateness_us
            ]
            self.dropped_late += len(rows) - len(kept)
            rows = kept
        if rows:
            self._db.executemany(self._insert[source], rows)

    def ingest(self, source: Source, events: pd.DataFrame | Iterable[Mapping[str, Any]]) -> None:
        """Write events given as a DataFrame or as mappings keyed by column name."""
        frame = events if isinstance(events, pd.DataFrame) else pd.DataFrame(list(events))
        if frame.empty:
            return
        rows, available = event_rows(source, frame, self.columns(source.name))
        self.write(source.name, rows, available)

    def prune(self, now: datetime | int) -> int:
        """Delete events no window can reach any more. Returns the number removed."""
        now_us = now if isinstance(now, int) else datetime_us(now)
        removed = 0
        for name, retention in self._retention_us.items():
            cursor = self._db.execute(f'DELETE FROM "{name}" WHERE _et < ?', (now_us - retention,))
            removed += cursor.rowcount
        return removed

    # -- reads ----------------------------------------------------------------------

    def get(self, keys: Mapping[str, Any], now: datetime | int) -> dict[str, float | None]:
        """Feature values for one entity of each key, as of ``now``."""
        now_us = now if isinstance(now, int) else datetime_us(now)
        out: dict[str, float | None] = {}
        for view in self.views:
            key = keys[view.key]
            for sql, aggs, window_us in self._plans[view.name]:
                row = self._db.execute(sql, (key, now_us - window_us, now_us)).fetchone()
                for index, agg in enumerate(aggs):
                    value = row[index] if row is not None else None
                    out[agg.name] = float(value) if value is not None else None
        return out

    def count(self, source: str) -> int:
        (n,) = self._db.execute(f'SELECT count(*) FROM "{source}"').fetchone()
        return int(n)

    def close(self) -> None:
        self._db.close()


def event_rows(
    source: Source, frame: pd.DataFrame, columns: Sequence[str]
) -> tuple[list[Row], list[int]]:
    """A source frame as store rows, with each row's available time."""
    event_us = series_us(frame[source.event_time]).tolist()
    if source.available_time in frame.columns:
        available = series_us(frame[source.available_time]).tolist()
    else:
        available = list(event_us)
    ids = frame[source.event_id].tolist()
    values = [frame[c].tolist() for c in columns]
    rows: list[Row] = [(ids[i], event_us[i], *(v[i] for v in values)) for i in range(len(ids))]
    return rows, available
