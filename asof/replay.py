"""Replay history through the online store the way production would have seen it.

Events are delivered in the order they became available, not the order they happened.
Before each prediction, everything available by then is written; then the features are
read. The result is what the serving path would have returned for every spine row, which
is the thing a training set claims to reproduce.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pandas as pd

from asof.definitions import Source, feature_names
from asof.online import OnlineStore, Row, event_rows
from asof.timeutil import series_us


def replay(
    store: OnlineStore,
    history: Sequence[tuple[Source, pd.DataFrame]],
    spine: pd.DataFrame,
    *,
    ts: str = "ts",
    read: npt.NDArray[np.bool_] | None = None,
    duplicate_rate: float = 0.0,
    own_event: tuple[Source, str] | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Serve every spine row (or those where ``read`` is true) from the online store.

    ``duplicate_rate`` redelivers that share of events, as an at-least-once queue does.
    ``own_event`` names the source and the spine column holding the id of the event
    being scored; that event is then written before its features are read, as a service
    that logs the request first would do.
    """
    names = feature_names(store.views)
    rng = np.random.default_rng(seed)

    source_names: list[str] = []
    rows_by_source: list[list[Row]] = []
    available_parts: list[npt.NDArray[np.int64]] = []
    for source, frame in history:
        rows, available = event_rows(source, frame, store.columns(source.name))
        source_names.append(source.name)
        rows_by_source.append(rows)
        available_parts.append(np.asarray(available, dtype=np.int64))

    available_all = np.concatenate(available_parts) if available_parts else np.zeros(0, np.int64)
    source_index = (
        np.concatenate(
            [np.full(len(part), i, dtype=np.int64) for i, part in enumerate(available_parts)]
        )
        if available_parts
        else np.zeros(0, np.int64)
    )
    local_index = (
        np.concatenate([np.arange(len(part), dtype=np.int64) for part in available_parts])
        if available_parts
        else np.zeros(0, np.int64)
    )
    order = np.lexsort((local_index, source_index, available_all))
    deliver_at = available_all[order].tolist()
    deliver_source = source_index[order].tolist()
    deliver_local = local_index[order].tolist()
    redeliver = (rng.random(len(order)) < duplicate_rate).tolist() if duplicate_rate > 0 else None

    own_rows: dict[str, Row] = {}
    own_source = ""
    own_ids: list[str] = []
    if own_event is not None:
        own_source = own_event[0].name
        own_rows = {str(r[0]): r for r in rows_by_source[source_names.index(own_source)]}
        own_ids = [str(v) for v in spine[own_event[1]].tolist()]

    ts_us = series_us(spine[ts])
    spine_order = np.argsort(ts_us, kind="stable").tolist()
    ts_list = ts_us.tolist()
    key_columns = sorted({view.key for view in store.views})
    key_values = {k: spine[k].tolist() for k in key_columns}
    wanted = read.tolist() if read is not None else None

    served_rows: list[int] = []
    served: list[list[float]] = []
    pointer = 0
    total = len(deliver_at)
    for i in spine_order:
        now = ts_list[i]
        if pointer < total and deliver_at[pointer] <= now:
            batches: list[tuple[list[Row], list[int]]] = [([], []) for _ in source_names]
            while pointer < total and deliver_at[pointer] <= now:
                s = deliver_source[pointer]
                row = rows_by_source[s][deliver_local[pointer]]
                copies = 2 if redeliver is not None and redeliver[pointer] else 1
                for _ in range(copies):
                    batches[s][0].append(row)
                    batches[s][1].append(deliver_at[pointer])
                pointer += 1
            for s, (rows, available) in enumerate(batches):
                store.write(source_names[s], rows, available)
        if wanted is not None and not wanted[i]:
            continue
        if own_event is not None:
            store.write(own_source, [own_rows[own_ids[i]]], [now])
        values = store.get({k: key_values[k][i] for k in key_columns}, now)
        served_rows.append(i)
        served.append([np.nan if values[n] is None else values[n] for n in names])  # type: ignore[misc]

    out = pd.DataFrame(np.asarray(served, dtype=np.float64).reshape(-1, len(names)), columns=names)
    out.index = pd.Index(served_rows)
    return out.sort_index()
