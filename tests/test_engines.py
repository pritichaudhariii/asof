"""The three implementations of a feature value must agree on any history."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from asof.definitions import Aggregation, FeatureView, Source
from asof.offline import OfflineStore
from asof.online import OnlineStore
from asof.reference import Event, compute
from asof.replay import replay
from asof.timeutil import us_series

SRC = Source("events")
SHORT = timedelta(microseconds=20)
LONG = timedelta(microseconds=90)
VIEW = FeatureView(
    "v",
    SRC,
    "k",
    (
        Aggregation("n_short", "count", SHORT),
        Aggregation("n_long", "count", LONG),
        Aggregation("total", "sum", LONG, "x"),
        Aggregation("mean", "mean", SHORT, "x"),
        Aggregation("low", "min", LONG, "x"),
        Aggregation("high", "max", SHORT, "x"),
        Aggregation("latest", "last", LONG, "x"),
    ),
)
NAMES = list(VIEW.feature_names)

# Times are drawn from a small range so that ties and boundary hits are common.
event = st.tuples(
    st.integers(0, 2),  # key
    st.integers(0, 150),  # event time
    st.integers(0, 60),  # arrival lag
    st.integers(-50, 50),  # value
)
histories = st.lists(event, max_size=40)
spines = st.lists(st.tuples(st.integers(0, 2), st.integers(0, 230)), min_size=1, max_size=15)


def frames(
    history: list[tuple[int, int, int, int]], rows: list[tuple[int, int]]
) -> tuple[pd.DataFrame, pd.DataFrame, list[Event]]:
    events = pd.DataFrame(
        {
            "event_id": [f"e{i:03d}" for i in range(len(history))],
            "k": np.array([h[0] for h in history], dtype=np.int64),
            "x": np.array([h[3] for h in history], dtype=np.int64),
            "event_time": us_series(np.array([h[1] for h in history], dtype=np.int64)),
            "available_time": us_series(np.array([h[1] + h[2] for h in history], dtype=np.int64)),
        }
    )
    spine = pd.DataFrame(
        {
            "k": np.array([r[0] for r in rows], dtype=np.int64),
            "ts": us_series(np.array([r[1] for r in rows], dtype=np.int64)),
        }
    )
    reference = [
        Event(f"e{i:03d}", h[1], h[1] + h[2], {"k": h[0], "x": h[3]}) for i, h in enumerate(history)
    ]
    return events, spine, reference


def expected(reference: list[Event], rows: list[tuple[int, int]], *, correct: bool) -> np.ndarray:
    out = [[compute(VIEW, reference, k, ts, correct=correct)[n] for n in NAMES] for k, ts in rows]
    return np.array([[np.nan if v is None else v for v in row] for row in out], dtype=np.float64)


def offline_values(events: pd.DataFrame, spine: pd.DataFrame, mode: str) -> np.ndarray:
    store = OfflineStore()
    store.register(SRC, events)
    return store.training_set(spine, [VIEW], mode=mode)[NAMES].to_numpy(dtype=np.float64)  # type: ignore[arg-type]


@settings(max_examples=120, deadline=None)
@given(histories, spines)
def test_offline_engine_matches_the_reference(
    history: list[tuple[int, int, int, int]], rows: list[tuple[int, int]]
) -> None:
    events, spine, reference = frames(history, rows)
    np.testing.assert_allclose(
        offline_values(events, spine, "correct"), expected(reference, rows, correct=True)
    )
    np.testing.assert_allclose(
        offline_values(events, spine, "event_time"), expected(reference, rows, correct=False)
    )


@settings(max_examples=120, deadline=None)
@given(histories, spines, st.floats(0, 1), st.integers(0, 1000))
def test_online_store_matches_the_reference(
    history: list[tuple[int, int, int, int]],
    rows: list[tuple[int, int]],
    duplicates: float,
    seed: int,
) -> None:
    events, spine, reference = frames(history, rows)
    served = replay(
        OnlineStore([VIEW]), [(SRC, events)], spine, duplicate_rate=duplicates, seed=seed
    )
    np.testing.assert_allclose(
        served[NAMES].to_numpy(dtype=np.float64), expected(reference, rows, correct=True)
    )


@settings(max_examples=60, deadline=None)
@given(histories, st.integers(0, 2), st.integers(0, 230), st.integers(0, 230))
def test_pruning_never_changes_a_later_read(
    history: list[tuple[int, int, int, int]], key: int, pruned_at: int, read_after: int
) -> None:
    events, _, _ = frames(history, [(0, 0)])
    now = pruned_at + read_after
    kept, pruned = OnlineStore([VIEW]), OnlineStore([VIEW])
    kept.ingest(SRC, events)
    pruned.ingest(SRC, events)
    pruned.prune(pruned_at)
    assert pruned.get({"k": key}, now) == kept.get({"k": key}, now)
