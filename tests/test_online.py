from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import pytest

from asof.definitions import Aggregation, FeatureView, Source
from asof.online import OnlineStore

SRC = Source("orders")
DAY = timedelta(days=1)
VIEW = FeatureView(
    "v",
    SRC,
    "user",
    (
        Aggregation("orders_1d", "count", DAY),
        Aggregation("spend_1d", "sum", DAY, "amount"),
        Aggregation("last_amount_1d", "last", DAY, "amount"),
    ),
)
T0 = datetime(2026, 3, 1)


def order(event_id: str, hour: float, amount: int, late_hours: float = 0.0) -> dict[str, object]:
    when = T0 + timedelta(hours=hour)
    return {
        "event_id": event_id,
        "user": "u1",
        "amount": amount,
        "event_time": when,
        "available_time": when + timedelta(hours=late_hours),
    }


def at(hour: float) -> datetime:
    return T0 + timedelta(hours=hour)


def test_read_aggregates_the_trailing_window() -> None:
    store = OnlineStore([VIEW])
    store.ingest(SRC, [order("a", 1, 100), order("b", 5, 40)])
    assert store.get({"user": "u1"}, at(6)) == {
        "orders_1d": 2.0,
        "spend_1d": 140.0,
        "last_amount_1d": 40.0,
    }
    assert store.get({"user": "u1"}, at(26)) == {
        "orders_1d": 1.0,
        "spend_1d": 40.0,
        "last_amount_1d": 40.0,
    }
    assert store.get({"user": "nobody"}, at(6)) == {
        "orders_1d": 0.0,
        "spend_1d": None,
        "last_amount_1d": None,
    }


def test_redelivery_is_ignored() -> None:
    store = OnlineStore([VIEW])
    for _ in range(3):
        store.ingest(SRC, [order("a", 1, 100)])
    assert store.count("orders") == 1
    assert store.get({"user": "u1"}, at(2))["spend_1d"] == 100.0


def test_without_dedupe_redelivery_double_counts() -> None:
    store = OnlineStore([VIEW], dedupe=False)
    for _ in range(2):
        store.ingest(SRC, [order("a", 1, 100)])
    assert store.get({"user": "u1"}, at(2))["spend_1d"] == 200.0


def test_an_event_at_the_read_time_is_not_in_its_own_window() -> None:
    strict, inclusive = OnlineStore([VIEW]), OnlineStore([VIEW], upper_inclusive=True)
    for store in (strict, inclusive):
        store.ingest(SRC, [order("a", 1, 100)])
    assert strict.get({"user": "u1"}, at(1))["orders_1d"] == 0.0
    assert inclusive.get({"user": "u1"}, at(1))["orders_1d"] == 1.0


def test_allowed_lateness_drops_late_events() -> None:
    store = OnlineStore([VIEW], allowed_lateness=timedelta(minutes=30))
    store.ingest(SRC, [order("a", 1, 100, late_hours=2), order("b", 2, 40, late_hours=0.1)])
    assert store.dropped_late == 1
    assert store.get({"user": "u1"}, at(5))["spend_1d"] == 40.0


def test_ties_in_event_time_resolve_by_event_id() -> None:
    store = OnlineStore([VIEW])
    store.ingest(SRC, [order("b", 1, 7), order("a", 1, 9)])
    assert store.get({"user": "u1"}, at(2))["last_amount_1d"] == 7.0


def test_prune_removes_only_unreachable_events() -> None:
    store = OnlineStore([VIEW])
    store.ingest(SRC, pd.DataFrame([order("a", 1, 100), order("b", 30, 40)]))
    assert store.prune(at(31)) == 1
    assert store.count("orders") == 1


def test_persists_to_a_file(tmp_path: object) -> None:
    path = str(tmp_path) + "/online.db"
    first = OnlineStore([VIEW], path)
    first.ingest(SRC, [order("a", 1, 100)])
    first._db.commit()
    first.close()
    assert OnlineStore([VIEW], path).get({"user": "u1"}, at(2))["orders_1d"] == 1.0


def test_two_sources_cannot_share_a_name() -> None:
    other = FeatureView(
        "w", Source("orders", event_time="placed_at"), "user", (Aggregation("n", "count", DAY),)
    )
    with pytest.raises(ValueError):
        OnlineStore([VIEW, other])
