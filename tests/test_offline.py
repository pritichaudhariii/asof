from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from asof.definitions import Aggregation, FeatureView, Source
from asof.offline import OfflineStore, group_sql

SRC = Source("orders")
VIEW = FeatureView(
    "v",
    SRC,
    "user",
    (
        Aggregation("orders_1d", "count", timedelta(days=1)),
        Aggregation("spend_1d", "sum", timedelta(days=1), "amount"),
    ),
)
T0 = datetime(2026, 3, 1)


def events() -> pd.DataFrame:
    # One order placed at 10:00 that arrived two hours late, one on time at 11:00.
    return pd.DataFrame(
        {
            "event_id": ["a", "b"],
            "user": ["u1", "u1"],
            "amount": [100, 40],
            "event_time": [T0 + timedelta(hours=10), T0 + timedelta(hours=11)],
            "available_time": [T0 + timedelta(hours=12), T0 + timedelta(hours=11)],
        }
    )


def store() -> OfflineStore:
    s = OfflineStore()
    s.register(SRC, events())
    return s


def spine(*hours: float) -> pd.DataFrame:
    return pd.DataFrame(
        {"user": ["u1"] * len(hours), "ts": [T0 + timedelta(hours=h) for h in hours]}
    )


def test_a_late_event_is_invisible_until_it_arrives() -> None:
    out = store().training_set(spine(11.5, 12, 12.5), [VIEW])
    assert out["orders_1d"].tolist() == [1.0, 2.0, 2.0]
    assert out["spend_1d"].tolist() == [40.0, 140.0, 140.0]


def test_event_time_mode_sees_the_late_event_early() -> None:
    out = store().training_set(spine(11.5), [VIEW], mode="event_time")
    assert out["orders_1d"].tolist() == [2.0]


def test_window_is_closed_at_the_start_and_open_at_the_end() -> None:
    out = store().training_set(spine(11, 35, 35.000001), [VIEW], mode="event_time")
    # At 11:00 the 11:00 order is not yet in the past. At 35:00 it is exactly one day old.
    assert out["orders_1d"].tolist() == [1.0, 1.0, 0.0]


def test_empty_window_gives_zero_count_and_missing_value() -> None:
    out = store().training_set(spine(1), [VIEW])
    assert out["orders_1d"].tolist() == [0.0]
    assert np.isnan(out["spend_1d"].iloc[0])


def test_snapshot_gives_every_row_of_an_entity_the_same_value() -> None:
    out = store().training_set(
        spine(1, 11.5, 30), [VIEW], mode="snapshot", snapshot_at=T0 + timedelta(hours=20)
    )
    assert out["orders_1d"].tolist() == [2.0, 2.0, 2.0]
    with pytest.raises(ValueError):
        store().training_set(spine(1), [VIEW], mode="snapshot")


def test_row_order_and_other_columns_are_preserved() -> None:
    frame = spine(12.5, 1, 11.5)
    frame["label"] = [1, 0, 1]
    frame.index = pd.Index([7, 8, 9])
    out = store().training_set(frame, [VIEW])
    assert out["label"].tolist() == [1, 0, 1]
    assert out["orders_1d"].tolist() == [2.0, 0.0, 1.0]


def test_timezone_aware_timestamps_are_read_as_instants() -> None:
    frame = pd.DataFrame(
        {
            "user": ["u1"],
            "ts": pd.to_datetime([datetime(2026, 3, 1, 12, 30, tzinfo=UTC)]).tz_convert(
                "Asia/Kolkata"
            ),
        }
    )
    assert store().training_set(frame, [VIEW])["orders_1d"].tolist() == [2.0]


def test_parquet_sources(tmp_path: Path) -> None:
    path = tmp_path / "orders.parquet"
    events().to_parquet(path, index=False)
    s = OfflineStore()
    s.register(SRC, path)
    assert s.training_set(spine(12.5), [VIEW])["spend_1d"].tolist() == [140.0]
    assert len(s.frame(SRC)) == 2


def test_window_events_marks_what_was_known() -> None:
    found = store().window_events(VIEW, VIEW.aggregations[1], "u1", T0 + timedelta(hours=11.5))
    assert found["event_id"].tolist() == ["a", "b"]
    assert found["known_at_prediction"].tolist() == [False, True]


def test_bad_inputs() -> None:
    s = store()
    with pytest.raises(ValueError, match="not registered"):
        s.training_set(spine(1), [FeatureView("w", Source("other"), "user", VIEW.aggregations)])
    with pytest.raises(ValueError, match="missing columns"):
        s.training_set(spine(1).drop(columns="user"), [VIEW])
    with pytest.raises(ValueError, match="already has"):
        s.training_set(spine(1).assign(orders_1d=0), [VIEW])
    with pytest.raises(ValueError, match="unknown mode"):
        s.training_set(spine(1), [VIEW], mode="latest")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        s.training_set(spine(1).assign(ts="2026-03-01"), [VIEW])


def test_only_the_correct_rule_reads_the_availability_clock() -> None:
    aggs = VIEW.aggregations
    assert "_at <= s._ts" in group_sql(VIEW, 10, aggs, "correct")
    assert "_at" not in group_sql(VIEW, 10, aggs, "event_time")
