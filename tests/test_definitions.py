from __future__ import annotations

from datetime import timedelta

import pytest

from asof.definitions import Aggregation, FeatureView, Source, feature_names

HOUR = timedelta(hours=1)
SRC = Source("events")


def test_window_groups_share_a_scan() -> None:
    view = FeatureView(
        "v",
        SRC,
        "k",
        (
            Aggregation("a", "count", HOUR),
            Aggregation("b", "sum", 2 * HOUR, "x"),
            Aggregation("c", "max", HOUR, "y"),
        ),
    )
    groups = view.by_window()
    assert [[a.name for a in aggs] for aggs in groups.values()] == [["a", "c"], ["b"]]
    assert view.value_columns == ("x", "y")
    assert view.max_window_us == 2 * 3_600_000_000


@pytest.mark.parametrize(
    "build",
    [
        lambda: Source("bad name"),
        lambda: Source("s", event_time="t; drop"),
        lambda: Aggregation("a", "count", HOUR, "x"),
        lambda: Aggregation("a", "sum", HOUR),
        lambda: Aggregation("a", "sum", timedelta(0), "x"),
        lambda: Aggregation("a", "median", HOUR, "x"),  # type: ignore[arg-type]
        lambda: Aggregation('a"', "count", HOUR),
        lambda: FeatureView("v", SRC, "k", ()),
        lambda: FeatureView(
            "v", SRC, "k", (Aggregation("a", "count", HOUR), Aggregation("a", "count", HOUR))
        ),
    ],
)
def test_invalid_definitions_are_rejected(build: object) -> None:
    with pytest.raises(ValueError):
        build()  # type: ignore[operator]


def test_feature_names_must_be_unique_across_views() -> None:
    one = FeatureView("one", SRC, "k", (Aggregation("a", "count", HOUR),))
    two = FeatureView("two", SRC, "j", (Aggregation("a", "count", HOUR),))
    with pytest.raises(ValueError):
        feature_names([one, two])
