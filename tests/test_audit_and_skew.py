from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from asof.audit import audit
from asof.definitions import feature_names
from asof.experiment import history
from asof.offline import OfflineStore
from asof.online import OnlineStore
from asof.replay import replay
from asof.sim.features import TRANSACTIONS, VIEWS
from asof.sim.payments import SimData, spine
from asof.skew import compare

NAMES = feature_names(VIEWS)


@pytest.fixture(scope="module")
def rows(world: SimData) -> pd.DataFrame:
    return spine(world.transactions)


def test_a_point_in_time_training_set_passes(offline: OfflineStore, rows: pd.DataFrame) -> None:
    report = audit(offline.training_set(rows, VIEWS), VIEWS, offline)
    assert report.ok and report.rows == len(rows)
    assert "point-in-time correct" in report.render()


def test_event_time_join_is_flagged_and_explained(
    offline: OfflineStore, rows: pd.DataFrame
) -> None:
    report = audit(offline.training_set(rows, VIEWS, mode="event_time"), VIEWS, offline)
    assert not report.ok
    by_name = {f.name: f for f in report.features}
    assert all(f.unexplained == 0 for f in report.features)
    chargebacks = by_name["card_chargebacks_30d"]
    assert chargebacks.rows_wrong > 0 and chargebacks.not_yet_known == chargebacks.rows_wrong
    # Disputes are filed at least a day after the transaction.
    assert chargebacks.median_lead_days is not None and chargebacks.median_lead_days >= 1.0
    assert "LEAKAGE" in report.render()


def test_snapshot_join_is_flagged_as_not_point_in_time(
    offline: OfflineStore, rows: pd.DataFrame, world: SimData
) -> None:
    at = world.transactions["event_time"].max().to_pydatetime()
    frame = offline.training_set(rows, VIEWS, mode="snapshot", snapshot_at=at)
    report = audit(frame, VIEWS, offline)
    assert sum(f.unexplained for f in report.features) > 0


def test_one_tampered_value_is_found(offline: OfflineStore, rows: pd.DataFrame) -> None:
    frame = offline.training_set(rows.head(500), VIEWS)
    values = frame["merchant_txn_count_24h"].to_numpy(copy=True)
    values[123] += 1
    frame["merchant_txn_count_24h"] = values
    report = audit(frame, VIEWS, offline)
    assert report.rows_wrong == 1
    assert [f.name for f in report.features if f.rows_wrong] == ["merchant_txn_count_24h"]


def test_audit_needs_every_feature_column(offline: OfflineStore, rows: pd.DataFrame) -> None:
    frame = offline.training_set(rows.head(10), VIEWS).drop(columns="card_txn_count_1h")
    with pytest.raises(ValueError, match="missing feature columns"):
        audit(frame, VIEWS, offline)


def serve(world: SimData, rows: pd.DataFrame, read: np.ndarray, **options: object) -> pd.DataFrame:
    delivery = {k: options.pop(k) for k in ("duplicate_rate", "own_event") if k in options}
    return replay(OnlineStore(VIEWS, **options), history(world), rows, read=read, **delivery)  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def tail(rows: pd.DataFrame) -> np.ndarray:
    read = np.zeros(len(rows), dtype=np.bool_)
    read[-1500:] = True
    return read


@pytest.fixture(scope="module")
def truth(offline: OfflineStore, rows: pd.DataFrame, tail: np.ndarray) -> pd.DataFrame:
    return offline.training_set(rows[tail].reset_index(drop=True), VIEWS)


def test_online_store_serves_the_training_values(
    world: SimData, rows: pd.DataFrame, tail: np.ndarray, truth: pd.DataFrame
) -> None:
    report = compare(serve(world, rows, tail).reset_index(drop=True), truth, NAMES)
    assert report.ok and report.rows == 1500
    assert "no skew" in report.render()


def test_redelivery_is_harmless_with_idempotent_writes(
    world: SimData, rows: pd.DataFrame, tail: np.ndarray, truth: pd.DataFrame
) -> None:
    served = serve(world, rows, tail, duplicate_rate=0.3)
    assert compare(served.reset_index(drop=True), truth, NAMES).ok


@pytest.mark.parametrize(
    "options",
    [
        {"duplicate_rate": 0.3, "dedupe": False},
        {"own_event": (TRANSACTIONS, "event_id"), "upper_inclusive": True},
        {"allowed_lateness": timedelta(minutes=5)},
    ],
    ids=["duplicates", "self-inclusion", "dropped-late"],
)
def test_each_serving_bug_is_caught(
    world: SimData,
    rows: pd.DataFrame,
    tail: np.ndarray,
    truth: pd.DataFrame,
    options: dict[str, object],
) -> None:
    report = compare(serve(world, rows, tail, **options).reset_index(drop=True), truth, NAMES)
    assert not report.ok
    assert "SKEW" in report.render()


def test_compare_treats_two_missing_values_as_equal() -> None:
    a = pd.DataFrame({"f": [1.0, np.nan, np.nan, 2.0]})
    b = pd.DataFrame({"f": [1.0, np.nan, 3.0, 2.5]})
    report = compare(a, b, ["f"])
    assert report.rows_mismatched == 2
    assert report.features[0].max_abs_diff == 0.5
    with pytest.raises(ValueError):
        compare(a, b.head(2), ["f"])
