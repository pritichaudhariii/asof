"""The experiment: what a leaky training set costs once the model is in production.

One world, one model class, one set of feature definitions. The only thing that changes
between the three runs is the rule used to join features onto the training rows.

Timeline (days from the start of the data):

    warm-up            windows fill; no rows are used
    train              the model is fitted on these rows
    validation         the score a team sees before launch, built the same way as training
    production         every row is served by the online store, replayed in arrival order

The validation score is the promise and the production score is what was delivered.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from asof import __version__
from asof.audit import audit
from asof.definitions import feature_names
from asof.offline import MODES, Mode, OfflineStore
from asof.online import OnlineStore
from asof.replay import replay
from asof.sim.features import CHARGEBACKS, TRANSACTIONS, VIEWS
from asof.sim.payments import SimConfig, SimData, simulate, spine
from asof.skew import compare

REQUEST_FEATURES = ["amount_cents", "hour"]
LABEL = "is_fraud"
REVIEW_SHARE = 0.01


@dataclass(frozen=True)
class Split:
    warmup_days: int = 30
    train_days: int = 60
    validation_days: int = 15

    def bounds(self, config: SimConfig) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
        start = pd.Timestamp(config.start).tz_localize(None)
        train = start + timedelta(days=self.warmup_days)
        validation = train + timedelta(days=self.train_days)
        production = validation + timedelta(days=self.validation_days)
        return train, validation, production


def average_precision(y: npt.NDArray[np.bool_], score: npt.NDArray[np.float64]) -> float:
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(y, score))


def recall_at_review_share(y: npt.NDArray[np.bool_], score: npt.NDArray[np.float64]) -> float:
    """Share of fraud caught when the top ``REVIEW_SHARE`` of transactions is reviewed."""
    budget = max(1, int(round(REVIEW_SHARE * len(y))))
    top = np.argsort(-score, kind="stable")[:budget]
    return float(y[top].sum()) / max(1, int(y.sum()))


def _fit(x: pd.DataFrame, y: npt.NDArray[np.bool_]) -> Any:
    from sklearn.ensemble import HistGradientBoostingClassifier

    model = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.06,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=0,
    )
    return model.fit(x.to_numpy(dtype=np.float64), y)


def _score(model: Any, x: pd.DataFrame) -> npt.NDArray[np.float64]:
    out: npt.NDArray[np.float64] = model.predict_proba(x.to_numpy(dtype=np.float64))[:, 1]
    return out


def _fraud_with_known_chargeback(frame: pd.DataFrame) -> float:
    fraud = frame[frame[LABEL]]
    return float((fraud["card_chargebacks_30d"] > 0).mean())


def stores(data: SimData) -> OfflineStore:
    offline = OfflineStore()
    offline.register(TRANSACTIONS, data.transactions)
    offline.register(CHARGEBACKS, data.chargebacks)
    return offline


def history(data: SimData) -> list[tuple[Any, pd.DataFrame]]:
    return [(TRANSACTIONS, data.transactions), (CHARGEBACKS, data.chargebacks)]


def run(
    config: SimConfig | None = None, split: Split | None = None, *, with_faults: bool = True
) -> dict[str, Any]:
    config = config or SimConfig()
    split = split or Split()
    data = simulate(config)
    offline = stores(data)
    rows = spine(data.transactions)
    names = feature_names(VIEWS)
    columns = REQUEST_FEATURES + names

    train_at, validation_at, production_at = split.bounds(config)
    in_train = ((rows["ts"] >= train_at) & (rows["ts"] < validation_at)).to_numpy()
    in_validation = ((rows["ts"] >= validation_at) & (rows["ts"] < production_at)).to_numpy()
    in_production = (rows["ts"] >= production_at).to_numpy()
    before_launch = rows[in_train | in_validation].reset_index(drop=True)
    train_mask = (before_launch["ts"] < validation_at).to_numpy()

    # Production: every row served by the online store, in arrival order.
    served = replay(OnlineStore(VIEWS), history(data), rows, read=in_production)
    production = rows[in_production].reset_index(drop=True)
    expected = offline.training_set(production, VIEWS, mode="correct")
    skew = compare(served.reset_index(drop=True), expected, names)
    live = pd.concat([production, served.reset_index(drop=True)], axis=1)
    y_live = live[LABEL].to_numpy(dtype=np.bool_)

    modes: list[dict[str, Any]] = []
    for mode in MODES:
        frame = _build(offline, before_launch, mode, production_at)
        train, validation = frame[train_mask], frame[~train_mask]
        model = _fit(train[columns], train[LABEL].to_numpy(dtype=np.bool_))
        y_val = validation[LABEL].to_numpy(dtype=np.bool_)
        s_val, s_live = _score(model, validation[columns]), _score(model, live[columns])
        report = audit(frame[["card_id", "merchant_id", "ts", *names]], VIEWS, offline)
        modes.append(
            {
                "mode": mode,
                "validation_ap": round(average_precision(y_val, s_val), 4),
                "production_ap": round(average_precision(y_live, s_live), 4),
                "validation_recall": round(recall_at_review_share(y_val, s_val), 4),
                "production_recall": round(recall_at_review_share(y_live, s_live), 4),
                "fraud_rows_with_known_chargeback_training": round(
                    _fraud_with_known_chargeback(train), 4
                ),
                "audit": report.to_dict(),
            }
        )

    return {
        "meta": {
            "asof": __version__,
            "seed": config.seed,
            "cards": config.cards,
            "merchants": config.merchants,
            "days": config.days,
            "transactions": int(len(rows)),
            "fraud_rate": round(float(rows[LABEL].mean()), 5),
            "chargebacks": int(len(data.chargebacks)),
            "rows_train": int(in_train.sum()),
            "rows_validation": int(in_validation.sum()),
            "rows_production": int(in_production.sum()),
            "review_share": REVIEW_SHARE,
            "split": {
                "warmup": split.warmup_days,
                "train": split.train_days,
                "validation": split.validation_days,
            },
        },
        "production": {
            "fraud_rows_with_known_chargeback": round(_fraud_with_known_chargeback(live), 4),
            "skew": skew.to_dict(),
        },
        "modes": modes,
        "skew_faults": skew_faults(data, offline, rows, in_production) if with_faults else [],
    }


def _build(
    offline: OfflineStore, rows: pd.DataFrame, mode: Mode, extracted_at: pd.Timestamp
) -> pd.DataFrame:
    snapshot = extracted_at.to_pydatetime() if mode == "snapshot" else None
    return offline.training_set(rows, VIEWS, mode=mode, snapshot_at=snapshot)


FAULTS: tuple[tuple[str, str, dict[str, Any], dict[str, Any]], ...] = (
    (
        "duplicate delivery",
        "writes are idempotent on event id",
        {"duplicate_rate": 0.02},
        {"dedupe": False},
    ),
    (
        "request logged before its features are read",
        "window upper bound is strict",
        {"own_event": (TRANSACTIONS, "event_id")},
        {"upper_inclusive": True},
    ),
    (
        "stream drops events more than 5 minutes late",
        "none: this is a pipeline setting, the test exists to catch it",
        {},
        {"allowed_lateness": timedelta(minutes=5)},
    ),
)


def skew_faults(
    data: SimData,
    offline: OfflineStore,
    rows: pd.DataFrame,
    in_production: npt.NDArray[np.bool_],
    every: int = 5,
) -> list[dict[str, Any]]:
    """Inject serving bugs and count the rows the skew test flags, guard on and off."""
    names = feature_names(VIEWS)
    read = in_production & (np.arange(len(rows)) % every == 0)
    sample = rows[read].reset_index(drop=True)
    expected = offline.training_set(sample, VIEWS, mode="correct")
    out: list[dict[str, Any]] = []
    for name, guard, delivery, broken in FAULTS:
        result: dict[str, Any] = {"fault": name, "guard": guard, "rows": int(read.sum())}
        for label, options in (("guard_on", {}), ("guard_off", broken)):
            if label == "guard_on" and not delivery:
                result[label] = None
                continue
            served = replay(
                OnlineStore(VIEWS, **options), history(data), rows, read=read, **delivery
            )
            report = compare(served.reset_index(drop=True), expected, names)
            result[label] = {
                "rows_mismatched": report.rows_mismatched,
                "features_affected": sum(1 for f in report.features if f.mismatches),
            }
        out.append(result)
    return out
