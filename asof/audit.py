"""Leakage audit: is a training set point-in-time correct?

The audit takes any training frame, however it was built, and recomputes every feature
under the correct rule. A value that differs is a leak or a bug. It then says which: a
value that equals the event-time-only recomputation used events that had happened but
were not yet known (late arrivals, labels that mature later); anything else is not a
point-in-time value at all (future events, a snapshot join, different logic).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from asof.definitions import FeatureView
from asof.offline import OfflineStore
from asof.skew import differs
from asof.timeutil import DAY


@dataclass(frozen=True)
class FeatureAudit:
    name: str
    view: str
    rows_wrong: int
    not_yet_known: int
    unexplained: int
    median_lead_days: float | None


@dataclass(frozen=True)
class AuditReport:
    rows: int
    rows_wrong: int
    features: tuple[FeatureAudit, ...]

    @property
    def ok(self) -> bool:
        return self.rows_wrong == 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def render(self) -> str:
        share = self.rows_wrong / self.rows if self.rows else 0.0
        lines = [
            f"{self.rows} rows, {self.rows_wrong} ({share:.1%}) carry a value that was not knowable at prediction time"
        ]
        for f in self.features:
            if not f.rows_wrong:
                continue
            lead = (
                f", known a median {f.median_lead_days:.1f} days later"
                if f.median_lead_days
                else ""
            )
            lines.append(
                f"  {f.name:<32} {f.rows_wrong:>7} rows   "
                f"{f.not_yet_known} used events not yet known{lead}; {f.unexplained} unexplained"
            )
        lines.append("point-in-time correct" if self.ok else "LEAKAGE")
        return "\n".join(lines)


def audit(
    training: pd.DataFrame,
    views: Sequence[FeatureView],
    store: OfflineStore,
    *,
    ts: str = "ts",
) -> AuditReport:
    names = [n for view in views for n in view.feature_names]
    missing = [n for n in names if n not in training.columns]
    if missing:
        raise ValueError(f"training set is missing feature columns {missing}")
    spine = training.drop(columns=names).reset_index(drop=True)
    correct = store.training_set(spine, views, ts=ts, mode="correct")
    by_event_time = store.training_set(spine, views, ts=ts, mode="event_time")

    any_row = np.zeros(len(training), dtype=np.bool_)
    features: list[FeatureAudit] = []
    for view in views:
        for window_us, aggs in view.by_window().items():
            lead: np.ndarray[Any, np.dtype[np.float64]] | None = None
            for agg in aggs:
                given = training[agg.name].to_numpy(dtype=np.float64)
                wrong = differs(given, correct[agg.name].to_numpy(dtype=np.float64))
                any_row |= wrong
                late = wrong & ~differs(given, by_event_time[agg.name].to_numpy(dtype=np.float64))
                median: float | None = None
                if late.any():
                    if lead is None:
                        lead = store.knowledge_lead_us(spine, view, window_us, ts=ts)
                    ahead = lead[late]
                    ahead = ahead[ahead > 0]
                    if ahead.size:
                        median = round(float(np.median(ahead)) / DAY, 2)
                features.append(
                    FeatureAudit(
                        name=agg.name,
                        view=view.name,
                        rows_wrong=int(wrong.sum()),
                        not_yet_known=int(late.sum()),
                        unexplained=int(wrong.sum() - late.sum()),
                        median_lead_days=median,
                    )
                )
    order = {n: i for i, n in enumerate(names)}
    features.sort(key=lambda f: order[f.name])
    return AuditReport(len(training), int(any_row.sum()), tuple(features))
