"""Train/serve skew: do the offline engine and the online store return the same values?"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

RTOL = 1e-9
ATOL = 1e-9


def differs(
    a: npt.NDArray[np.float64], b: npt.NDArray[np.float64], rtol: float = RTOL, atol: float = ATOL
) -> npt.NDArray[np.bool_]:
    """Element-wise inequality where two missing values count as equal."""
    out: npt.NDArray[np.bool_] = ~np.isclose(a, b, rtol=rtol, atol=atol, equal_nan=True)
    return out


@dataclass(frozen=True)
class FeatureSkew:
    name: str
    mismatches: int
    max_abs_diff: float


@dataclass(frozen=True)
class SkewReport:
    rows: int
    rows_mismatched: int
    features: tuple[FeatureSkew, ...]

    @property
    def ok(self) -> bool:
        return self.rows_mismatched == 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def render(self) -> str:
        lines = [f"{self.rows} rows served, {self.rows_mismatched} differ from the training values"]
        for f in self.features:
            if f.mismatches:
                lines.append(
                    f"  {f.name:<32} {f.mismatches:>7} rows   max |diff| {f.max_abs_diff:g}"
                )
        lines.append("no skew" if self.ok else "SKEW")
        return "\n".join(lines)


def compare(online: pd.DataFrame, offline: pd.DataFrame, names: Sequence[str]) -> SkewReport:
    """Compare served values with training values, row by row and feature by feature."""
    if len(online) != len(offline):
        raise ValueError("online and offline frames have different lengths")
    any_row = np.zeros(len(online), dtype=np.bool_)
    features: list[FeatureSkew] = []
    for name in names:
        a = online[name].to_numpy(dtype=np.float64)
        b = offline[name].to_numpy(dtype=np.float64)
        bad = differs(a, b)
        any_row |= bad
        both = bad & ~np.isnan(a) & ~np.isnan(b)
        worst = float(np.max(np.abs(a[both] - b[both]))) if both.any() else 0.0
        features.append(FeatureSkew(name, int(bad.sum()), worst))
    return SkewReport(len(online), int(any_row.sum()), tuple(features))
