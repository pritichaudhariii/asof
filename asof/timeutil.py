"""One representation of time everywhere: integer microseconds since the Unix epoch.

Both SQL engines compare plain integers, so a window boundary cannot shift between
them through time zone handling or timestamp precision. Naive datetimes are read as
UTC.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import numpy.typing as npt
import pandas as pd

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]

SECOND = 1_000_000
MINUTE = 60 * SECOND
HOUR = 60 * MINUTE
DAY = 24 * HOUR

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def datetime_us(value: datetime) -> int:
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    delta = value - _EPOCH
    return (delta.days * 86_400 + delta.seconds) * SECOND + delta.microseconds


def series_us(values: pd.Series) -> IntArray:
    """A datetime column as integer microseconds."""
    if not pd.api.types.is_datetime64_any_dtype(values):
        raise TypeError(f"column {values.name!r} is {values.dtype}, expected a datetime")
    if getattr(values.dt, "tz", None) is not None:
        values = values.dt.tz_convert("UTC").dt.tz_localize(None)
    out: IntArray = values.to_numpy(dtype="datetime64[us]").astype(np.int64)
    return out


def us_series(values: IntArray) -> pd.Series:
    return pd.Series(values.astype("datetime64[us]"))
