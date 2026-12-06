"""Simulated card payments with the two delays that make leakage possible.

* **Late events.** Most transactions reach the platform within seconds. A few take
  minutes, and merchants that settle in batch upload a day's transactions overnight.
* **Late labels.** A fraudulent transaction is only known to be fraud when the
  cardholder disputes it, days or weeks afterwards.

Fraud comes from two processes. A compromised card is drained in a burst of a few
transactions over some hours, mostly at a small set of risky merchants. Risky merchants
also see a steady trickle of one-off fraud. Legitimate cardholders have shopping sprees,
so a burst of activity alone does not identify a compromised card.

``chargebacks.event_time`` is the time of the disputed transaction and
``chargebacks.available_time`` is when the dispute was filed. A feature that counts
chargebacks by the first clock alone knows about fraud before anyone reported it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
import numpy.typing as npt
import pandas as pd

from asof.timeutil import DAY, HOUR, MINUTE, SECOND, IntArray, datetime_us, us_series


@dataclass(frozen=True)
class SimConfig:
    seed: int = 7
    cards: int = 4000
    merchants: int = 400
    days: int = 150
    txns_per_card_day: float = 0.45
    sprees_per_card_day: float = 0.004
    compromised_share: float = 0.07
    risky_merchant_share: float = 0.08
    risky_merchant_fraud_rate: float = 0.04
    batch_merchant_share: float = 0.10
    slow_event_share: float = 0.03
    reported_share: float = 0.90
    report_delay_median_days: float = 8.0
    start: datetime = datetime(2026, 1, 1, tzinfo=UTC)


@dataclass(frozen=True)
class SimData:
    config: SimConfig
    transactions: pd.DataFrame
    chargebacks: pd.DataFrame


def simulate(config: SimConfig | None = None) -> SimData:
    c = config or SimConfig()
    rng = np.random.default_rng(c.seed)
    horizon = c.days * DAY

    popularity = 1.0 / (np.arange(c.merchants) + 10.0) ** 0.8
    popularity /= popularity.sum()
    typical_amount = rng.normal(np.log(3000.0), 0.6, c.merchants)
    risky = rng.choice(
        c.merchants, max(1, int(c.risky_merchant_share * c.merchants)), replace=False
    )
    is_risky = np.zeros(c.merchants, dtype=np.bool_)
    is_risky[risky] = True
    batch = rng.choice(c.merchants, int(c.batch_merchant_share * c.merchants), replace=False)
    is_batch = np.zeros(c.merchants, dtype=np.bool_)
    is_batch[batch] = True

    # Everyday spending.
    rate = rng.gamma(2.0, c.txns_per_card_day / 2.0, c.cards)
    n = int(rng.poisson(rate.sum() * c.days))
    card = rng.choice(c.cards, n, p=rate / rate.sum())
    when = rng.integers(0, horizon, n)
    favourites = rng.choice(c.merchants, (c.cards, 4), p=popularity)
    use_favourite = rng.random(n) < 0.6
    merchant = np.where(
        use_favourite,
        favourites[card, rng.integers(0, 4, n)],
        rng.choice(c.merchants, n, p=popularity),
    )
    amount = np.exp(rng.normal(typical_amount[merchant], 0.5))
    fraud = is_risky[merchant] & (rng.random(n) < c.risky_merchant_fraud_rate)

    # Shopping sprees: legitimate bursts.
    sprees = int(rng.poisson(c.cards * c.days * c.sprees_per_card_day))
    s_card, s_when, s_first = _bursts(
        rng,
        rng.integers(0, c.cards, sprees),
        rng.integers(0, horizon, sprees),
        rng.integers(3, 7, sprees),
        15 * MINUTE,
    )
    s_merchant = rng.choice(c.merchants, len(s_card), p=popularity)
    s_amount = np.exp(rng.normal(typical_amount[s_merchant], 0.5))

    # Compromised cards: fraud bursts.
    stolen = rng.choice(c.cards, int(c.compromised_share * c.cards), replace=False)
    f_card, f_when, f_first = _bursts(
        rng,
        stolen,
        rng.integers(0, horizon - 2 * DAY, len(stolen)),
        rng.integers(3, 13, len(stolen)),
        90 * MINUTE,
    )
    at_risky = rng.random(len(f_card)) < 0.7
    f_merchant = np.where(
        at_risky, rng.choice(risky, len(f_card)), rng.choice(c.merchants, len(f_card), p=popularity)
    )
    f_amount = np.where(
        f_first,
        rng.uniform(100.0, 500.0, len(f_card)),
        np.exp(rng.normal(np.log(9000.0), 0.7, len(f_card))),
    )

    card = np.concatenate([card, s_card, f_card])
    when = np.concatenate([when, s_when, f_when])
    merchant = np.concatenate([merchant, s_merchant, f_merchant])
    amount = np.concatenate([amount, s_amount, f_amount])
    fraud = np.concatenate([fraud, np.zeros(len(s_card), np.bool_), np.ones(len(f_card), np.bool_)])

    keep = (when >= 0) & (when < horizon)
    order = np.argsort(when[keep], kind="stable")
    card, when, merchant = card[keep][order], when[keep][order], merchant[keep][order]
    amount, fraud = amount[keep][order], fraud[keep][order]
    total = len(when)
    cents = np.maximum(50, np.rint(amount)).astype(np.int64)

    # When each transaction reached the platform.
    lag = rng.integers(SECOND // 2, 5 * SECOND, total)
    slow = rng.random(total) < c.slow_event_share
    lag = np.where(slow, rng.integers(MINUTE, 40 * MINUTE, total), lag)
    arrived = when + lag
    settled = (when - 2 * HOUR) // DAY * DAY + DAY + 2 * HOUR
    arrived = np.where(is_batch[merchant], settled, arrived)

    start = datetime_us(c.start)
    txn_id = np.array([f"t{i:07d}" for i in range(total)])
    transactions = pd.DataFrame(
        {
            "event_id": txn_id,
            "card_id": np.char.add("card_", np.char.zfill(card.astype(str), 5)),
            "merchant_id": np.char.add("m_", np.char.zfill(merchant.astype(str), 4)),
            "amount_cents": cents,
            "event_time": us_series(start + when),
            "available_time": us_series(start + arrived),
            "is_fraud": fraud,
        }
    )

    # Disputes: the label, and the clock it arrives on.
    idx = np.flatnonzero(fraud)
    idx = idx[rng.random(len(idx)) < c.reported_share]
    delay_days = np.exp(rng.normal(np.log(c.report_delay_median_days), 0.6, len(idx)))
    delay: IntArray = (np.clip(delay_days, 1.0, 60.0) * DAY).astype(np.int64)
    chargebacks = pd.DataFrame(
        {
            "event_id": np.char.add("c", txn_id[idx]),
            "txn_id": txn_id[idx],
            "card_id": transactions["card_id"].to_numpy()[idx],
            "merchant_id": transactions["merchant_id"].to_numpy()[idx],
            "amount_cents": cents[idx],
            "event_time": us_series(start + when[idx]),
            "available_time": us_series(start + when[idx] + delay),
        }
    )
    return SimData(c, transactions, chargebacks)


def _bursts(
    rng: np.random.Generator, cards: IntArray, starts: IntArray, sizes: IntArray, mean_gap: int
) -> tuple[IntArray, IntArray, npt.NDArray[np.bool_]]:
    """Expand one row per burst into one row per transaction.

    Returns the card and time of every transaction, and a mask of each burst's first one.
    """
    card = np.repeat(cards, sizes)
    first_index = (np.cumsum(sizes) - sizes).astype(np.int64)
    first = np.zeros(len(card), dtype=np.bool_)
    first[first_index] = True
    gaps = rng.exponential(float(mean_gap), len(card)).astype(np.int64)
    gaps[first] = 0
    elapsed = np.cumsum(gaps)
    since_start = elapsed - np.repeat(elapsed[first_index], sizes)
    return card, np.repeat(starts, sizes) + since_start, first


def spine(transactions: pd.DataFrame) -> pd.DataFrame:
    """One prediction per transaction, made at the moment it happens."""
    frame = transactions[["event_id", "card_id", "merchant_id", "amount_cents", "is_fraud"]].copy()
    frame["ts"] = transactions["event_time"]
    frame["hour"] = transactions["event_time"].dt.hour.astype(np.float64)
    return frame
