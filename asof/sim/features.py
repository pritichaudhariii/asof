"""Feature definitions for the payments world."""

from __future__ import annotations

from datetime import timedelta

from asof.definitions import Aggregation, FeatureView, Source

TRANSACTIONS = Source("transactions")
CHARGEBACKS = Source("chargebacks")

HOUR = timedelta(hours=1)
DAY = timedelta(days=1)
MONTH = timedelta(days=30)

VIEWS: tuple[FeatureView, ...] = (
    FeatureView(
        "card_activity",
        TRANSACTIONS,
        "card_id",
        (
            Aggregation("card_txn_count_1h", "count", HOUR),
            Aggregation("card_txn_count_24h", "count", DAY),
            Aggregation("card_amount_sum_24h", "sum", DAY, "amount_cents"),
            Aggregation("card_amount_mean_30d", "mean", MONTH, "amount_cents"),
            Aggregation("card_amount_max_30d", "max", MONTH, "amount_cents"),
            Aggregation("card_last_amount_30d", "last", MONTH, "amount_cents"),
        ),
    ),
    FeatureView(
        "card_chargebacks",
        CHARGEBACKS,
        "card_id",
        (Aggregation("card_chargebacks_30d", "count", MONTH),),
    ),
    FeatureView(
        "merchant_activity",
        TRANSACTIONS,
        "merchant_id",
        (
            Aggregation("merchant_txn_count_24h", "count", DAY),
            Aggregation("merchant_txn_count_30d", "count", MONTH),
            Aggregation("merchant_amount_mean_30d", "mean", MONTH, "amount_cents"),
        ),
    ),
    FeatureView(
        "merchant_chargebacks",
        CHARGEBACKS,
        "merchant_id",
        (
            Aggregation("merchant_chargebacks_30d", "count", MONTH),
            Aggregation("merchant_chargeback_amount_30d", "sum", MONTH, "amount_cents"),
        ),
    ),
)

SOURCES: tuple[Source, ...] = (TRANSACTIONS, CHARGEBACKS)
