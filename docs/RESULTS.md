# Results

Produced by `asof experiment` and `asof report`. One simulated payments world, one model class and one set of feature definitions; the only thing that changes between rows is the rule that joins features onto training rows.

- 281,339 transactions over 150 days, 4,000 cards, 400 merchants, fraud rate 1.0%, 2,650 chargebacks.
- Days 0-30 warm-up, then 60 days of training (112,659 rows), 15 days of validation (28,254 rows), and the rest served in production (84,059 rows).
- Validation features are built the same way as training features. Production features are read from the online store while history is replayed in arrival order.
- AP is average precision. Recall is the share of fraud caught when the highest-scored 1.0% of transactions is reviewed.

![Validation and production average precision by join rule](results.svg)

## What the join rule costs

| Join rule | Training rows with a leaked value | Validation AP | Production AP | Change | Validation recall | Production recall |
|---|---|---|---|---|---|---|
| point-in-time (event time and availability) | 0.0% | 0.688 | 0.642 | -0.045 | 65.8% | 59.4% |
| event time only | 34.2% | 0.769 | 0.393 | -0.376 | 71.9% | 38.5% |
| snapshot join on the key | 100.0% | 0.664 | 0.255 | -0.409 | 60.3% | 26.4% |

The same comparison in other simulated worlds (validation AP → production AP):

| Seed | point-in-time | event time only | snapshot join |
|---|---|---|---|
| 7 | 0.688 → 0.642 | 0.769 → 0.393 | 0.664 → 0.255 |
| 11 | 0.573 → 0.661 | 0.666 → 0.426 | 0.507 → 0.351 |
| 23 | 0.575 → 0.683 | 0.672 → 0.404 | 0.512 → 0.261 |

## Why: the feature the leaky model learned to trust

Share of fraudulent rows where `card_chargebacks_30d` is above zero, that is, where the features say this card already has a known fraud dispute.

| Where | Share of fraud rows |
|---|---|
| training set, point-in-time | 3.8% |
| training set, event time only | 65.5% |
| training set, snapshot join | 29.6% |
| production, as served | 2.5% |

## What the audit reports

`asof audit` recomputes every feature under the point-in-time rule. *Not yet known* means the value matches a join on event time alone: it used events that had happened but that the system had not received. *Unexplained* means the value is not a point-in-time value under either rule. *Lead* is the median time after the prediction at which the value would first have been knowable.

### point-in-time (event time and availability)

0 of 140,913 rows carry at least one leaked value.

Every value is point-in-time correct.

### event time only

48,185 of 140,913 rows carry at least one leaked value.

| Feature | Rows wrong | Not yet known | Unexplained | Lead (days) |
|---|---|---|---|---|
| `card_txn_count_1h` | 1,516 | 1,516 | 0 | 0.4 |
| `card_txn_count_24h` | 5,859 | 5,859 | 0 | 0.3 |
| `card_amount_sum_24h` | 5,859 | 5,859 | 0 | 0.3 |
| `card_amount_mean_30d` | 5,859 | 5,859 | 0 | 0.3 |
| `card_amount_max_30d` | 323 | 323 | 0 | 0.3 |
| `card_last_amount_30d` | 4,088 | 4,088 | 0 | 0.3 |
| `card_chargebacks_30d` | 4,869 | 4,869 | 0 | 8.0 |
| `merchant_txn_count_24h` | 11,829 | 11,829 | 0 | 0.4 |
| `merchant_txn_count_30d` | 11,829 | 11,829 | 0 | 0.4 |
| `merchant_amount_mean_30d` | 11,829 | 11,829 | 0 | 0.4 |
| `merchant_chargebacks_30d` | 32,477 | 32,477 | 0 | 8.7 |
| `merchant_chargeback_amount_30d` | 32,477 | 32,477 | 0 | 8.7 |

### snapshot join on the key

140,895 of 140,913 rows carry at least one leaked value.

| Feature | Rows wrong | Not yet known | Unexplained | Lead (days) |
|---|---|---|---|---|
| `card_txn_count_1h` | 10,945 | 13 | 10,932 | 0.5 |
| `card_txn_count_24h` | 78,751 | 876 | 77,875 | 0.3 |
| `card_amount_sum_24h` | 93,053 | 0 | 93,053 |  |
| `card_amount_mean_30d` | 140,787 | 0 | 140,787 |  |
| `card_amount_max_30d` | 120,651 | 56 | 120,595 | 0.3 |
| `card_last_amount_30d` | 140,744 | 0 | 140,744 |  |
| `card_chargebacks_30d` | 12,250 | 873 | 11,377 | 5.2 |
| `merchant_txn_count_24h` | 122,712 | 152 | 122,560 | 0.2 |
| `merchant_txn_count_30d` | 136,978 | 251 | 136,727 | 0.4 |
| `merchant_amount_mean_30d` | 140,881 | 0 | 140,881 |  |
| `merchant_chargebacks_30d` | 60,638 | 6,767 | 53,871 | 6.2 |
| `merchant_chargeback_amount_30d` | 66,882 | 2,891 | 63,991 | 4.7 |

## Train/serve skew

All 84,059 production rows were served from the online store and compared, feature by feature, with the point-in-time training values for the same rows: **0 rows differ**.

The same comparison with a serving bug injected, on every fifth production row. *Guard on* is the store as shipped under that fault; *guard off* removes the property that protects against it.

| Fault | Guard | Rows compared | Mismatched, guard on | Mismatched, guard off |
|---|---|---|---|---|
| duplicate delivery | writes are idempotent on event id | 16,812 | 0 | 15,815 |
| request logged before its features are read | window upper bound is strict | 16,812 | 922 | 16,812 |
| stream drops events more than 5 minutes late | none: this is a pipeline setting, the test exists to catch it | 16,812 | n/a | 16,666 |
