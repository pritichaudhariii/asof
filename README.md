# asof

[![CI](https://github.com/pritichaudhariii/asof/actions/workflows/ci.yml/badge.svg)](https://github.com/pritichaudhariii/asof/actions/workflows/ci.yml)

**A point-in-time correct feature store, small enough to read, with a leakage audit
and a train/serve skew test.** One feature definition compiles to DuckDB for
training sets and to SQLite for serving. A property-tested reference implementation
holds both engines to the same answer, and two commands turn the two classic
failures of ML data pipelines into CI failures:

- `asof audit` proves a training set contains no value that was unknowable at
  prediction time, and explains each one that was.
- `asof skew` replays history through the serving path and proves the values it
  returns are the values the model was trained on.

![Architecture](docs/architecture.svg)

## The failure in one command

A card is compromised on the evening of April 4. By 01:44 the next morning the
fraudster has made three purchases. How many fraud disputes does this card have in
the last 30 days?

```console
$ asof explain --data data --feature card_chargebacks_30d --key card_00262 --at 2026-04-05T01:44:07.033891
card_chargebacks_30d for card_id=card_00262 at 2026-04-05T01:44:07.033891: 3 events in the window, 0 known at prediction time
 event_id                 event_time             available_time  known_at_prediction
ct0176326 2026-04-04 20:03:47.797133 2026-04-26 00:18:15.843217                False
ct0176710 2026-04-05 00:29:52.001377 2026-04-17 03:06:25.120075                False
ct0176712 2026-04-05 00:30:56.268903 2026-04-14 14:04:48.529635                False
```

A join on event time says **3**. The serving system, at that moment, says **0**: the
cardholder did not dispute those charges until nine to twenty-one days later. A model
trained on the first number learns that fraud comes with a warning attached. In
production the warning never arrives.

Every event in asof carries two clocks, `event_time` (when it happened) and
`available_time` (when the system could first have read it). A feature at time `t`
may use an event only if

```
t - window <= event_time < t      and      available_time <= t
```

Most leakage is the second condition left out.

## Results

![Validation and production average precision by join rule](docs/results.svg)

One simulated payments world (281,339 transactions, 1.0% fraud), one gradient-boosted
model, one set of twelve feature definitions. The only thing that changes between
rows is the rule that joins features onto the training rows. Validation is the score
a team sees before launch, built the same way as training. Production is every later
transaction, served from the online store while history is replayed in arrival order.
Full tables: [docs/RESULTS.md](docs/RESULTS.md).

| Join rule | Training rows with a leaked value | Validation AP | Production AP | Fraud caught reviewing the top 1%, validation → production |
|---|---|---|---|---|
| point-in-time (both clocks) | 0.0% | 0.688 | 0.642 | 65.8% → 59.4% |
| event time only | 34.2% | 0.769 | 0.393 | 71.9% → 38.5% |
| snapshot join on the key | 100.0% | 0.664 | 0.255 | 60.3% → 26.4% |

### What the numbers say

1. **The leaky model looks better before launch and is worse after it.** Joining on
   event time alone lifts validation AP from 0.688 to 0.769, the kind of gain that
   gets a model shipped. In production it scores 0.393, against 0.642 for the model
   whose validation number was lower. The ordering holds for three seeds
   ([docs/RESULTS.md](docs/RESULTS.md)).
2. **The leak is the label arriving through a feature.** In the event-time training
   set, 65.5% of fraudulent rows show a prior dispute on the same card. As served,
   2.5% do. The model learned a signal that exists only in hindsight.
3. **The correct join's validation score is an honest forecast.** It moves by 0.045
   between validation and production. The event-time join's moves by 0.376. A
   validation score is only a prediction of production if both are built from the
   same information.
4. **Late labels do the damage; late events add to it.** The audit separates the
   two. Dispute features are wrong on up to 23% of rows and would only have been
   knowable a median of 8 to 9 days later. Transaction features are wrong on up to 8%
   of rows because a tenth of merchants upload their transactions overnight.
5. **A snapshot join is wrong on every row and worse than either.** Joining "the
   current feature table" on the key gives each row values from a different time
   than its own: 100% of rows fail the audit and production AP is 0.255.
6. **The serving path returns exactly the training values.** All 84,059 production
   rows were served from the SQLite store and compared with the DuckDB training
   values: 0 rows differ, on 12 features.
7. **The skew test catches the serving bugs it should.** With the guard removed,
   duplicate delivery corrupts 94% of sampled rows, logging a request before reading
   its features corrupts 100%, and a stream that drops events more than five minutes
   late corrupts 99%.
8. **One guard does not fully hold, and the test says so.** A strict window bound
   stops a transaction from counting itself. But logging the request also makes the
   event visible to *later* predictions before the pipeline would have delivered it,
   and 922 of 16,812 sampled rows (5.5%) still differ from training. The fix is not
   in the store: the training set's `available_time` has to describe the path the
   event really takes.

## Quick start

```bash
git clone https://github.com/pritichaudhariii/asof && cd asof
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

asof simulate --out data                                   # the payments world, as Parquet
asof build --data data --out train.parquet                 # point-in-time training set
asof audit train.parquet --data data                       # exit 0: point-in-time correct
asof build --data data --mode event_time --out leaky.parquet
asof audit leaky.parquet --data data                       # exit 1, with the leak explained
asof skew --data data                                      # exit 0: served values match training
asof experiment --out results/experiment.json              # the table above, about a minute
```

```console
$ asof audit leaky.parquet --data data
281339 rows, 94157 (33.5%) carry a value that was not knowable at prediction time
  card_txn_count_1h                   2995 rows   2995 used events not yet known, known a median 0.4 days later; 0 unexplained
  ...
  card_chargebacks_30d                8743 rows   8743 used events not yet known, known a median 7.9 days later; 0 unexplained
  merchant_chargebacks_30d           63496 rows   63496 used events not yet known, known a median 8.7 days later; 0 unexplained
LEAKAGE
```

The audit does not need to know how a training set was built. It takes any frame
with the keys, a timestamp and the feature columns, so it can check a table produced
by someone else's SQL.

## Define features once

```python
from datetime import timedelta
from asof import Aggregation, FeatureView, OfflineStore, OnlineStore, Source

chargebacks = Source("chargebacks")  # columns: event_id, event_time, available_time, ...

card_chargebacks = FeatureView(
    name="card_chargebacks",
    source=chargebacks,
    key="card_id",
    aggregations=(
        Aggregation("card_chargebacks_30d", "count", timedelta(days=30)),
        Aggregation("card_chargeback_amount_30d", "sum", timedelta(days=30), "amount_cents"),
    ),
)

# Training: one row per (keys, ts) in the spine, features as of ts.
offline = OfflineStore()
offline.register(chargebacks, "data/chargebacks.parquet")
training = offline.training_set(spine, [card_chargebacks])

# Serving: write events as they arrive, read at request time.
online = OnlineStore([card_chargebacks], "features.db")
online.ingest(chargebacks, new_events)
online.get({"card_id": "card_00262"}, now)
```

Aggregations are `count`, `sum`, `mean`, `min`, `max` and `last` over a trailing
window. That is deliberately the whole language: every function has an exact
definition in [`asof/reference.py`](asof/reference.py), about seventy lines of loops
that both engines are tested against.

## How it is built

```
asof/
  definitions.py   Source, Aggregation, FeatureView: features as data
  offline.py       DuckDB engine: training sets under three join rules
  online.py        SQLite store: idempotent writes, read-time aggregation, pruning
  reference.py     the definition of a feature value, as loops
  replay.py        deliver history in arrival order and serve every prediction
  audit.py         leakage audit: recompute, compare, classify, measure the lead
  skew.py          served values against training values
  sim/             the payments world and its feature definitions
  experiment.py    the leakage experiment and the injected serving bugs
```

- **Three implementations, one answer.** Property tests generate random histories
  with ties, boundary hits and late arrivals, and require the DuckDB engine, the
  SQLite store and the reference loops to agree on every value.
- **Time is an integer.** Both engines compare microseconds since the epoch, so a
  window boundary cannot move between training and serving through time zones or
  timestamp precision.
- **A release gate.** CI reruns the experiment and fails if the point-in-time set
  does not pass its own audit, if a single served value differs from training, if
  the audit misses a known leak, or if the skew test misses an injected bug.
- **Typed and tested.** `mypy --strict`, 51 tests, four runtime dependencies (duckdb,
  numpy, pandas, pyarrow).

Design decisions and their trade-offs are in [docs/DESIGN.md](docs/DESIGN.md).

## Limits

- The data is simulated. The delays that cause the leak (late labels, batch
  uploads) are modelled on how payments work, but the size of the effect is a
  property of this world, not a general constant.
- The online store aggregates raw events at read time. That is exact and simple; a
  store that serves heavy traffic would precompute partial aggregates, and exactness
  at the window edges is where that gets hard.
- Trailing-window aggregations only: no joins between sources, no session windows,
  no feature-on-feature transforms.
- `available_time` has to be recorded. If a pipeline never stored when it learned
  something, no tool can reconstruct it, and the honest fallback is a conservative
  fixed delay.
- Training labels here are the final ground truth. A real retraining job also has to
  wait for labels to mature, which is the same two-clock problem on the label side.

## License

MIT
