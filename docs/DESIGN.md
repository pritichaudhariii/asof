# Design

## The problem

A model is trained on a table of past examples and then asked about the present. The
table is only useful if each row describes what the system knew at the moment of the
prediction it stands for. Two things break that, and neither raises an error:

1. **Leakage.** A training row contains information from after its own timestamp.
   Offline metrics improve, because the model is being shown part of the answer. In
   production the information is not there.
2. **Train/serve skew.** The value computed for training and the value computed at
   request time come from two pieces of code that are supposed to be equivalent and
   are not: a boundary that is inclusive in one, a duplicate that is counted in one,
   a late event that one of them drops.

Both are usually found after launch, by a metric that is worse than promised. asof is
built so that both are found by a command that exits non-zero.

## Goals and non-goals

Goals

- A definition of "what was known at time t" that is precise enough to test.
- One feature definition for both paths, and a check that the two engines agree on
  it.
- An audit that works on any training table, not only ones this tool built.
- An experiment that measures what leakage costs, in production terms.

Non-goals

- Scale. One process, one DuckDB, one SQLite file. The semantics are the subject.
- A general transformation language. Six aggregations over trailing windows.
- Orchestration, a registry service, a UI.

## Two clocks

Every source row carries `event_time` and `available_time`.

| | `event_time` | `available_time` |
|---|---|---|
| A card payment | when the card was used | when the record reached the platform |
| A payment from a batch merchant | when the card was used | the next overnight upload |
| A fraud dispute | when the disputed payment happened | when the cardholder filed it |

A feature for a prediction at time `t` over a window `w` uses exactly the events with

```
t - w <= event_time < t      and      available_time <= t
```

The first condition places the event in the window. The second says the system had
it. Bitemporal databases call these valid time and transaction time. Most feature
pipelines store only the first, which is how a dispute filed three weeks later ends
up in the feature vector of the payment it disputes.

**The dispute is keyed on the payment's time, not the filing time.** It would be
possible to give a dispute a single timestamp, the filing time, and sidestep the
question. That changes the feature: "disputes filed in the last 30 days" is not
"payments in the last 30 days that we know were fraudulent". The second is the one a
fraud team asks for, and it needs both clocks.

**The upper bound is strict.** An event at exactly `t` is not in the past of a
prediction at `t`. This is what makes the order of "write the request" and "read the
features" irrelevant for the row being scored, and it is one line in each engine.

**Empty windows.** `count` gives 0. Everything else gives a missing value, not 0: a
card with no payments in 30 days does not have a mean payment of zero.

## Three join rules

The offline engine builds a training set under one of three rules. Only the first is
correct. The other two are implemented so that their cost can be measured and so the
audit has something real to catch.

| Rule | Visible events | Typical origin |
|---|---|---|
| `correct` | in the window by event time, and available by `t` | |
| `event_time` | in the window by event time | an as-of join on the only timestamp the table has |
| `snapshot` | in the window ending at one extraction time, for every row | joining the current feature table on the key |

Each (view, window) pair compiles to one query:

```sql
SELECT s._row, CAST(count(e._et) AS DOUBLE) AS "card_chargebacks_30d"
FROM _spine s LEFT JOIN "chargebacks" e
  ON e."card_id" = s."card_id"
 AND e._et < s._ts AND e._et >= s._ts - 2592000000000
 AND e._at <= s._ts
GROUP BY s._row ORDER BY s._row
```

`_et`, `_at` and `_ts` are integer microseconds, computed once when a source or a
spine is loaded.

## One definition, two engines, one referee

A feature is data: a source, a key, a function, a column, a window. Nothing else in
the system says what a feature means.

- `offline.py` compiles a view to DuckDB SQL over the whole history.
- `online.py` compiles the same view to SQLite SQL for one key at one instant.
- `reference.py` interprets it as loops over a list of events.

The reference is the specification. It is slow and has no cleverness in it to be
wrong. The property tests draw random histories from a deliberately small range of
times, so ties, events exactly on a window edge and events that arrive late are
common, and require all three to return the same value for every row.

Two SQL engines instead of one is the point, not a cost. If training and serving ran
the same code on the same engine, the test would be vacuous; in practice they never
do, so the design keeps the two paths separate and puts the agreement in a test.

**Time is an integer.** Both engines compare microseconds since the epoch. A window
boundary cannot move between them through time zone conversion or through one engine
keeping nanoseconds and the other milliseconds. Naive datetimes are read as UTC and
time-zone-aware ones are converted.

**Numbers are compared exactly where they can be.** Counts, sums of integers,
minima, maxima and last values are exact in both engines. Means are a division of
two exact quantities. The comparison tolerance (1e-9) exists for floating-point
columns, and the results report zero mismatches, not "small" ones.

## The online store

Events are written as they arrive. A read aggregates the events of one key inside
the window, through an index on (key, event time).

- **Writes are idempotent on the event id.** Queues deliver at least once. Without
  this a redelivered payment is counted twice, which training never sees.
- **Reads take `now` as an argument.** The store has no clock of its own, so replay
  and tests use the same code path as serving.
- **Pruning is safe by construction.** `prune(now)` deletes events older than the
  longest window of any view on that source. A property test checks that no later
  read changes.

Aggregating raw events at read time is exact, and it is the simplest thing that can
be compared with the offline engine row for row. Its cost grows with events per key
per window. The production answer is to precompute partial aggregates per time
bucket and combine them at read time; the hard part is that bucket edges do not line
up with window edges, so either the window semantics are loosened or raw events are
still needed at both ends. That trade is out of scope here and noted under Limits.

## Replay

`replay` answers "what would serving have returned for this row?" without a
production system. It merges every source into one stream ordered by
`available_time`, walks the spine in time order, writes everything that had arrived
before each prediction and then reads the features.

Because it delivers by `available_time`, the online store needs no availability
filter: an event is in the store if and only if it had arrived. The offline engine
reaches the same set with a predicate. Two mechanisms, one meaning, and the skew test
is the check that they coincide.

Replay also takes the ways delivery goes wrong: a share of events delivered twice,
and the scored event written before its own features are read.

## The audit

```
audit(training frame) =
    recompute every feature under the correct rule       -> any difference is wrong
    recompute under the event-time rule                  -> wrong but equal to this: "not yet known"
    otherwise                                            -> "unexplained"
    for "not yet known": max(available_time) - ts        -> the lead
```

The audit takes a finished table. It does not trust the code that built it, and it
does not need to: a team can audit a training set produced by a notebook or by a
warehouse query, as long as the features are registered.

The classification matters because the two kinds of wrong have different fixes.
*Not yet known* is a pipeline that lacks the availability clock. *Unexplained* is a
value from a different time or a different definition altogether: a snapshot join, a
window computed around the wrong timestamp, a hand-edited column. The classifier is a
comparison, so a wrong value can coincide with the event-time value by chance (a
count of zero under both, for instance); for a snapshot join a small share of rows is
labelled *not yet known* for that reason.

The *lead* is the median time after the prediction at which the full window would
first have been knowable. It turns "this feature leaks" into "this feature knows the
answer eight days early".

## The experiment

One simulated world, described in `sim/payments.py`. Fraud comes from compromised
cards drained in a burst and from a trickle at risky merchants; legitimate shopping
sprees mean a burst alone is not proof. Disputes arrive a median of eight days after
the payment. A tenth of merchants upload overnight.

The timeline is warm-up, training, validation, production. For each join rule a model
is trained on the training period and scored twice:

- on validation rows whose features were built by the same rule, which is the number
  a team sees before launch;
- on production rows whose features were read from the online store during replay,
  which is what the model is actually given.

The same model class, hyperparameters and request features are used throughout, so
the join rule is the only variable. The simulation exists because the experiment
needs ground truth for both clocks and for the labels; a public dataset has neither
an availability clock nor a way to replay serving.

## Limits

- **Simulated data.** The mechanism is general; the effect size belongs to this
  world. A different delay distribution or a weaker leaked feature would move it.
- **Validation windows are short.** Fifteen days at 1% fraud is a few hundred
  positives, so validation AP moves by several points between seeds. The direction of
  every comparison is the same in all three seeds; the magnitudes are not constants.
- **Read-time aggregation** does not scale to heavy traffic or very long windows.
- **No label maturity handling.** Training uses final labels. A retraining job that
  runs soon after the events must exclude rows whose labels cannot have arrived yet.
- **`available_time` is taken on trust.** The skew results show what happens when it
  is wrong: if serving sees an event earlier than the recorded availability (the
  request-log case), training and serving differ and only a replay finds it.
- **Small feature language.** No cross-source joins, no distinct counts, no
  transforms on top of aggregates.

## Extending

- *A new aggregation*: add it to `Fn`, to both `_expression` functions and to
  `reference.aggregate`. The property tests cover it once it is in the test view.
- *A new source or view*: definitions only; nothing else changes.
- *Your own data*: write each source as Parquet with the two time columns, define
  views in a module, and pass `--features your.module:VIEWS` to the commands.
