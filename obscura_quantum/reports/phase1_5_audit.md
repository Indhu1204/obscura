# OBSCURA Phase 1.5 data and RF V2 audit

## Scope and execution

Read both provided ZIP archives directly, streaming their CSV contents without
extracting or editing them. Read the RF V2 configuration, scorer, comparison
CSV, and card-state pickle directly from the RF V2 ZIP. Counted rows, fraud
labels, timestamps, row-order monotonicity, per-card row counts, and cross-file
card overlap. No model was trained and no frontend or RF V2 file was changed.

## Dataset inspection

Both files have the same 22 columns: the unnamed row index; timestamp; card
number; merchant; category; amount; first/last names; gender; street, city,
state, ZIP; cardholder latitude/longitude; city population; job; DOB;
transaction ID; Unix timestamp; merchant latitude/longitude; and `is_fraud`.
Full-file streaming inspection found int64 for index/card/ZIP/city population/
Unix time/label, float64 for amount and coordinates, and strings for timestamp
and categorical/text fields. No nulls or invalid timestamps were found in
either file. Amount and coordinate fields were numeric throughout the read.

| File | Rows | Fraud | Prevalence | Timestamp range | File order |
|---|---:|---:|---:|---|---|
| fraudTrain.csv | 1,296,675 | 7,506 | 0.5789% | 2019-01-01 00:00:18 – 2020-06-21 12:13:37 | Not chronological |
| fraudTest.csv | 555,719 | 2,145 | 0.3860% | 2020-06-21 12:14:25 – 2020-12-31 23:59:34 | Chronological |

The supplied files are separated chronologically: the earliest test transaction
is 48 seconds after the latest training transaction. There are 983 distinct
training cards and 924 test cards, 908 cards shared across periods, and 999
cards in the union. For all 908 shared cards, the first test timestamp is later
than that card's last training timestamp.

The training CSV itself is shuffled/nonmonotonic and must be stably sorted by
`trans_date_trans_time` before generating stateful features or splitting it.
The supplied test CSV was verified monotonic and can still be sorted defensively.

## RF V2 feature and state reproduction

`03_MODEL/feature_config.json` defines 27 numerical source features, two
categorical source features (`category`, `gender`), and a 43-column transformed
feature order. `obscura_scorer.py` computes row features from the current
transaction plus per-card state, transforms the row with the saved preprocessor,
then predicts. Fraud labels are not read by feature construction.

The 27 numerical source features are `amt`, `log_amount`, `city_pop`, `age`,
`lat`, `long`, `merch_lat`, `merch_long`, `geo_distance_km`, `hour`,
`day_of_week`, `month`, `is_weekend`, `is_night_transaction`, `amount_vs_avg`,
`txn_count_1h`, `txn_count_24h`, `unique_merchants_7d`, `avg_amount_24h`,
`amount_deviation`, `time_since_last_txn`, `distance_from_last_txn`,
`merchant_frequency`, `category_frequency`, `speed_kmh`, `hour_freq_prev`, and
`is_first_txn`. The saved transformed order contains these followed by 13
category indicator columns and `gender_F` / `gender_M`.

To reproduce history without looking forward:

1. Start with an empty state for each independent replay.
2. Stable-sort each period by timestamp (use source row index / transaction ID
   for deterministic ties).
3. For each row, call `compute_features(txn)` before updating the card state.
4. Save the resulting feature row, then call `commit(txn)` regardless of label.
5. Reject decreasing timestamps per stream/card; scorer itself does not guard
   against out-of-order rows, and its rolling deque assumes chronological input.
6. Carry only past state forward between chronological train, validation, and
   test periods. Never load a final-state pickle to evaluate earlier rows.

The implementation uses running all-history amount statistics for
`amount_vs_avg` and `amount_deviation`; counts for merchant/category/hour are
also cumulative. `txn_count_1h`, `txn_count_24h`, and `avg_amount_24h` filter
the prior seven-day deque to the relevant windows. `unique_merchants_7d` uses
that deque. `time_since_last_txn` and `distance_from_last_txn` refer to the
previous card transaction; `speed_kmh` is derived and capped at 2000. First-row
defaults are explicitly defined in both code/config (ratio 1, counts/average/
deviation/distance/speed/frequencies 0, gap 30 days, first flag 1).

### Observed leakage risk in saved state

The RF V2 `card_state.pkl` was loaded in memory and compared with both supplied
files. Its 999 card counts sum to 1,852,394, exactly the combined train+test row
count; every card's saved `n` equals its complete combined-dataset row count.
Saved last timestamps extend to 2021-01-01, after the final test timestamp.
This is a terminal all-data state and leaks future information if used to seed
train, validation, test, or demo transactions from those periods. It must not
seed any such replay. Build an empty replay state from the permitted prior rows
instead. The audit did not re-score the published RF metrics.

Other RF risks/unverified points:

- No RF V2 training script or split manifest is in the ZIP. The CSV comparison
  contains validation/test metrics but cannot prove how validation was made.
- Validation confusion counts sum to 259,335, but its timestamp boundaries
  and transaction IDs are not supplied. Whether that split was random or
  chronological remains unverified.
- 259,335 is exactly 20% of the supplied training-row count. That is
  consistent with a conventional 80/20 holdout, but does not establish whether
  it was random or the final chronological 20%; source code/manifest is needed.
- The test confusion counts sum to 555,719, exactly the supplied test size.
  The period is chronologically later, but scorer state handling during the
  original published evaluation remains unverified.
- `obscura_scorer.py` does not reject timestamps older than the card's current
  state and should be guarded by the replay/inference caller.
- RF V2's serialized artifacts report scikit-learn 1.6.1. Loading the
  preprocessing pickle under the pre-existing global 1.9.0 environment failed
  on a missing internal class. In the isolated pinned environment both the
  preprocessing pipeline (29 source columns) and RF model (43 transformed
  features) deserialized successfully. Prediction compatibility and parity
  with published metrics remain unverified. The global environment was not
  changed.

## Proposed chronological split

Preserve the supplied later `fraudTest.csv` period as final test. Stable-sort
`fraudTrain.csv` and choose a timestamp cutoff inside that period: earliest
training prefix for model fit, latest training tail for validation. Pick and
record the cutoff before fitting anything, using timestamp boundaries rather
than random row sampling. For the initial QSVM benchmark, take a small
contiguous chronological window from each partition, preserving its natural
label prevalence. Validation alone selects threshold; test is evaluated once.
The exact train/validation cutoff and sample windows remain to be fixed in the
Phase 2 run configuration before training.

## Candidate QSVM inputs

These six numerical inputs are explicitly present in the RF V2 numeric
configuration and scorer output:

- `log_amount` — compresses the long-tailed transaction amount.
- `amount_deviation` — all-history card spending deviation (zero until three
  earlier transactions, per the scorer).
- `avg_amount_24h` — recent card spending context.
- `txn_count_1h` — short-term transaction velocity.
- `time_since_last_txn` — temporal gap from the previous transaction.
- `distance_from_last_txn` — movement between consecutive merchant locations.

For the initial four-qubit run, use the first four listed features. They give
one amount signal and three distinct behavioral signals without including both
`amt` and its deterministic `log_amount` transform. Fit clipping/scaling on
training only and transform validation/test with those frozen parameters into
the feature-map angle range. Confirm distributions, missingness, and class
coverage after chronological sampling before training; no labels enter the
feature vector.

## Qiskit environment

Created `obscura_quantum/.venv` with Python 3.11 and installed the pinned
requirements. Verified versions: Qiskit 1.4.2, Aer 0.17.0, Qiskit Machine
Learning 0.8.2, NumPy 2.1.3, SciPy 1.15.2, scikit-learn 1.6.1, pandas 2.2.3.
Using a four-qubit, one-repetition full-entanglement `ZZFeatureMap`, the
Aer statevector simulator successfully constructed/transpiled a circuit and
the Qiskit fidelity kernel returned a genuine two-example matrix:

```text
[[1.0, 0.12638587033541948],
 [0.12638587033541948, 1.0]]
```

It was finite, symmetric, and had unit diagonal. This is an API/simulator smoke
check only; it is not dataset output, a trained classifier, or a fraud result.

## Phase 2 implementation plan

1. Add a streaming Sparkov loader that validates schema, types, nulls, labels,
   timestamps, and stable chronological order without copying the source files.
2. Implement a feature replay adapter matching RF V2's `compute_features` and
   `commit` behavior; test first-row defaults, same-time tie order, state reset,
   and no future access. Confirm RF artifact loading in the isolated pinned
   environment without altering the existing RF V2 package.
3. Freeze and document chronological train/validation/test cutoffs and the
   small natural-prevalence sample windows. Save row identifiers and per-split
   prevalence so the run is reproducible.
4. Fit imputing/clipping/scaling only on training features; map the four chosen
   features to `[0, π]`; persist the fitted transform and feature order.
5. Benchmark the actual four-qubit ZZ fidelity kernel on a small chronological
   sample before any classifier fit. Check finiteness, symmetry, diagonal,
   eigenvalue/PSD deviations, and runtime.
6. Train QSVC only after those data/kernel gates pass. Select threshold on
   validation only and compute final test metrics once.
7. Generate circuit and kernel diagnostics from that executed experiment, then
   report actual results and known limits. No frontend, FastAPI, or RF V2
   modifications are part of this next independent experiment phase.
