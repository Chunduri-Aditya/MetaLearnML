# MetaLearnML

An AutoML engine for tables that tests one question: can results on other datasets tell you which model pipeline to try first?

**Why:** trying every candidate pipeline on a new table costs many full cross validation runs.

**Result:** on 15 OpenML datasets with 3 seeds, an order learned only from the other datasets reached a median Spearman rank correlation of 0.568 with the measured order, against 0.022 for random order. The default order of the engine reached 0.407. **The criterion for claiming a search speedup was not met.** [Benchmark report](benchmarks/reports/benchmark.md)

**State:** first commit 11/2025, not deployed.

**Run it** from a clone of this repository (Python 3.11). The first run has no stored history, so it does not use the learned order.

```bash
make setup && source .venv/bin/activate
python main.py --autopilot examples/data/iris.csv --label species
```

## Evidence

The published `balanced-15-v1` benchmark covers eight classification and seven
regression OpenML tasks, three outer seeds, five inner folds, and 28–36 candidate
pipelines. Exhaustive search is the reference only within that fixed candidate universe.

| Published result | Value |
|---|---:|
| Median saving in pipeline runs against random order (default order, regret at most 0.05) | 0.0% |
| 95% interval of that saving, bootstrap over datasets | 0.0% to 50.0% |
| Candidate-run failures retained in denominators | 18 |

The median saving is 0.0 percent and its 95 percent interval runs from 0.0 to 50.0 percent,
so the criterion for claiming a speedup is not met.

| Order of the candidates | Median Spearman with the measured order |
|---|---:|
| Random | 0.022 |
| Proxy only | 0.029 |
| Meta only (learned from the other datasets) | 0.568 |
| Proxy plus meta (default) | 0.407 |

The values in both tables come from the committed [benchmark report](benchmarks/reports/benchmark.md)
and [aggregate summary](benchmarks/results/aggregate_summary.json).

## Supported scope

- Supervised tabular classification and regression
- Numeric and categorical feature columns, including missing values
- Binary and multiclass labels
- scikit-learn estimators and PyTorch MLP candidates in the registry
- Macro F1 by default for classification and R² by default for regression

Free-text feature columns are unsupported in v2 and cause an actionable error. Time
series, image, audio, multilabel, survival, and unsupervised tasks are outside the current
scope. Unseen categorical values are handled by fitted bundle preprocessors.

## Quick start

Python 3.11 and CPU execution are the supported defaults. `make setup` builds `.venv` with
`python3.11`, or with [uv](https://docs.astral.sh/uv/) when `python3.11` is not on your PATH.
It stops with a message when it finds neither, or when an existing `.venv` uses another
Python version.

```bash
git clone https://github.com/Chunduri-Aditya/MetaLearnML.git
cd MetaLearnML
make setup
source .venv/bin/activate
```

Try it on the bundled sample, the 150 row iris table from scikit-learn. On an Apple M3 Pro CPU it runs in under a minute:

```bash
python main.py --autopilot examples/data/iris.csv --label species
```

The report lands in `experiments/reports/` and the selected pipeline in `saved_models/`.

To do the same in the browser, start the page and open http://localhost:8501:

```bash
make ui
```

Pick the bundled iris sample or upload a CSV, choose the target column and press
**Run search**. The page says in one sentence which pipeline won, shows its test score and
draws the candidates that come close to it. The table of all ranked candidates is on the
second tab. It runs the same search as the command above and writes to the same folders.

Run your own CSV from the command line the same way:

```bash
python main.py --autopilot /path/to/table.csv --label target
```

The defaults reserve 20% for untouched testing, select with five fold cross validation and
use seed 42. The default order is proxy plus meta. On a fresh clone there is no stored
history, so the first run falls back to an order without the learned part. The learned order
starts once at least 20 compatible history rows exist. Rows from the same table count too, so
a second run on iris learns from the first iris run and not from other datasets. Useful
controls include:

```bash
python main.py \
  --autopilot /path/to/table.csv \
  --label target \
  --test-ratio 0.2 \
  --cv-folds 5 \
  --seed 42 \
  --ordering random \
  --no-use-proxy \
  --no-use-meta-learning \
  --max-candidates 10
```

Use `--exhaustive` to bypass candidate budgets and target-based stopping. `python main.py`
without arguments lists every option.

## Evaluation contract

1. Raw rows are split into development and untouched test partitions before metadata or
   label encoders are fitted.
2. Classification uses a stratified outer split and `StratifiedKFold`; regression uses
   seeded random splitting and `KFold`.
3. Each preprocessing strategy is fitted separately inside each training fold.
4. PyTorch early stopping receives only a deterministic subset of that fold's training
   rows. The CV validation fold is scored once afterward.
5. After selection, the chosen pipeline is refitted on all development rows and evaluated
   once on test rows.

Reports keep `selection_cv_mean`, `selection_cv_std`, `test_score`, objective values, and
the direction-adjusted generalization gap separate. RMSE and MAE are displayed in their
natural positive form even though their internal objectives are maximized.

## Candidate and history schemas

A candidate is a structured model identity, preprocessing strategy, and training
configuration. Its full ID is the SHA-256 of canonical JSON; twelve characters are used
only as a display prefix. Human-readable preprocessing names are labels, not the source
of truth.

The meta-feature schema is deterministic and includes dataset metadata, exact model
identity, model family, and four preprocessing component blocks. Every block includes
explicit `none` and/or `unknown` values. A fitted meta-model stores the schema version,
schema hash, ordered features, registry snapshot, scaler, estimator, task, and metric;
incompatible artifacts fail safely.

Mutable production history remains ignored at `experiments/meta_train.csv`. Its committed
schema is [meta_train.schema.json](experiments/meta_train.schema.json). The non-overwriting
legacy migration command is:

```bash
python scripts/migrate_meta_history.py \
  --input experiments/legacy_meta_train.csv \
  --output experiments/meta_train_v2.csv
```

Missing columns fail validation. Invalid rows are summarized by reason, and training
fails if more than 5% are rejected or fewer than 20 valid rows remain.

## Loading a saved pipeline

Normal runs persist a directory containing the fitted preprocessor, fitted estimator or
state, label encoder, expected columns/types, candidate configuration, metric metadata,
and package/schema versions.

The iris quick start writes its bundle to `saved_models/iris_best_pipeline`. Run this from the
repository root:

```python
import pandas as pd

from engine.predictor import BestModelPredictor

predictor = BestModelPredictor(bundle_path="saved_models/iris_best_pipeline")
row = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
predictions = predictor.predict_dataframe(pd.DataFrame([row]))
print(predictions)
```

The old results-CSV predictor constructor remains as a deprecated compatibility adapter.

Load only bundles that you created or trust. The network weights are loaded as plain
tensors, but the preprocessor, the label encoder and scikit-learn models are joblib files,
and loading a joblib file can run code.

## Reproducing the benchmark

The OpenML benchmark snapshots are not stored in this repository. The reviewed manifest and lock
pin OpenML task/dataset versions, targets, licenses, provider checksums, and local
snapshot SHA-256 values. Downloads go to the ignored `benchmarks/cache/` directory.

```bash
python -m pip install -r benchmarks/environment/requirements-lock.txt
make benchmark-fetch
make benchmark-smoke
make benchmark-full
make benchmark-report-check
```

`benchmark-smoke` is offline and generates two local fixtures. `benchmark-report-check`
rebuilds the report files from the stored result rows in a temporary directory and compares
hashes. It does not repeat the measurements. The full
benchmark workflow is manual and sharded; it uploads results for review and never commits
or publishes changed evidence automatically.

The published run was made from uncommitted code, before the v2 engine was first committed.
The exact code of that run cannot be checked out.

Committed evidence includes:

- [dataset manifest](benchmarks/datasets.yaml) and [reviewed lock](benchmarks/datasets.lock.json);
- [benchmark configuration](benchmarks/benchmark_config.yaml);
- the exact published [Python dependency lock](benchmarks/environment/requirements-lock.txt);
- compressed [candidate rows](benchmarks/results/candidate_results.csv.gz) and
  [method rows](benchmarks/results/method_results.csv);
- [per-dataset summary](benchmarks/results/per_dataset_summary.csv), aggregate JSON, and
  environment metadata;
- the [methodology/report](benchmarks/reports/benchmark.md); and
- deterministic figures in [benchmarks/figures](benchmarks/figures).

## Development and CI

[![CI](https://github.com/Chunduri-Aditya/MetaLearnML/actions/workflows/ci.yml/badge.svg)](https://github.com/Chunduri-Aditya/MetaLearnML/actions/workflows/ci.yml)

The tests and the benchmark targets need a few packages that the quick start does not
install. Add them once, in the versions that CI uses:

```bash
python -m pip install -r benchmarks/environment/requirements-lock.txt
```

```bash
make lint
make test
make benchmark-smoke
make benchmark-report-check
```

The default CI job runs Ruff, the service-free pytest suite with a 70% maintained-code
coverage gate, an end-to-end CPU search, the offline benchmark smoke profile, and the
deterministic evidence check. The live Neo4j test is opt-in:

```bash
RUN_NEO4J_TESTS=1 pytest -q tests/integration/test_neo4j.py
```

## Architecture

```text
raw table
  -> outer development/test split
  -> development-only metadata + label encoding
  -> canonical candidate universe
  -> registry/random/proxy/meta/proxy+meta ordering
  -> shared fold-local evaluator (sequential or parallel)
  -> selected candidate refit on development rows
  -> one untouched-test evaluation
  -> saved pipeline + schema-v2 history + reports
```

Properties of the v2 engine:

- typed, content-addressed candidate records;
- versioned meta-feature and experiment-history schemas;
- exact model identity plus model-family features;
- fold-local preprocessing and deterministic splits;
- independent registry, random, proxy, meta, and proxy+meta ordering;
- complete preprocessing/model bundles that accept raw DataFrames; and
- a pinned, leave-one-dataset-out benchmark with committed result rows and plots.

Key modules:

- `engine/meta_features.py` — canonical feature schema and compatibility hash
- `engine/meta_history.py` — validated schema-v2 experiment records
- `engine/splitting.py` — outer and inner split definitions
- `engine/candidate_evaluator.py` — shared fold and final evaluation
- `engine/search.py` — candidate generation, ordering, and sequential/parallel execution
- `engine/bundle.py` — complete pipeline persistence and raw-row reload
- `benchmarks/` — pinned data provenance, protocol, analysis, results, and figures

## Optional Neo4j and FastAPI components

Set `NEO4J_URI`, `NEO4J_USER`, and `NEO4J_PASSWORD` to enable additive graph logging.
Run the read API with:

```bash
make web
```

The API has no login and `make web` listens on all network interfaces. Use it only on a
network you trust.

Graph records store candidate IDs, model identity/family, structured preprocessing,
objective/display metric values, and provenance. Ranking queries sort by the maximized
objective rather than by a natural metric whose direction may differ.

## Limitations

- Evidence applies only to the named 15-dataset suite, three outer seeds, and the fixed
  28–36-pipeline universe; it does not establish global model optimality.
- The published method runtime plot uses measured fold times with replay-equivalent
  ordering overhead. A separately controlled cold wall-clock study remains future work.
- On the dataset `micro-mass` the default order lost quality at 10 runs: macro F1 0.797
  against 0.915 for the exhaustive search.
- Candidate failures are retained. The power transformation failed on 18 candidate runs, all
  on the dataset `house-prices-nominal`
  ([candidate rows](benchmarks/results/candidate_results.csv.gz)).
- Meta-ranking has a cold-start limitation when fewer than 20 compatible history rows
  exist.
- Text columns and non-tabular tasks are unsupported.

## License

This project uses the [MIT License](LICENSE).

## How this was built

Built with AI coding agents as a supporting tool. The architecture, the thinking and the planning are mine.
