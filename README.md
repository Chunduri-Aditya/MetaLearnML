# MetaLearnML

A study with its code: can results on other tables tell you which recipe to try first on a new one? A
recipe is one way to clean a table plus one prediction method.

**The rule for claiming a faster search was not met.** On 15 OpenML datasets with three seeds each (run
`balanced-15-v1`), the median saving in tests of the default order against a random order was 0.0%, with a
95% interval from 0.0% to 50.0% ([report](benchmarks/reports/benchmark.md)). No saving is claimed.

- **The notes from other tables help a little.** An order learned from the other datasets agrees with
  the measured order better than chance: the median rank correlation is 0.568, against 0.022 for a
  random order.
- **A learned model is not needed for that.** A plain average of the results on the other datasets needed
  fewer tests than the learned order on 5 of the 15 datasets, the same number on 9 and more on 1. This was
  added after the results were known, so it is a hint and not a proof
  ([recorded run](docs/showcase/evidence/07-baseline.txt)).
- **There is little to shorten.** The stored times to fit and score every recipe add up to 57 seconds for
  the median dataset, and to more than 5 minutes on 4 of the 15
  ([recorded run](docs/showcase/evidence/12-study.txt), part e).

The [study](docs/STUDY.md) has the data, the commands, every result with its file and line, the limits,
what would change the conclusion, and what other tools do. This page gives the finding in short and then
describes the tool that made the measurements.

## The finding

### The benchmark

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

### Added after the benchmark (exploratory)

The benchmark compares the learned order with a random one. A fairer opponent is a plain average
order: try first what did best on average on the other datasets. It learns nothing. This
comparison was added after the results were known. It is exploratory and not part of the criterion
above, and the published tables are unchanged.

```bash
python scripts/baseline_replay.py
```

It reads the stored result rows, runs no recipe and checks itself against the published summary.
It needs the packages from [Development and CI](#development-and-ci). The count is the number of
tests until the regret is at most 0.05, at the test budgets of the benchmark, against a random
order ([recorded run](docs/showcase/evidence/07-baseline.txt)):

| Order | Datasets with fewer tests | Same | More | Median saving | 95% interval |
|---|---:|---:|---:|---:|---:|
| Average order | 6 | 9 | 0 | 0.0% | 0.0% to 66.7% |
| Meta only (learned) | 5 | 8 | 2 | 0.0% | 0.0% to 40.0% |
| Proxy plus meta (default) | 6 | 7 | 2 | 0.0% | 0.0% to 50.0% |

What it means:

- The learned order shows no gain over the plain average. Against the learned order alone, the
  average order needs fewer tests on 5 datasets, the same number on 9 and more on 1.
- The budgets of the benchmark are coarse (1, 3, 5, 7 or 9, 10 and so on). An exploratory count in the
  recorded run ([12-study.txt](docs/showcase/evidence/12-study.txt)), made after the results were known,
  goes test by test. It is no result of this project, and no saving is claimed from it. There the average
  order is ahead of a random order on 14 of the 15 datasets and the learned order on 13. On 7 datasets a
  random order needs fewer than 2 tests, so there no order can gain a whole test. Against the learned
  order the average order needs fewer tests on 5 datasets, the same number on 8 and more on 2. The
  benchmark did not store the exact places of the learned order, so
  `python scripts/baseline_replay.py --study` builds that order again from the stored rows, in about
  half a minute, and checks it against the 45 published rank correlations.
- On six of the 15 datasets a random order has a good enough recipe at the first test, so there no
  order can save anything at these budgets.
- On four tables outside the 15, the learned order led to the best recipe sooner than a random order on
  1 ([recorded run](docs/showcase/evidence/08-demo.txt)).

Whether the engine should use the average order is an open decision. It does not use it today.

## The tool in plain words

**What it is.** A tool that takes a table, such as a spreadsheet saved as CSV, and finds a
way to predict one of its columns. It tests many recipes, picks the best and saves it for
use on new rows. A recipe is one way to clean the numbers plus one prediction method. It
also keeps notes on past tables and uses them to guess which recipes to try first. The notes
start empty, so they can play a part from the second run on.

**Why it exists.** Think of an analyst who gets a new table every week. No recipe is best for
every table, so she tests dozens each time, and each test makes her wait. She has done this
on many tables before. Can those old results tell her where to start?

**How it helps.** She gives one command, a file and a column name. She gets the winning
recipe, a score on rows the search never saw, the score of always guessing the same answer to
compare it with, and a saved model. A second command fills in that column for new rows. The
answer to her question stands at the top of this page: so far the notes do not save tests reliably.

See the [demo page](docs/showcase/index.html), or run the demo after `make setup`:

```bash
make demo
```

It needs no key and no download, shows its progress and checks its own claims at the end. In the
[recorded run](docs/showcase/evidence/08-demo.txt) the first three tables took 14 seconds together and
the last one 173 seconds. How long the last one takes depends on what else the computer does: another
run needed [almost 18 minutes](docs/showcase/evidence/01-demo-rerun.txt).

**What is still open.** The everyday command starts without notes, unless you ask for the
[stored ones](#quick-start). The demo page lists what the tool does not do yet and what the owner
has to decide or check next. Open the page in a browser from a copy of the project.

## The tool in technical terms

**What it is:** an AutoML engine for tables. **Why:** trying every candidate pipeline on a new table costs many full cross validation runs. **Result:** see [the finding](#the-finding).

**State:** first commit 11/2025, not deployed.

**Run it** from a clone of this repository (Python 3.11). The first run has no stored history, so it does not use the learned order.

```bash
make setup && source .venv/bin/activate
python main.py --autopilot examples/data/iris.csv --label species
```

## Supported scope

- Supervised tabular classification and regression
- Numeric and categorical feature columns, including missing values. A True/False column counts as
  numbers, also when it has empty cells ([recorded run](docs/showcase/evidence/10-true-false-columns.txt))
- Binary and multiclass labels
- scikit-learn estimators and PyTorch MLP candidates in the registry
- Macro F1 by default for classification and R² by default for regression

Free-text feature columns are unsupported in v2. When the command refuses a table, for this or
another reason, it prints the reason on one line and exits with code 2. Time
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

The report lands in `experiments/reports/` and the selected pipeline in `saved_models/`. The last
lines of the output name both. Under the test score the output shows what always guessing the same
answer scores on the same rows. A winner that is not clearly better has learned little.

To do the same in the browser, start the page and open http://localhost:8501:

```bash
make ui
```

Pick the bundled iris sample or upload a CSV, choose the target column and press
**Run search**. When the guessed task is wrong, set it under **Task** first. Under **Columns to
leave out** you can drop columns. The page says in one
sentence which pipeline won, shows its test score and draws the candidates that come close to it.
The table of all ranked candidates is on the second tab. Under the result you can upload new rows
and download them with their predictions. It runs the same search as the command above and writes
to the same folders.

Run your own CSV from the command line the same way:

```bash
python main.py --autopilot /path/to/table.csv --label target
```

The defaults reserve 20% for untouched testing, select with five fold cross validation and
use seed 42. The default order is proxy plus meta. By rank correlation it is weaker than the learned
order alone (0.407 against 0.568), because the quick trial of the cleaning steps is hardly better than
chance (0.029). By the tests needed it is not: against the learned order it needs fewer on 2 of the 15
datasets, the same number on 12 and more on 1
([recorded run](docs/showcase/evidence/12-study.txt), part f). `--ordering meta` leaves the quick trial
out. Which of the two should be the default is an open decision. On a fresh clone there is no stored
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

`--benchmark-notes` orders the recipes with the stored notes of the benchmark, also on the first
run. A run uses the notes on the 8 classification or the 7 regression tables, whichever fits its
task. An order only matters when some recipes stay untested, and by default a search with 20 recipes
or fewer tests them all. So set a limit with it:

```bash
python main.py --autopilot /path/to/table.csv --label target --benchmark-notes --max-candidates 5
```

**It can end with a weaker winner.** On the four tables of the demo, which are not in the notes,
five tests with this option were compared with five tests without any notes. The winner had the same
score on one and a lower one on three: 0.9791 against 0.9929 macro F1 on `wine`, 0.3817 against
0.4714 R² on `diabetes` and 0.9735 against 0.9826 macro F1 on `digits`, all by cross validation
([recorded run](docs/showcase/evidence/13-benchmark-notes.txt)). The builder of the option chose the
first three before the first run, because they are small. `digits` was added after their results
were known. Four tables give a count and not a rate, but they are no reason to use the option, so it
is off by default. The stored notes hold results for the two default metrics alone. The bundled iris
sample is one of the 15 tables, so there the order already knows the answer, and the output says so.
It looks at the file name alone: a benchmark table under another name is not noticed, and another
table with such a name is.

Use `--exhaustive` to bypass candidate budgets and target-based stopping. `python main.py`
without arguments lists every option.

The tool guesses from the target column whether to pick a class or to estimate a number, and the
output names the guess. Whole numbers that repeat, such as ages, can be taken for classes. Set the
task yourself with `--task regression` or `--task classification`:

```bash
python main.py --autopilot people.csv --label age --task regression
```

A customer number or a date differs in nearly every row and seldom helps on new rows. The output
names such a column when it holds text or dates. It names a column of whole numbers only when the
column name ends in `_id`, so look for the others yourself
([recorded run](docs/showcase/evidence/check3-tests.txt)). All of them are used unless you leave them
out. `--drop` takes one column and can be given more than once
([recorded run](docs/showcase/evidence/09-leave-columns-out.txt)):

```bash
python main.py --autopilot customers.csv --label stayed --drop customer_id --drop joined
```

Then use the saved pipeline on new rows, a CSV with the same columns and without the target:

```bash
python main.py --predict saved_models/people_best_pipeline --input new_people.csv --output predicted.csv
```

`predicted.csv` holds the same rows with one more column, here `predicted_age`. The last line of a
search prints the `--predict` command for the pipeline it just saved.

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
fails if more than 5% are rejected or fewer than 20 valid rows remain. A search still finishes
and writes its report then, and its output says why the history was not used. The same holds for a
history file that cannot be read as a CSV at all, for example an empty one. The file is left as it is.

For a local file, `dataset_checksum` covers the file, the name of the target column and the names of
the columns left out with `--drop`. Runs on two targets of one table are two tasks, and the history
keeps the rows of both. Rows of an older version, whose checksum covers the file alone, get the new
checksum at the next run on the same table.

## Loading a saved pipeline

The iris quick start writes its pipeline to `saved_models/iris_best_pipeline`. Put new flowers into
a CSV with the same columns and run:

```bash
python main.py --predict saved_models/iris_best_pipeline --input new_rows.csv
```

It prints the rows with one more column, `predicted_species`
([recorded run](docs/showcase/evidence/06-predict.txt)). With `--output FILE` it writes them into a
file. A target column in the new file plays no part. When the file already has a column
`predicted_species`, that one stays and the new one is named `predicted_species_new`. When a column
is missing, or holds text where the training table had numbers, when the rows have more cells than the
header line ([recorded run](docs/showcase/evidence/11-broken-files.txt)), or when a file of the saved
pipeline is damaged, the command says so on one line and exits with code 2. It gives the predicted
value alone and not how sure the model is. Your own cells come back as they are written in the file,
so a code such as `007` stays `007` and an empty cell stays empty.

Load only pipelines that you created or trust. The network weights are loaded as plain
tensors, but the preprocessor, the label encoder and scikit-learn models are joblib files,
and loading a joblib file can run code.

Normal runs persist a directory containing the fitted preprocessor, fitted estimator or
state, label encoder, expected columns/types, candidate configuration, metric metadata,
and package/schema versions.

The folder is named after the CSV file. A later run on a table with the same name, columns and
target replaces it. A table of the same name with other columns or another target gets its own
folder, with eight more characters in the name.

From Python the same pipeline takes a DataFrame. Run this from the repository root:

```python
import pandas as pd

from engine.predictor import BestModelPredictor

predictor = BestModelPredictor(bundle_path="saved_models/iris_best_pipeline")
row = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
predictions = predictor.predict_dataframe(pd.DataFrame([row]))
print(predictions)
```

The old results-CSV predictor constructor remains as a deprecated compatibility adapter.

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

The API has no login, so `make web` listens on this computer alone. To let other computers on a
network you trust reach it, run `make web WEB_HOST=0.0.0.0`.

Graph records store candidate IDs, model identity/family, structured preprocessing,
objective/display metric values, and provenance. Ranking queries sort by the maximized
objective rather than by a natural metric whose direction may differ.

## Limitations

- Evidence applies only to the named 15-dataset suite, three outer seeds, and the fixed
  28–36-pipeline universe; it does not establish global model optimality.
- Fifteen datasets are few. On six of them a random order has a good enough recipe at the first test,
  and at the test budgets every interval reaches zero. The same question could be asked of a public
  store of results without fitting a recipe. [TabArena](https://github.com/autogluon/tabarena) lists
  its results per method at under 1 MB; its README names no licence for them (read on 2026-12-30).
  Nothing was downloaded.
- Nobody can check that the rule for claiming a speedup was set before the results were known. The
  rule, the code and the results entered git in one commit (`2fca9e3`, 2026-08-20).
- The recipes are few and plain: one fixed setting for each of 7 classification or 9 regression
  models, from scikit-learn and small PyTorch networks. There is no LightGBM, XGBoost, CatBoost or
  pretrained table model. Whether a tool that has them finds a better model for your table was not
  measured here.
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
