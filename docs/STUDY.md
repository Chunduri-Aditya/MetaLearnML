# Study: can results on other tables tell which recipe to try first?

Written on 2026-12-30 from the committed results of the run `balanced-15-v1`. A recipe is one way to
clean a table plus one prediction method.

## The answer

The rule for claiming a faster search was not met. On 15 OpenML datasets with three seeds each (run
`balanced-15-v1`), the median saving in tests of the default order of the tool against a random order was
0.0%, with a 95% interval from 0.0% to 50.0%. This study claims no saving.

The notes from other tables help a little. An order learned from the other datasets agrees with the
measured order better than chance: the median rank correlation is 0.568, against 0.022 for a random
order.

A learned model is not needed for that. A plain average, which tries first what did best on average on
the other datasets, needed fewer tests than the learned order on 5 of the 15 datasets, the same number
on 9 and more on 1. This comparison was added after the results were known, so it is a hint and not a
proof.

There is also little to shorten. The stored times to fit and score every recipe add up to 57 seconds
for the median dataset, and to more than 5 minutes on 4 of the 15.

## The question

People who fit many models on every new table pay for each fit with waiting time. If they have done this on
other tables before, can those results tell them which recipe to try first?

Three orders were compared with a random one, and a fourth was added later:

| Order | What it uses |
|---|---|
| Quick trial (`proxy`) | a quick test of the four cleaning steps on up to 512 rows of the new table |
| Learned (`meta`) | a random forest, fitted on the stored results of the other datasets, that predicts the score of each recipe from simple properties of the table: its size, the kinds of columns, the classes and the share of empty cells |
| Default (`proxy_meta`) | the recipes of the three best cleaning steps of the quick trial first, in the learned order |
| Random | 20 shuffles, seeds 0 to 19 |
| Average, added later | the mean result of each recipe on the other datasets. No model and no property of the new table |

## Data and measurement

- **Datasets:** 15 from OpenML, eight for classification and seven for regression, from 150 to 48,842
  rows. The [lock file](../benchmarks/datasets.lock.json) pins version, target, licence and checksum.
- **Recipes:** four fixed ways to clean the table times 7 classification or 9 regression models, so 28
  or 36 per dataset ([configuration](../benchmarks/benchmark_config.yaml)).
- **Score:** five fold cross validation on 80% of the rows, macro F1 or R², for the seeds 13, 42 and 97.
- **Notes:** when a dataset is ordered, all of its own results are taken out of the notes.
- **Good enough:** a recipe that is at most 5% of the way down from the best recipe to the worst.
- **Tests needed:** the number of tests until a good enough recipe was met. The benchmark looks at fixed
  points only: after 1, 3, 5, 7 or 9, 10, 14 or 18 and all tests.
- **The rule for a claim:** the whole 95% interval of the median saving of the default order against
  random lies above zero, and after 10 tests the quality kept is at least 95% and the regret on the
  test part at most 0.05.

## Results of the benchmark

Every figure below stands on the line that its row names. A test compares them.

| The rule | Figure | Measured on | File and line |
|---|---:|---|---|
| Median saving in tests, default order against random | 0.0% | 15 datasets, 3 seeds | `benchmarks/reports/benchmark.md:11` |
| 95% interval of that median, bootstrap over datasets | 0.0% to 50.0% | the same | `benchmarks/reports/benchmark.md:11` |
| Quality kept after 10 tests, default order, median | 100.0% | the same | `benchmarks/reports/benchmark.md:12` |
| Regret on the test part after 10 tests, median | 0.0 | the same | `benchmarks/reports/benchmark.md:13` |
| Failed runs of a recipe, kept in the count | 18 | all runs | `benchmarks/reports/benchmark.md:14` |

The interval touches zero, so the rule is **not met**. The other two conditions hold.

| Median rank correlation with the measured order | Figure | Measured on | File and line |
|---|---:|---|---|
| Random order | 0.021622 | 15 datasets, 3 seeds, 20 shuffles | `benchmarks/reports/benchmark.md:45` |
| Quick trial alone | 0.028847 | 15 datasets, 3 seeds | `benchmarks/reports/benchmark.md:46` |
| Learned order | 0.567568 | the same | `benchmarks/reports/benchmark.md:47` |
| Default order | 0.406976 | the same | `benchmarks/reports/benchmark.md:48` |

One dataset lost quality. After 10 tests the winner of the default order scored clearly lower than the winner
of all recipes:

| Macro F1 on the test part of `micro-mass` | Figure | Measured on | File and line |
|---|---:|---|---|
| Winner of all recipes / winner of the default order after 10 tests | 0.915412 / 0.796795 | 1 dataset, median of 3 seeds | `benchmarks/reports/benchmark.md:35` |

## Results that were added later

These were worked out after the results above were known. They use the stored rows and run no recipe.
They are exploratory: they can suggest a new test and cannot replace one.

At the fixed points of the benchmark:

| Tests needed, datasets with fewer / same / more | Figure | Measured on | File and line |
|---|---:|---|---|
| Average order against random | 6 / 9 / 0 | 15 datasets, median of 3 seeds | `docs/showcase/evidence/07-baseline.txt:28` |
| Learned order against random | 5 / 8 / 2 | the same | `docs/showcase/evidence/07-baseline.txt:29` |
| Default order against random | 6 / 7 / 2 | the same | `docs/showcase/evidence/07-baseline.txt:30` |
| Average order against learned | 5 / 9 / 1 | the same | `docs/showcase/evidence/07-baseline.txt:35` |
| Average order against default | 6 / 7 / 2 | the same | `docs/showcase/evidence/07-baseline.txt:36` |
| Default order against learned | 2 / 12 / 1 | the same | `docs/showcase/evidence/12-study.txt:83` |

In each of these six rows the median saving is 0.0% and its interval starts at 0.0%.

The default order differs from the learned one only by the quick trial, which puts one of the four cleaning
steps last. By rank correlation that makes it weaker (0.407 against 0.568), and the quick trial alone is
hardly better than chance (0.029 against 0.022). By the tests needed it is not weaker: the two differ on
three datasets only. So the record gives no clear reason to change the default, and none to keep the
quick trial.

The fixed points are coarse. The recorded output `docs/showcase/evidence/12-study.txt` (lines 64 and 65)
holds an exploratory count, test by test, of both orders against a random one. It was made after the results
were known and is no result of this study. Counted the same way, the learned order is not ahead of the
average:

| Tests needed, counted one by one, fewer / same / more | Figure | Measured on | File and line |
|---|---:|---|---|
| Average order against learned | 5 / 8 / 2 | 15 datasets, median of 3 seeds | `docs/showcase/evidence/12-study.txt:66` |
| Datasets where a random order needs fewer than 2 tests | 7 | the same | `docs/showcase/evidence/12-study.txt:67` |

On those 7 datasets no order can gain a whole test on a random one. The random order has no single place
here: its mean place is worked out from the number of good recipes. The numbers of the count against it, and
the size of each difference in percent, are left in the recorded output, because this study claims no saving.

The benchmark did not store the exact places of the learned order. They were built again: the same ranker
was fitted on the stored rows, each time without the dataset it orders. The rank correlations of all 45
runs came out as published:

| Check and comparison | Figure | Measured on | File and line |
|---|---:|---|---|
| Largest difference to the published rank correlations | 0.000000 | 45 runs | `docs/showcase/evidence/12-study.txt:45` |
| Median rank correlation of the average order | 0.658 | 45 runs | `docs/showcase/evidence/12-study.txt:70` |
| Datasets where the average order has the higher one | 8 of 15 | 15 datasets, median of 3 seeds | `docs/showcase/evidence/12-study.txt:75` |
| 95% interval of the median difference, average minus learned | -0.139 to 0.120 | the same | `docs/showcase/evidence/12-study.txt:75` |

So the two are not reliably apart. "The average does as well" means here that no gain of the learned model
was found, and not that they were shown to be equal.

## How long the search takes

| Stored time to fit and score every recipe of a dataset, added up | Figure | Measured on | File and line |
|---|---:|---|---|
| Median / smallest / largest, in seconds | 57 s / 4 s / 1,686 s | 15 datasets, median of 3 seeds, Apple M3 Pro | `docs/showcase/evidence/12-study.txt:79` |
| Datasets above 5 minutes | 4 | the same | `docs/showcase/evidence/12-study.txt:79` |
| All runs of the benchmark together, in hours | 3.2 | 45 runs | `docs/showcase/evidence/12-study.txt:80` |

These are single times added up, as if one recipe ran after the other. They were taken while up to four
recipes ran side by side. No order was timed from start to end, so nothing here says how much time an
order would change.

## Four more tables

The demo takes the notes on all 15 datasets to four tables that ship with scikit-learn and are not in the
notes. It tests every recipe on them and counts the tests up to the best one. For the random order the count
is a mean:

| Tests until the best recipe, learned / random | Figure | Measured on | File and line |
|---|---:|---|---|
| `breast_cancer` | 3 / 5.0 | 1 table, 1 seed | `docs/showcase/evidence/08-demo.txt:100` |
| `wine` | 9 / 5.0 | the same | `docs/showcase/evidence/08-demo.txt:101` |
| `diabetes` | 7 / 6.3 | the same | `docs/showcase/evidence/08-demo.txt:102` |
| `digits` | 22 / 14.3 | the same | `docs/showcase/evidence/08-demo.txt:103` |
| Tables where the learned order was sooner | 1 of 4 | 4 tables | `docs/showcase/evidence/08-demo.txt:107` |

The command `main.py` can use the same notes on a first run with the option `--benchmark-notes`: those on the
8 classification or the 7 regression datasets, whichever fits the task. With five
tests its winner had the same score on one and a lower one on three of these tables, compared with five tests
without any notes:

| Cross validation score after 5 tests, without notes / with the stored notes | Figure | Measured on | File and line |
|---|---:|---|---|
| `breast_cancer`, macro F1 | 0.9717 / 0.9717 | 1 table, 1 seed | `docs/showcase/evidence/13-benchmark-notes.txt:14`, `docs/showcase/evidence/13-benchmark-notes.txt:22` |
| `wine`, macro F1 | 0.9929 / 0.9791 | the same | `docs/showcase/evidence/13-benchmark-notes.txt:46`, `docs/showcase/evidence/13-benchmark-notes.txt:54` |
| `diabetes`, R² | 0.4714 / 0.3817 | the same | `docs/showcase/evidence/13-benchmark-notes.txt:78`, `docs/showcase/evidence/13-benchmark-notes.txt:86` |
| `digits`, macro F1 | 0.9826 / 0.9735 | the same | `docs/showcase/evidence/13-benchmark-notes.txt:110`, `docs/showcase/evidence/13-benchmark-notes.txt:118` |
| `wine`, macro F1 on the 36 test rows | 0.9710 / 1.0000 | the same | `docs/showcase/evidence/13-benchmark-notes.txt:47`, `docs/showcase/evidence/13-benchmark-notes.txt:55` |

The last row goes the other way: on the few test rows of `wine` the winner found with the notes did better.
On the test rows of the other three tables the scores compare as they do in cross validation.

The builder of the option chose the first three before the first run, because they are small. How the learned
order does on them in the demo was known by then. `digits` was added after their results were known. So these
are counts on four tables and not a rate.

On the first three, the first five recipes without notes already held the best one by cross validation. The recipes
of one cleaning step then stand in an arbitrary order (`engine/search.py`), so this is no merit of that order.

## Limits

- The results hold for these 15 datasets, these 28 or 36 recipes and one computer.
- Fifteen datasets are few, and only eight or seven of them share a task. At the fixed points every interval
  reaches zero. The same question could be asked of a public store of results without fitting a recipe. The
  README of [TabArena](https://github.com/autogluon/tabarena) speaks of 51 datasets and lists the results per
  method at under 1 MB. It names no licence for the results (read on 2026-12-30). Nothing was downloaded.
- The recipes are few and plain: one fixed setting for each of 7 classification or 9 regression models, from
  scikit-learn and small PyTorch networks. There is no LightGBM, XGBoost, CatBoost or pretrained table model.
  With so few and mostly quick recipes there is little that an order could save, and nothing here says how the
  orders would do among stronger and slower ones.
- On six of the 15 datasets a random order has a good enough recipe at the first fixed point already. No
  order can be better there
  ([recorded output](showcase/evidence/07-baseline.txt), lines 10 to 24).
- Nobody can check that the rule for a claim was set before the results were known. The rule, the code and the
  results entered git in one commit (`2fca9e3`, 2026-08-20). The output of `scripts/baseline_replay.py` calls it
  "pre-set"; the repository cannot show that. The rule was not met, so no claim rests on it.
- The published run was made from uncommitted code. Its exact version cannot be checked out.
- The learned order was tested in one form: one random forest with fixed settings and simple properties of
  a table. Another ranker could do better.
- The benchmark itself was not run again for this study. It needs the downloads from OpenML, and the stored
  times of its recipes alone add up to 3.2 hours.

## What would change the conclusion

- An interval of the saving that lies wholly above zero in a new test, with a plan that was committed before
  the first look at the results.
- A learned order that needs fewer tests than the plain average on clearly more datasets than it loses, on
  datasets that play no part here.
- Recipes that take minutes each. Then one test fewer would matter more than it does here.

## What other tools do

None of these was run here, so this is no comparison. It is what their own pages say, read on 2026-12-30.

- **FLAML** has a package that uses earlier runs to "mine good hyperparameter configurations across
  different datasets offline". It then recommends one for a new table from information "such as the size of
  the dataset" ([zero shot AutoML](https://github.com/microsoft/FLAML/blob/main/website/docs/Use-Cases/Zero-Shot-AutoML.md)).
- **AutoGluon** 1.0 brought a "learned model hyperparameters portfolio", obtained from TabRepo
  ([notes of 1.0.0](https://github.com/autogluon/autogluon/blob/master/docs/whats_new/v1.0.0.md)). About its
  preset "extreme" the notes of 1.5 say: "Whereas 1.4 used a mixed portfolio that changed depending on data
  size, 1.5 uses a single fixed portfolio for all datasets"
  ([notes of 1.5.0](https://github.com/autogluon/autogluon/blob/master/docs/whats_new/v1.5.0.md)).
- **Auto-sklearn 2.0**: its paper calls the technique it uses to learn from other datasets "new, simple and
  meta-feature-free" ([abstract](https://arxiv.org/abs/2007.04074), the paper itself was not read).

The plain average is not new either. A paper of 2016 calls the average ranking "one of the simplest
metalearning methods" ([abstract](https://arxiv.org/abs/1608.06845)).

## Commands

Both read the committed rows, need no network and run no recipe. They need the packages of
[Development and CI](../README.md#development-and-ci):

```bash
python -m benchmarks.run report-check        # rebuilds the published report and compares it
python scripts/baseline_replay.py --study    # everything under "added later" and the times, about half a minute
```

The demo on the four other tables is `python scripts/demo.py`. In the recorded run it took about three
minutes. A new measurement of the benchmark needs the network and hours:

```bash
make benchmark-fetch
make benchmark-full
```
