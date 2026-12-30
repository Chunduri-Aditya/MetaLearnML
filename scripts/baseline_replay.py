#!/usr/bin/env python3
"""Compare the learned order with a plain average order, from the stored benchmark rows.

Added after the benchmark: exploratory, not the pre-set criterion. The average order needs no
model. It tries first what did best on average on the other datasets. No recipe is run here and
nothing under ``benchmarks/`` is written.

With ``--study`` it also prints the figures that ``docs/STUDY.md`` takes from here. For these the
ranker of the project is fitted again on the stored rows, which takes about half a minute.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.analyze import _bootstrap_interval, _evaluations_to_95  # noqa: E402

RESULTS = ROOT / "benchmarks" / "results"
SUMMARY = RESULTS / "aggregate_summary.json"
# The rule of the benchmark: at most 5% of the way from the best recipe to the worst.
GOOD_ENOUGH = 0.05
RUN = ["dataset_id", "outer_seed"]
CLEANING = ["numeric_scaler", "numeric_imputer", "categorical_encoder", "categorical_imputer"]


def stored_runs(candidate_rows: pd.DataFrame) -> pd.DataFrame:
    """Return one row per dataset, seed and recipe with its ``shortfall``.

    The shortfall is 0 for the best recipe of the run and 1 for the worst. A recipe that failed
    has none.
    """
    key = ["dataset_id", "task_type", "outer_seed", "candidate_id"]
    runs = candidate_rows.drop_duplicates(key).reset_index(drop=True)
    runs["recipe"] = runs["model_identity"] + "|" + runs["preprocessing_name"]
    score = runs["selection_objective_mean"]
    by_run = score.groupby([runs[column] for column in RUN])
    best, worst = by_run.transform("max"), by_run.transform("min")
    runs["shortfall"] = (best - score) / (best - worst + np.finfo(float).eps)
    return runs


def average_order(runs: pd.DataFrame) -> pd.DataFrame:
    """Give each recipe its ``position`` in the order of the mean shortfall on other datasets."""
    parts = []
    for (dataset, task), own in runs.groupby(["dataset_id", "task_type"]):
        others = runs[(runs["task_type"] == task) & (runs["dataset_id"] != dataset)]
        by_dataset = others.groupby(["recipe", "dataset_id"])["shortfall"].mean()
        average = by_dataset.groupby("recipe").mean()
        own = own.assign(average=own["recipe"].map(average))
        parts.append(own.sort_values(["outer_seed", "average", "candidate_id"]))
    ordered = pd.concat(parts, ignore_index=True)
    ordered["position"] = ordered.groupby(RUN).cumcount() + 1
    return ordered


def learned_order(runs: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Give each recipe its ``position`` in the learned order, built again as the benchmark did.

    For each dataset the ranker is fitted on the stored rows of the other datasets of its task. Of
    the dataset itself it sees properties such as its size, and none of the scores.
    """
    from benchmarks.protocol import leave_one_dataset_out
    from engine.meta_learner import MetaLearner

    parts = []
    for dataset, own in runs.groupby("dataset_id"):
        notes = history[history["dataset_id"] == dataset]
        task, metric = own["task_type"].iloc[0], own["metric_name"].iloc[0]
        learner = MetaLearner(task_type=task, metric_name=metric)
        with contextlib.redirect_stdout(io.StringIO()):
            learner.train(
                leave_one_dataset_out(
                    history,
                    target_checksum=notes["dataset_checksum"].iloc[0],
                    task_type=task,
                    metric_name=metric,
                )
            )
        learner.model.n_jobs = 1  # One row at a time: threads would only cost time.
        for seed, one in own.groupby("outer_seed"):
            table = notes[notes["outer_split_seed"] == seed].iloc[0].to_dict()
            predicted = [
                learner.predict(
                    table,
                    recipe["model_identity"],
                    {part: recipe[part] for part in CLEANING},
                    model_family=recipe["model_family"],
                )
                for recipe in one.to_dict("records")
            ]
            one = one.assign(predicted=predicted)
            parts.append(one.sort_values(["predicted", "candidate_id"], ascending=[False, True]))
    ordered = pd.concat(parts, ignore_index=True)
    ordered["position"] = ordered.groupby(RUN).cumcount() + 1
    return ordered


def rank_correlation(ordered: pd.DataFrame) -> pd.Series:
    """Return the Spearman correlation of each run between the order and the measured one."""
    by_run = ordered.groupby(RUN)[["position", "shortfall"]]
    return by_run.apply(lambda run: run["position"].corr(run["shortfall"], method="spearman"))


def method_rows(ordered: pd.DataFrame, methods: pd.DataFrame) -> pd.DataFrame:
    """Return the average order as rows of ``method_results.csv``, at the budgets used there."""
    by_run = [ordered[column] for column in RUN]
    # As in the benchmark, a budget that holds only failed recipes has the full regret of 1.
    regret = ordered["shortfall"].fillna(1.0).groupby(by_run).cummin()
    rows = ordered[[*RUN, "task_type"]].assign(
        method="average_rank",
        candidate_budget=ordered["position"],
        candidate_count=ordered.groupby(RUN)["position"].transform("size"),
        normalized_regret=regret,
    )
    return methods[[*RUN, "candidate_budget"]].drop_duplicates().merge(rows)


def exact_positions(ordered: pd.DataFrame) -> pd.DataFrame:
    """Return the place of the first good enough recipe per dataset, median over the seeds.

    A random order of n recipes with k good ones meets the first one at (n+1)/(k+1) on average.
    """
    good = ordered["shortfall"] <= GOOD_ENOUGH
    by_run = ordered.assign(good=good, hit=ordered["position"].where(good)).groupby(RUN)
    per_run = pd.DataFrame(
        {
            "average_rank": by_run["hit"].min(),
            "random": (by_run.size() + 1) / (by_run["good"].sum() + 1),
        }
    )
    return per_run.groupby("dataset_id").median()


def added_up_seconds(candidate_rows: pd.DataFrame) -> pd.Series:
    """Return the fit and score time of all recipes of a dataset, median over the seeds."""
    seconds = candidate_rows[["fit_time_seconds", "score_time_seconds"]].sum(axis=1)
    return (
        seconds.groupby([candidate_rows[column] for column in RUN]).sum().groupby(level=0).median()
    )


def compare(table: pd.DataFrame, method: str, reference: str, bootstrap: dict) -> dict:
    """Count the datasets where ``method`` needs fewer tests, and its median saving."""
    ours, theirs = table[method], table[reference]
    # The definition of ``build_aggregate_summary`` in benchmarks/analyze.py.
    saving = (theirs - ours) / theirs
    low, high = _bootstrap_interval(
        saving, replicates=bootstrap["bootstrap_replicates"], seed=bootstrap["bootstrap_seed"]
    )
    return {
        "sooner": int((ours < theirs).sum()),
        "same": int((ours == theirs).sum()),
        "later": int((ours > theirs).sum()),
        "saving": float(saving.median()),
        "interval": [low, high],
    }


def _show(title: str, result: dict) -> None:
    low, high = result["interval"]
    print(
        f"  {title:<34}{result['sooner']:>6}{result['same']:>6}{result['later']:>6}"
        f"{result['saving']:>14.1%}   {low:.1%} to {high:.1%}"
    )


def _print_study(
    average: pd.DataFrame,
    runs: pd.DataFrame,
    methods: pd.DataFrame,
    candidates: pd.DataFrame,
    needed: pd.DataFrame,
    summary: dict,
) -> bool:
    """Print what the study takes from here. Returns if the learned order is the published one."""
    history = pd.read_csv(RESULTS / "meta_history_v2.csv", float_precision="round_trip")
    learned = learned_order(runs, history)
    bootstrap = summary["primary_paired_comparison"]
    stored = methods[methods["method"] == "meta"].groupby(RUN)["spearman"].first()
    rebuilt = rank_correlation(learned)
    difference = float((stored - rebuilt).abs().max())
    matches = difference < 1e-6

    exact = exact_positions(average)
    exact["meta"] = exact_positions(learned)["average_rank"]
    print(
        "\nFor docs/STUDY.md. Made after the results were known, exploratory. It counts tests and"
    )
    print("not time, and it is no ground to claim a saving.")
    print("\n(c) exact, with the learned order (meta) built again from the stored rows")
    print("The ranker is fitted once per dataset, without the rows of that dataset.")
    print(
        f"Check of the rebuilt learned order: {'OK' if matches else 'FAILED'}, the largest "
        f"difference to the {len(stored)} published rank correlations is {difference:.6f}"
    )
    print(f"{'dataset':<22}{'average':>8}{'meta':>8}{'random':>8}")
    for dataset, place in exact.iterrows():
        print(
            f"{dataset:<22}{place['average_rank']:>8.0f}{place['meta']:>8.0f}{place['random']:>8.1f}"
        )
    print(f"\n{'datasets where it needs':<36}{'fewer':>6}{'same':>6}{'more':>6}", end="")
    print(f"{'median saving':>14}   95% interval")
    _show("average order against random", compare(exact, "average_rank", "random", bootstrap))
    _show("learned order against random", compare(exact, "meta", "random", bootstrap))
    _show("average order against learned", compare(exact, "average_rank", "meta", bootstrap))
    print(
        f"  On {int((exact['random'] < 2).sum())} datasets a random order needs fewer than 2 tests on "
        "average, so there an order gains less than one."
    )

    of_average = rank_correlation(average)
    print(
        "\n(d) rank correlation with the measured order, median (1 is the same order, 0 no relation)"
    )
    print(f"  average order {of_average.median():.3f}, median of {len(of_average)} runs")
    for method, name in (
        ("meta", "learned order (meta)"),
        ("proxy_meta", "default order (proxy_meta)"),
        ("proxy", "quick trial alone (proxy)"),
        ("random", "random order"),
    ):
        print(f"  {name} {summary['methods'][method]['median_spearman']:.3f}, as published")
    gap = (of_average - stored).groupby("dataset_id").median()
    low, high = _bootstrap_interval(
        gap, replicates=bootstrap["bootstrap_replicates"], seed=bootstrap["bootstrap_seed"]
    )
    print(
        f"  average minus learned: higher on {int((gap > 0).sum())} of {len(gap)} datasets, "
        f"95% interval of the median difference {low:.3f} to {high:.3f}"
    )

    seconds = added_up_seconds(candidates)
    print(
        "\n(e) stored time to fit and score every recipe of a dataset, as if one ran after the other"
    )
    print("Taken while up to four recipes ran side by side, so alone a recipe may be faster.")
    print(
        f"  median of {len(seconds)} datasets {seconds.median():.0f} s, smallest {seconds.min():.0f} s, "
        f"largest {seconds.max():,.0f} s, more than 5 minutes on {int((seconds > 300).sum())}"
    )
    every_fold = candidates[["fit_time_seconds", "score_time_seconds"]].sum().sum()
    print(f"  all {len(stored)} runs of the benchmark together {every_fold / 3600:.1f} hours")

    print("\n(f) the default order against the learned order alone, at the test budgets of (a)")
    _show("default order against learned", compare(needed, "proxy_meta", "meta", bootstrap))
    return matches


def main(arguments: Sequence[str] = ()) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--study",
        action="store_true",
        help="also print the figures that docs/STUDY.md takes from here (about half a minute)",
    )
    options = parser.parse_args(arguments)
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    published = summary["primary_paired_comparison"]
    # The exact parser is the one that the published numbers were made with.
    methods = pd.read_csv(RESULTS / "method_results.csv", float_precision="round_trip")
    candidates = pd.read_csv(
        RESULTS / "candidate_results.csv.gz", float_precision="round_trip", low_memory=False
    )
    runs = stored_runs(candidates)
    ordered = average_order(runs)
    evaluations = _evaluations_to_95(pd.concat([methods, method_rows(ordered, methods)]))
    needed = evaluations.groupby(["dataset_id", "method"])["evaluations_to_95"].median().unstack()
    needed = needed[["average_rank", "meta", "proxy_meta", "random"]]
    exact = exact_positions(ordered)

    print("Added after the benchmark, exploratory, not the pre-set criterion.")
    print("Average order: the recipes in the order of their average result on the other datasets.")
    print("It uses the stored rows only. No model is trained and no recipe is run.")
    print("\nTests until a recipe is good enough (regret at most 0.05), median of 3 seeds")
    print("(a) counted at the test budgets of the benchmark, (b) counted exactly")
    print(f"{'':<22}{'(a)':>8}{'':>32}{'(b)':>8}")
    print(
        f"{'dataset':<22}{'average':>8}{'meta':>8}{'proxy_meta':>12}{'random':>8}"
        f"{'':>4}{'average':>8}{'random':>8}"
    )
    for dataset, row in needed.iterrows():
        place = exact.loc[dataset]
        print(
            f"{dataset:<22}{row['average_rank']:>8.0f}{row['meta']:>8.0f}"
            f"{row['proxy_meta']:>12.0f}{row['random']:>8.0f}"
            f"{'':>4}{place['average_rank']:>8.0f}{place['random']:>8.1f}"
        )

    print(f"\n{'datasets where it needs':<36}{'fewer':>6}{'same':>6}{'more':>6}", end="")
    print(f"{'median saving':>14}   95% interval")
    print("(a) at the test budgets, against random order")
    _show("average order", compare(needed, "average_rank", "random", published))
    _show("learned order (meta)", compare(needed, "meta", "random", published))
    default = compare(needed, "proxy_meta", "random", published)
    _show("default order (proxy_meta)", default)
    print("(b) exact, against random order (no exact places are stored for the learned orders)")
    _show("average order", compare(exact, "average_rank", "random", published))
    print(
        "  The place of a random order is an average, so a saving can be less than one whole test."
    )
    print("(a) average order against the learned ones")
    _show("against meta", compare(needed, "average_rank", "meta", published))
    _show("against proxy_meta", compare(needed, "average_rank", "proxy_meta", published))

    expected = [published["dataset_median_reduction_fraction"], *published["bootstrap_95_ci"]]
    matches = np.allclose([default["saving"], *default["interval"]], expected)
    print(
        f"\nSelf check: {'OK' if matches else 'FAILED'}, the line of proxy_meta "
        f"{'matches' if matches else 'does not match'} benchmarks/results/aggregate_summary.json"
    )
    if options.study:
        matches = _print_study(ordered, runs, methods, candidates, needed, summary) and matches
    return 0 if matches else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
