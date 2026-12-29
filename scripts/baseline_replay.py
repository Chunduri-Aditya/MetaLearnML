#!/usr/bin/env python3
"""Compare the learned order with a plain average order, from the stored benchmark rows.

Added after the benchmark: exploratory, not the pre-set criterion. The average order needs no
model. It tries first what did best on average on the other datasets. No recipe is run here and
nothing under ``benchmarks/`` is written.
"""

from __future__ import annotations

import json
import sys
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


def main() -> int:
    published = json.loads(SUMMARY.read_text(encoding="utf-8"))["primary_paired_comparison"]
    # The exact parser is the one that the published numbers were made with.
    methods = pd.read_csv(RESULTS / "method_results.csv", float_precision="round_trip")
    candidates = pd.read_csv(
        RESULTS / "candidate_results.csv.gz", float_precision="round_trip", low_memory=False
    )
    ordered = average_order(stored_runs(candidates))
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
    return 0 if matches else 1


if __name__ == "__main__":
    sys.exit(main())
