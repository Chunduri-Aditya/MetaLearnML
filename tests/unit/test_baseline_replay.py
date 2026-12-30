"""The plain average order that is replayed from the stored benchmark rows."""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import pytest

from scripts import baseline_replay

EVIDENCE = baseline_replay.ROOT / "docs" / "showcase" / "evidence"


def _rows(scores: dict[str, list[float | None]]) -> pd.DataFrame:
    """Two stored folds for each recipe: ``scores`` holds one value per recipe and dataset."""
    return pd.DataFrame(
        [
            {
                "dataset_id": dataset,
                "task_type": "regression" if dataset.startswith("number") else "classification",
                "outer_seed": 13,
                "candidate_id": f"id_{recipe}",
                "model_identity": recipe,
                "preprocessing_name": "plain",
                "selection_objective_mean": value,
            }
            for dataset, values in scores.items()
            for recipe, value in zip("abcd", values, strict=False)
            for _fold in range(2)
        ]
    )


SCORES = {
    "target": [0.1, 0.2, 0.3, 0.4],
    "first": [0.9, 0.5, 0.7, 0.1],
    "second": [0.8, 0.6, 0.7, 0.2],
    "number": [1.0, 2.0, 3.0, 4.0],
}


def _order(scores, dataset: str) -> list[str]:
    ordered = baseline_replay.average_order(baseline_replay.stored_runs(_rows(scores)))
    own = ordered[ordered["dataset_id"] == dataset].sort_values("position")
    return own["model_identity"].tolist()


def test_the_order_of_a_dataset_does_not_depend_on_its_own_scores():
    assert _order(SCORES, "target") == ["a", "c", "b", "d"]
    turned = {**SCORES, "target": SCORES["target"][::-1]}
    assert _order(turned, "target") == ["a", "c", "b", "d"]
    # The other datasets do see the change.
    assert _order(turned, "first") != _order(SCORES, "first")


def test_a_dataset_of_the_other_task_does_not_count():
    assert _order({**SCORES, "number": [9.0, 1.0, 1.0, 1.0]}, "target") == _order(SCORES, "target")


def test_the_shortfall_is_zero_for_the_best_one_for_the_worst_and_empty_for_a_failure():
    runs = baseline_replay.stored_runs(_rows({"gap": [3.0, None, 1.0, 2.0], "flat": [5.0, 5.0]}))
    gap = runs[runs["dataset_id"] == "gap"].set_index("model_identity")["shortfall"]
    assert gap[["a", "c", "d"]].tolist() == pytest.approx([0.0, 1.0, 0.5])
    assert pd.isna(gap["b"])
    assert runs[runs["dataset_id"] == "flat"]["shortfall"].tolist() == [0.0, 0.0]


def test_the_exact_measure_counts_to_the_first_good_enough_recipe():
    ordered = baseline_replay.average_order(baseline_replay.stored_runs(_rows(SCORES)))
    exact = baseline_replay.exact_positions(ordered)
    # Only d is good enough on the target and it comes last. A random order of 4 recipes with
    # one good one meets it at place (4 + 1) / (1 + 1) on average.
    assert exact.loc["target"].tolist() == [4.0, 2.5]


def test_a_stored_random_order_replays_to_its_stored_regrets():
    """The regret of an order is counted here as the benchmark counted it, at every budget."""
    results = baseline_replay.RESULTS
    methods = pd.read_csv(results / "method_results.csv", float_precision="round_trip")
    stored = methods[methods["method"] == "random"]
    stored = stored[stored["ordering_seed"] == stored["ordering_seed"].min()]
    runs = baseline_replay.stored_runs(
        pd.read_csv(results / "candidate_results.csv.gz", float_precision="round_trip")
    )
    # The benchmark shuffled the recipes from this order.
    scalers = ["standard", "minmax", "robust", "power"]
    runs["scaler_place"] = runs["numeric_scaler"].map(scalers.index)
    parts = []
    for _, own in runs.sort_values(["scaler_place", "model_identity"]).groupby(baseline_replay.RUN):
        places = list(range(len(own)))
        np.random.default_rng(int(stored["ordering_seed"].iloc[0])).shuffle(places)
        parts.append(own.iloc[places].assign(position=range(1, len(own) + 1)))

    replayed = baseline_replay.method_rows(pd.concat(parts, ignore_index=True), methods)

    both = replayed.merge(stored, on=["dataset_id", "outer_seed", "candidate_budget"])
    assert len(both) == len(stored) == 315
    assert both["normalized_regret_x"].tolist() == both["normalized_regret_y"].tolist()


def test_the_committed_rows_give_the_published_number_of_the_default_order(capsys):
    assert baseline_replay.main() == 0
    printed = capsys.readouterr().out
    assert "exploratory, not the pre-set criterion" in printed
    assert "Self check: OK" in printed


def test_without_an_option_the_command_prints_what_it_always_printed(capsys):
    recorded = (EVIDENCE / "07-baseline.txt").read_text(encoding="utf-8").splitlines()
    assert baseline_replay.main() == 0
    # The first line of the file is the command and the last one its exit code.
    assert capsys.readouterr().out.splitlines() == recorded[1:-1]


def _committed(*datasets: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The stored recipes and the stored notes of a few datasets."""
    results = baseline_replay.RESULTS
    candidates = pd.read_csv(results / "candidate_results.csv.gz", float_precision="round_trip")
    history = pd.read_csv(results / "meta_history_v2.csv", float_precision="round_trip")
    runs = baseline_replay.stored_runs(candidates[candidates["dataset_id"].isin(datasets)])
    return runs, history[history["dataset_id"].isin(datasets)]


def test_the_learned_order_of_a_dataset_does_not_depend_on_its_own_scores():
    runs, history = _committed("iris", "credit-g", "phoneme")

    def order(notes: pd.DataFrame, dataset: str) -> list[str]:
        learned = baseline_replay.learned_order(runs, notes)
        own = learned[learned["dataset_id"] == dataset].sort_values(["outer_seed", "position"])
        assert own.groupby("outer_seed")["position"].apply(list).tolist() == [[*range(1, 29)]] * 3
        return own["candidate_id"].tolist()

    turned = history.copy()
    own_rows = turned["dataset_id"] == "iris"
    turned.loc[own_rows, "metric_objective_value"] *= -1

    assert order(history, "iris") == order(turned, "iris")
    # The other datasets do see the change.
    assert order(history, "phoneme") != order(turned, "phoneme")


def test_the_rank_correlation_compares_places_with_scores_and_leaves_failures_out():
    runs = baseline_replay.stored_runs(_rows({"gap": [3.0, None, 1.0, 2.0]}))
    runs["position"] = [1, 2, 4, 3]
    assert baseline_replay.rank_correlation(runs).tolist() == pytest.approx([1.0])
    runs["position"] = [4, 1, 2, 3]
    assert baseline_replay.rank_correlation(runs).tolist() == pytest.approx([-1.0])


def test_the_time_of_a_dataset_adds_up_every_fold_and_takes_the_median_of_the_seeds():
    rows = pd.DataFrame(
        [
            {
                "dataset_id": "one",
                "outer_seed": seed,
                "candidate_id": recipe,
                "fit_time_seconds": seconds,
                "score_time_seconds": 1.0,
            }
            for seed, seconds in ((1, 10.0), (2, 20.0), (3, 90.0))
            for recipe in ("a", "b")
            for _fold in range(2)
        ]
    )
    # A fold that failed has no time.
    rows.loc[rows["outer_seed"] == 3, "fit_time_seconds"] = float("nan")
    # Seed 1: 4 folds of 11 seconds, seed 2: 4 of 21, seed 3: 4 of 1.
    assert baseline_replay.added_up_seconds(rows).to_dict() == {"one": 44.0}


@pytest.fixture
def quick_study(monkeypatch, capsys) -> tuple[int, str]:
    """The exit code and the output of --study when the average order stands in for the ranker."""
    monkeypatch.setattr(
        baseline_replay, "learned_order", lambda runs, history: baseline_replay.average_order(runs)
    )
    return baseline_replay.main(["--study"]), capsys.readouterr().out


def test_an_order_that_is_not_the_published_learned_order_ends_with_an_error(quick_study):
    code, printed = quick_study
    assert code == 1
    assert "Check of the rebuilt learned order: FAILED" in printed


def test_the_study_option_sets_the_default_order_against_the_learned_one(quick_study):
    """The counts are read off the stored table (a): meta and proxy_meta differ on three rows.

    The default needs fewer tests on bioresponse and micro-mass, and more on dresses-sales.
    """
    assert re.search(r"^  default order against learned +2 +12 +1 ", quick_study[1], re.M)


@pytest.mark.slow
def test_the_study_option_prints_what_the_study_cites(capsys):
    """Fits the ranker 15 times. A processor that rounds differently may build other trees."""
    recorded = (EVIDENCE / "12-study.txt").read_text(encoding="utf-8").splitlines()
    assert baseline_replay.main(["--study"]) == 0
    assert capsys.readouterr().out.splitlines() == recorded[1:-1]


def test_a_published_number_that_does_not_match_ends_with_an_error(tmp_path, monkeypatch, capsys):
    summary = json.loads(baseline_replay.SUMMARY.read_text())
    summary["primary_paired_comparison"]["dataset_median_reduction_fraction"] = 0.25
    changed = tmp_path / "aggregate_summary.json"
    changed.write_text(json.dumps(summary))
    monkeypatch.setattr(baseline_replay, "SUMMARY", changed)
    assert baseline_replay.main() == 1
    assert "Self check: FAILED" in capsys.readouterr().out
