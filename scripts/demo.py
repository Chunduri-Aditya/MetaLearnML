#!/usr/bin/env python3
"""Show the learned order at work on four tables that are not in the stored history.

Offline and without keys: the history is the committed benchmark file, the tables ship with
scikit-learn. Every recipe is tested, so the learned order can be checked against the truth.
At the end the demo checks its own claims, and it exits with 1 when one of them does not hold.
"""

from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import time
import warnings
from pathlib import Path

# Before the other imports, so that a connection they make is noted too.
contacted: set[str] = set()
sys.addaudithook(
    lambda event, args: contacted.add(str(args[1])) if event == "socket.connect" else None
)

import pandas as pd  # noqa: E402
from sklearn.datasets import (  # noqa: E402
    load_breast_cancer,
    load_diabetes,
    load_digits,
    load_wine,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.meta_learner import MetaLearner  # noqa: E402
from engine.predictor import BestModelPredictor  # noqa: E402
from engine.search import SearchOptions, prepare_search_data, run_ranked_search  # noqa: E402
from utils.seed_utils import set_seed  # noqa: E402

HISTORY = ROOT / "benchmarks" / "results" / "meta_history_v2.csv"
SEED = 42
# "Good enough" is the rule of the benchmark: at most 5% of the way from the best to the worst.
GOOD_ENOUGH = 0.05
TABLES = (
    ("breast_cancer", "is a tumour benign or malignant", load_breast_cancer, "classification"),
    ("wine", "which of three growers made a wine", load_wine, "classification"),
    ("diabetes", "how far the illness has moved after a year", load_diabetes, "regression"),
    ("digits", "which digit was written by hand", load_digits, "classification"),
)
# What makes two recipes the same. The names of the cleaning steps differ from the history.
RECIPE = [
    "model_identity",
    "numeric_scaler",
    "numeric_imputer",
    "categorical_encoder",
    "categorical_imputer",
]
checks: list[bool] = []


def check(held: bool, claim: str) -> None:
    checks.append(held)
    print(f"  [{'ok' if held else 'NOT OK'}] {claim}")


def train_ranker(history: pd.DataFrame, task_type: str, metric: str, path: Path) -> None:
    learner = MetaLearner(task_type=task_type, metric_name=metric)
    learner.train(history)
    learner.save(str(path))


def average_order(candidates: list, history: pd.DataFrame) -> tuple[int, list]:
    """Sort the recipes by their average result on the stored tables, without any learning.

    A result counts as the way down from the best recipe of its table (0) to the worst (1).
    Recipes without a result in ``history`` go last. Also returns how many recipes have one.
    """
    run = ["dataset_id", "outer_split_seed"]
    scores = history.groupby([*run, *RECIPE])["metric_objective_value"].mean()
    best, worst = (scores.groupby(run).transform(name) for name in ("max", "min"))
    by_table = ((best - scores) / (best - worst)).groupby([*RECIPE, "dataset_id"]).mean()
    average = by_table.groupby(RECIPE).mean().to_dict()

    def place(candidate) -> tuple[float, str]:
        parts = candidate.preprocessing.to_component_dict()
        recipe = (candidate.model_identity, *(parts[part] for part in RECIPE[1:]))
        return average.get(recipe, float("inf")), candidate.candidate_id

    known = sum(place(candidate)[0] != float("inf") for candidate in candidates)
    return known, sorted(candidates, key=place)


def run_table(
    name, question, loader, task_type, history: pd.DataFrame, work_dir: Path
) -> tuple[dict[str, tuple[int, float]], list[int] | None, bool]:
    """Test every recipe on one table.

    Returns the tries that the learned and the random order need, the tries that the average
    order needs, and if the saved pipeline gave an answer for each of 3 rows.
    """
    source = loader(as_frame=True)
    # The same renaming that the CSV loader does, so a saved pipeline finds its columns.
    features = source.data.rename(columns=lambda column: column.replace(" ", "_"))
    target = source.target
    if task_type == "classification":
        target = target.map(lambda code: str(source.target_names[code]))
    metric = "f1_macro" if task_type == "classification" else "r2"
    set_seed(SEED)
    data = prepare_search_data(features, target.to_numpy(), task_type, random_state=SEED)
    print(f"\n--- New table: {name} ({len(features)} rows, {features.shape[1]} columns) ---")
    print(f"Question: {question}")
    print("Testing every recipe on it now ...")
    started = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        search = run_ranked_search(
            data.X_development,
            data.y_development,
            data.dataset_meta,
            task_type,
            metric,
            data.folds,
            options=SearchOptions(
                ordering_mode="meta",
                exhaustive=True,
                random_state=SEED,
                meta_model_path=str(work_dir / f"ranker_{task_type}.pkl"),
                bundle_dir=str(work_dir / f"{name}_pipeline"),
            ),
            X_test=data.X_test,
            y_test=data.y_test,
            label_encoder=data.label_encoder,
        )
        rows = data.X_test.head(3)
        predicted = BestModelPredictor(bundle_path=search.bundle_path).predict_dataframe(rows)
    if not search.predicted_scores:
        raise RuntimeError(f"The learned order was not used: {search.meta_ranking_reason}")

    scores = [
        float("-inf") if r.selection_objective_mean is None else r.selection_objective_mean
        for r in search.candidate_results
    ]
    finished = [score for score in scores if score != float("-inf")]
    best = max(finished)
    good = best - GOOD_ENOUGH * (best - min(finished))

    seconds = time.perf_counter() - started
    print(f"Recipes tested: {len(scores)} in {seconds:.0f} s, {len(scores) - len(finished)} failed")
    print(f"First five of the learned order (score is {metric}, higher is better):")
    for result, score in list(zip(search.candidate_results, scores, strict=True))[:5]:
        mark = "  <- best of all" if score == best else ""
        recipe = f"{result.candidate.model_identity} + {result.candidate.preprocessing.name}"
        print(f"  {result.proposed_rank}. {recipe:<28} {score:.4f}{mark}")
    print(f"  Worst of all recipes: {min(finished):.4f}")
    # Mean position of the first hit in a random order of n recipes with k hits: (n+1)/(k+1).
    tries = {}
    for label, bar in (("good enough", good), ("the best", best)):
        hits = [score >= bar for score in scores]
        learned, random_mean = hits.index(True) + 1, (len(hits) + 1) / (sum(hits) + 1)
        tries[label] = (learned, random_mean)
        print(
            f"Tries to reach {label + ':':<13} learned order {learned:>2}, "
            f"random order {random_mean:.1f} on average"
        )
    score_of = {
        result.candidate.candidate_id: score
        for result, score in zip(search.candidate_results, scores, strict=True)
    }
    candidates = [result.candidate for result in search.candidate_results]
    known, average = average_order(candidates, history[history["task_type"] == task_type])
    average_tries = None
    if 2 * known < len(candidates):
        print(
            f"Average order: left out, only {known} of {len(candidates)} recipes have stored results"
        )
    else:
        in_order = [score_of[candidate.candidate_id] for candidate in average]
        average_tries = [
            next(place for place, score in enumerate(in_order, start=1) if score >= bar)
            for bar in (good, best)
        ]
        print(
            f"Average order, {known} of {len(candidates)} recipes have stored results: "
            f"good enough {average_tries[0]}, the best {average_tries[1]}"
        )
    winner = search.best_candidate
    print(f"Winner: {winner.model_identity} + {winner.preprocessing.name}")
    print(f"Score on {len(data.y_test)} rows kept aside: {search.test_score:.4f}")
    truth = target.loc[rows.index].tolist()
    print("Saved pipeline, loaded again, on 3 of those rows:")
    for guess, actual in zip(predicted, truth, strict=True):
        shown = f"{float(guess):.0f}" if task_type == "regression" else guess
        print(f"  predicted {shown}, true value {actual}")
    answered = len(predicted) == len(rows) and bool(pd.notna(predicted).all())
    return tries, average_tries, answered


def main() -> int:
    warnings.filterwarnings("ignore")
    work_dir = Path(tempfile.mkdtemp(prefix="metalearnml_demo_"))
    history = pd.read_csv(HISTORY)
    print("MetaLearnML demo: which recipe should be tried first on a new table?")
    print(f"Stored history: {len(history)} results on {history['dataset_id'].nunique()} tables:")
    print("  " + ", ".join(sorted(history["dataset_id"].unique())))
    print("None of the tables below is in that history.")
    print("The first three tables take about a minute together, and the last one a few minutes.")
    print("On a busy computer they take longer.")
    train_ranker(history, "classification", "f1_macro", work_dir / "ranker_classification.pkl")
    train_ranker(history, "regression", "r2", work_dir / "ranker_regression.pkl")
    results = {table[0]: run_table(*table, history, work_dir) for table in TABLES}
    tries = {name: result[0] for name, result in results.items()}

    print("\n--- Summary: tries needed, learned order against random order (average) ---")
    print(f"{'table':<15}{'good enough':>18}{'the best':>18}{'average order':>18}")
    for name, by_label in tries.items():
        cells = "".join(f"{f'{a} / {b:.1f}':>18}" for a, b in by_label.values())
        average_tries = results[name][1]
        average = " / ".join(map(str, average_tries)) if average_tries else "left out"
        print(f"{name:<15}{cells}{average:>18}")
    print(
        "Average order: tries to good enough / to the best when the recipes are tried in the order"
    )
    print(
        "of their average result on the stored tables. It learns nothing. Recipes without a stored"
    )
    print("result go last. It is left out when fewer than half of the recipes have one.")
    sooner = sum(row["the best"][0] < row["the best"][1] for row in tries.values())
    print(f"The learned order found the best recipe sooner on {sooner} of {len(tries)} tables.")
    print("The larger test on 15 tables found no reliable saving either:")
    print("benchmarks/reports/benchmark.md")
    print(f"Pipelines saved in {work_dir}")

    print("\n--- The demo checks its own claims ---")
    check(
        all(answered for *_, answered in results.values()),
        "Each saved pipeline was loaded again and answered for 3 rows kept aside",
    )
    check(
        not set(tries) & {*history["dataset_id"], *history["dataset_name"]},
        "None of the new tables is in the stored history",
    )
    check(not contacted, "No network connection was made")
    print("DEMO OK" if all(checks) else "DEMO FAILED")
    return 0 if all(checks) else 1


if __name__ == "__main__":
    # Show each line at once, also when the output goes into a file.
    sys.stdout.reconfigure(line_buffering=True)
    sys.exit(main())
