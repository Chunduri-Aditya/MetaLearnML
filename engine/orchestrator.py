"""Top-level orchestration for leakage-safe MetaLearnML v2 runs."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import time
import uuid
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from engine.config import AutoMLConfig
from engine.evaluator import MetricSpec, get_metric_spec
from engine.meta_history import (
    MetaHistoryRecord,
    MetaHistoryValidationError,
    append_history_records,
    environment_fingerprint,
    repository_commit,
)
from engine.meta_learner import MetaLearner
from engine.report_generator import generate_report
from engine.search import SearchOptions, prepare_search_data, run_ranked_search
from models.model_zoo import MODEL_REGISTRY
from utils.datasets import load_raw_tabular_dataset

BENCHMARK_NOTES = (
    Path(__file__).resolve().parents[1] / "benchmarks" / "results" / "meta_history_v2.csv"
)


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "dataset"


def _digest(*parts: str) -> str:
    return hashlib.sha256(json.dumps(parts).encode("utf-8")).hexdigest()


def _bundle_dir(ckpt_dir: str, dataset_name: str, columns: list[str], target_name: str) -> Path:
    """Return the folder for the saved pipeline of this table.

    The plain folder name goes to the first table that uses it. A table of the same name with
    other columns or another target gets a folder of its own. With the same columns and target
    the new pipeline replaces the old one, because it can do the same job.
    """
    name = _safe_name(dataset_name)
    plain = Path(ckpt_dir) / f"{name}_best_pipeline"
    manifest_path = plain / "manifest.json"
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text())
        # Pipelines saved before the target was recorded are compared by their columns alone.
        saved_target = saved.get("target_name") or target_name
        if (sorted(saved["input_columns"]), saved_target) != (sorted(columns), target_name):
            own = _digest(*sorted(columns), target_name)[:8]
            return Path(ckpt_dir) / f"{name}_{own}_best_pipeline"
    return plain


def _result_rows(search_result, dataset_name: str, task_type: str) -> list[dict[str, Any]]:
    rows = []
    evaluated_ids = set()
    for candidate_result in search_result.candidate_results:
        candidate = candidate_result.candidate
        evaluated_ids.add(candidate.candidate_id)
        for fold in candidate_result.fold_results:
            rows.append(
                {
                    "result_schema_version": 2,
                    "dataset_name": dataset_name,
                    "task_type": task_type,
                    "candidate_id": candidate.candidate_id,
                    "model_identity": candidate.model_identity,
                    "model_family": candidate.model_family,
                    "preprocessing_name": candidate.preprocessing.name,
                    **candidate.preprocessing.to_component_dict(),
                    "training_config": json.dumps(asdict(candidate.training), sort_keys=True),
                    "proposed_rank": candidate_result.proposed_rank,
                    "predicted_score": candidate_result.predicted_score,
                    "fold_id": fold.fold_id,
                    "status": fold.status.value,
                    "objective_value": fold.objective_value,
                    "display_value": fold.display_value,
                    "best_epoch": fold.best_epoch,
                    "fit_time_seconds": fold.fit_time_seconds,
                    "score_time_seconds": fold.score_time_seconds,
                    "failure_type": fold.failure_type,
                    "failure_reason": fold.failure_reason,
                }
            )
    for proposed_rank, candidate in enumerate(search_result.proposed_ranking, start=1):
        if candidate.candidate_id in evaluated_ids:
            continue
        rows.append(
            {
                "result_schema_version": 2,
                "dataset_name": dataset_name,
                "task_type": task_type,
                "candidate_id": candidate.candidate_id,
                "model_identity": candidate.model_identity,
                "model_family": candidate.model_family,
                "preprocessing_name": candidate.preprocessing.name,
                **candidate.preprocessing.to_component_dict(),
                "training_config": json.dumps(asdict(candidate.training), sort_keys=True),
                "proposed_rank": proposed_rank,
                "predicted_score": search_result.predicted_scores.get(candidate.candidate_id),
                "fold_id": -1,
                "status": "skipped",
                "objective_value": None,
                "display_value": None,
                "best_epoch": None,
                "fit_time_seconds": 0.0,
                "score_time_seconds": 0.0,
                "failure_type": None,
                "failure_reason": (
                    "Not evaluated because the candidate budget or stopping condition was reached"
                ),
            }
        )
    return rows


def _history_records(
    search_result,
    prepared,
    raw: dict[str, Any],
    task_type: str,
    metric_name: str,
    random_state: int,
    run_id: str,
    drop_columns: tuple[str, ...],
) -> list[MetaHistoryRecord]:
    environment_hash, _ = environment_fingerprint()
    commit = repository_commit()
    meta = prepared.dataset_meta
    records = []
    for result in search_result.candidate_results:
        candidate = result.candidate
        for fold in result.fold_results:
            if fold.objective_value is None or fold.display_value is None:
                continue
            records.append(
                MetaHistoryRecord.create(
                    run_id=run_id,
                    dataset_id=str(raw["dataset_id"]),
                    dataset_version=str(raw["dataset_version"]),
                    # The history tells tables apart by this checksum. Another target of the same
                    # file is another task, so the target is part of it. So is the same file
                    # without some of its columns.
                    dataset_checksum=_digest(
                        raw["dataset_checksum"], raw["target_name"], *sorted(set(drop_columns))
                    ),
                    dataset_name=str(raw["dataset_name"]),
                    task_type=task_type,
                    n_samples=int(meta["n_samples"]),
                    n_features=int(meta["n_features"]),
                    n_numeric=int(meta["n_numeric"]),
                    n_categorical=int(meta["n_categorical"]),
                    n_text=int(meta["n_text"]),
                    n_classes=int(meta.get("n_classes") or 0),
                    class_imbalance=float(meta.get("class_imbalance") or 0.0),
                    missing_value_fraction=float(meta["missing_value_fraction"]),
                    candidate_id=candidate.candidate_id,
                    model_identity=candidate.model_identity,
                    model_family=candidate.model_family,
                    preprocessing_name=candidate.preprocessing.name,
                    **candidate.preprocessing.to_component_dict(),
                    metric_name=metric_name,
                    metric_objective_value=float(fold.objective_value),
                    metric_display_value=float(fold.display_value),
                    outer_split_seed=random_state,
                    inner_fold_id=fold.fold_id,
                    repository_commit=commit,
                    environment_hash=environment_hash,
                )
            )
    return records


def _rank_from_benchmark(task_type: str, metric_name: str, dataset_name: str) -> tuple[str, str]:
    """Fit a ranker on the committed notes of the benchmark, which are only read.

    Returns the file of the ranker and a name for the notes it learned from.
    """
    notes = pd.read_csv(BENCHMARK_NOTES)
    notes = notes[(notes["task_type"] == task_type) & (notes["metric_name"] == metric_name)]
    if notes.empty:
        raise ValueError(
            f"The notes of the benchmark hold no {metric_name} results, only f1_macro for "
            "classification and r2 for regression. Leave out --metric or --benchmark-notes."
        )
    tables = set(notes["dataset_id"])
    if dataset_name in tables:
        print(
            f"[WARN] A table named '{dataset_name}' is already in the notes. If it is this table, "
            "the order knows its results, and says nothing about a new table."
        )
    learner = MetaLearner(task_type=task_type, metric_name=metric_name)
    learner.train(notes)
    path = f"experiments/meta_model_benchmark_{task_type}_{metric_name}.pkl"
    learner.save(path)
    return path, f"the notes on the {len(tables)} {task_type} tables of the benchmark"


def _naive_score(prepared, task_type: str, metric: MetricSpec) -> float:
    """Score one answer for every test row: the most common class or the mean in development."""
    if task_type == "regression":
        outputs = torch.full((len(prepared.y_test), 1), float(np.mean(prepared.y_development)))
    else:
        counts = np.bincount(prepared.y_development)
        outputs = torch.zeros((len(prepared.y_test), len(counts)))
        outputs[:, counts.argmax()] = 1.0
    return metric.score_tensors(torch.from_numpy(prepared.y_test), outputs)[1]


def _failure_reasons(search_result) -> list[str]:
    """Return the most frequent reasons for failed folds, each with its number of folds."""
    reasons = Counter(
        fold.failure_reason
        for candidate in search_result.candidate_results
        for fold in candidate.fold_results
        if fold.failure_reason
    )
    return [f"{count} folds: {reason}" for reason, count in reasons.most_common(3)]


def _log_optional_neo4j(
    dataset_name: str,
    task_type: str,
    search_result,
    meta: dict[str, Any],
    run_id: str,
    outer_seed: int,
) -> None:
    if search_result.best_candidate is None:
        return
    # Nobody who has not asked for the graph needs a warning about it.
    if not any(name.startswith("NEO4J_") for name in os.environ):
        return
    try:
        from graph.neo4j_client import Neo4jGraph

        graph = Neo4jGraph()
        if not graph.is_connected():
            return
        candidate = search_result.best_candidate
        graph.upsert_dataset(dataset_name, {**meta, "task_type": task_type})
        entry = MODEL_REGISTRY[candidate.model_identity]
        graph.upsert_model(candidate.model_identity, entry["family"], entry["backend"])
        graph.upsert_preprocessor(
            candidate.preprocessing.name,
            components=candidate.preprocessing.to_component_dict(),
        )
        environment_hash, _ = environment_fingerprint()
        graph.create_run(
            run_id,
            search_result.metric_name,
            search_result.selection_objective_mean,
            display_value=search_result.selection_cv_mean,
            candidate_id=candidate.candidate_id,
            repository_commit=repository_commit(),
            environment_hash=environment_hash,
            outer_seed=outer_seed,
        )
        graph.link_run(
            dataset_name,
            candidate.model_identity,
            candidate.preprocessing.name,
            run_id,
        )
        graph.close()
    except Exception as exc:
        print(f"[WARN] Could not log to Neo4j: {exc}")


def run_automl(config: AutoMLConfig) -> dict[str, Any]:
    """Run candidate selection with inner CV and final untouched-test evaluation."""
    started = time.perf_counter()
    raw = load_raw_tabular_dataset(
        config.csv_path,
        label_col=config.label_col,
        dataset_name=config.dataset_name,
        task_type=config.task_type,
        drop_columns=config.drop_columns,
    )
    task_type = "regression" if raw["task_type"] == "regression" else "classification"
    metric_name = config.metric_name or ("r2" if task_type == "regression" else "f1_macro")
    metric_kind = get_metric_spec(metric_name).task_kind
    if metric_kind != task_type:
        raise ValueError(
            f"{metric_name} is a {metric_kind} metric and this target is {task_type}. "
            "Change --metric or set --task."
        )
    numeric_target = pd.api.types.is_numeric_dtype(raw["y_series"])
    if task_type == "regression" and not numeric_target:
        raise ValueError(
            f"The target column '{raw['target_name']}' does not hold numbers, so it cannot be "
            "estimated with --task regression."
        )
    base_meta = {
        "dataset_id": raw["dataset_id"],
        "dataset_version": raw["dataset_version"],
        "dataset_checksum": raw["dataset_checksum"],
        "dataset_name": raw["dataset_name"],
    }
    try:
        prepared = prepare_search_data(
            raw["X_df"],
            raw["y_series"].to_numpy(),
            task_type,
            base_meta=base_meta,
            test_ratio=config.test_ratio,
            cv_folds=config.cv_folds,
            cv_repeats=config.cv_repeats,
            random_state=config.random_state,
            target_name=raw["target_name"],
        )
    except ValueError as error:
        # Whole numbers that seldom repeat, such as ages, are easily guessed to be classes.
        guessed_classes = config.task_type is None and task_type == "classification"
        rarest = raw["y_series"].value_counts().min()
        if guessed_classes and numeric_target and rarest < 2 * config.cv_folds:
            raise ValueError(
                f"{error}. If '{raw['target_name']}' is a number to estimate, "
                "use --task regression."
            ) from error
        raise
    smallest_scored_part = min(
        len(prepared.y_test), *(len(fold.validation_indices) for fold in prepared.folds)
    )
    if metric_name == "r2" and smallest_scored_part < 2:
        raise ValueError(
            "R² needs at least 2 rows in the test part and in every fold. "
            f"This table has {len(raw['X_df'])} rows for {config.cv_folds} folds. "
            "Add rows, lower --cv-folds, or use --metric rmse."
        )
    dataset_name = raw["dataset_name"]
    ranker, notes_source = None, "earlier runs"
    if config.benchmark_notes:
        ranker, notes_source = _rank_from_benchmark(task_type, metric_name, dataset_name)
    options = SearchOptions(
        meta_model_path=ranker,
        ordering_mode=config.ordering_mode,
        max_candidates=config.max_candidates,
        top_k_preprocessing=config.top_k_preprocessing,
        exhaustive=config.exhaustive,
        use_proxy_ranking=config.use_proxy_ranking,
        use_meta_learning=config.use_meta_learning,
        random_state=config.random_state,
        n_jobs=config.n_jobs,
        device=config.device,
        target_metric=config.target_metric,
        refit_on_development=config.refit_on_development,
        bundle_dir=str(
            _bundle_dir(
                config.ckpt_dir, dataset_name, list(raw["X_df"].columns), raw["target_name"]
            )
        ),
    )
    search_result = run_ranked_search(
        prepared.X_development,
        prepared.y_development,
        prepared.dataset_meta,
        task_type,
        metric_name,
        prepared.folds,
        options=options,
        X_test=prepared.X_test,
        y_test=prepared.y_test,
        label_encoder=prepared.label_encoder,
        max_epochs=config.max_epochs,
        early_stopping_patience=config.early_stopping_patience,
    )

    result_rows = _result_rows(search_result, dataset_name, task_type)
    results_path = Path(config.results_csv)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(result_rows).to_csv(results_path, index=False)

    run_id = str(uuid.uuid4())
    history_summary = None
    if config.use_meta_learning:
        records = _history_records(
            search_result,
            prepared,
            raw,
            task_type,
            search_result.metric_name,
            config.random_state,
            run_id,
            config.drop_columns,
        )
        if records:
            learner = MetaLearner(
                task_type=task_type,
                metric_name=search_result.metric_name,
            )
            try:
                history_summary = append_history_records(
                    "experiments/meta_train.csv",
                    records,
                    # Until commit 1521f1f the history held the checksum of the file alone.
                    previous_checksum=raw["dataset_checksum"],
                )
                learner.train(history_summary.dataframe)
                learner.save()
            except MetaHistoryValidationError as exc:
                reason = f"Meta-model retraining disabled: {exc}"
                search_result.meta_ranking_reason = (
                    f"{search_result.meta_ranking_reason}; {reason}"
                    if search_result.meta_ranking_reason
                    else reason
                )

    _log_optional_neo4j(
        dataset_name,
        task_type,
        search_result,
        prepared.dataset_meta,
        run_id,
        config.random_state,
    )
    elapsed = time.perf_counter() - started
    legacy = search_result.to_legacy_dict()
    all_results = [
        {
            "candidate_id": result.candidate.candidate_id,
            "model_name": result.candidate.model_identity,
            "preprocessing_name": result.candidate.preprocessing.name,
            "selection_cv_mean": result.selection_cv_mean,
            "selection_cv_std": result.selection_cv_std,
            "status": result.status.value,
        }
        for result in search_result.candidate_results
    ]
    # A search in which every candidate failed has no test score to compare with.
    naive_score = (
        None
        if search_result.test_score is None
        else _naive_score(prepared, task_type, get_metric_spec(metric_name))
    )
    failure_reasons = _failure_reasons(search_result)
    has_target = config.target_metric is not None
    predict = ["python", "main.py", "--predict", search_result.bundle_path or ""]
    report_paths = generate_report(
        dataset_name=dataset_name,
        task_type=task_type,
        best_info=legacy["best_info"] or {},
        all_results=all_results,
        dataset_meta=prepared.dataset_meta,
        time_taken=elapsed,
        output_dir=config.report_dir,
        run={
            "target_name": raw["target_name"],
            "test_rows": len(prepared.X_test),
            "candidates_tried": len(all_results),
            "candidates_total": len(search_result.proposed_ranking),
            "naive_score": naive_score,
            "learned_order_used": bool(search_result.predicted_scores),
            "learned_order_reason": search_result.meta_ranking_reason,
            **({"learned_order_source": notes_source} if config.benchmark_notes else {}),
            "target_metric": config.target_metric,
            "target_reached": search_result.reached_target if has_target else None,
            "failure_reasons": failure_reasons,
            "predict_command": (
                f"{shlex.join(predict)} --input new_rows.csv" if search_result.bundle_path else None
            ),
        },
    )
    return {
        "task_type": task_type,
        "best_info": legacy["best_info"],
        "all_results": all_results,
        "report_paths": report_paths,
        "time_taken": elapsed,
        "search_result": search_result,
        "selection_cv_mean": search_result.selection_cv_mean,
        "selection_cv_std": search_result.selection_cv_std,
        "test_score": search_result.test_score,
        "n_test_rows": len(prepared.X_test),
        "naive_score": naive_score,
        "failure_reasons": failure_reasons,
        "generalization_gap": search_result.generalization_gap,
        "bundle_path": search_result.bundle_path,
        "history_summary": history_summary,
        "notes_source": notes_source,
    }
