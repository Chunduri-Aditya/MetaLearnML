"""Streamlit page for the v2 engine: pick a table, name the target, run the search.

Start it from the repository root with ``make ui``.
"""

from __future__ import annotations

import hashlib
import re
import sys
import tempfile
import threading
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd
import streamlit as st

SAMPLE_CSV = Path(__file__).resolve().parent / "data" / "iris.csv"
SAMPLE_CHOICE = "Bundled iris sample"
UPLOAD_CHOICE = "Upload a CSV"
TASK_CHOICES = {
    "Guess from the target": None,
    "Classification": "classification",
    "Regression": "regression",
}

# `streamlit run` puts only this folder on the import path, and the engine lives one level up.
REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# Readable names for what the engine calls by id. The ids stay visible in the full table,
# because the reports and the command line use them.
MODEL_LABELS = {
    "logreg": "Logistic regression",
    "rf": "Random forest",
    "gb": "Gradient boosting",
    "svm_clf": "Support vector machine",
    "mlp_small": "Neural network (small)",
    "mlp_medium": "Neural network (medium)",
    "mlp_deep": "Neural network (deep)",
    "linreg": "Linear regression",
    "ridge": "Ridge regression",
    "lasso": "Lasso regression",
    "rf_reg": "Random forest",
    "gb_reg": "Gradient boosting",
    "svm_reg": "Support vector machine",
    "mlp_small_reg": "Neural network (small)",
    "mlp_medium_reg": "Neural network (medium)",
    "mlp_deep_reg": "Neural network (deep)",
}
PREPROCESSING_PART_LABELS = {
    "numeric_imputer": {
        "mean": "mean fill",
        "median": "median fill",
        "knn": "KNN fill",
        "iterative": "iterative fill",
    },
    "numeric_scaler": {
        "standard": "standard scaling",
        "minmax": "min-max scaling",
        "robust": "robust scaling",
        "power": "power transform",
    },
    "categorical_encoder": {"onehot": "one-hot categories", "ordinal": "ordinal categories"},
    "categorical_imputer": {
        "most_frequent": "most frequent category fill",
        "constant": "constant category fill",
    },
}


def model_label(identity: str) -> str:
    """Return the readable name of a model, or its id when the page does not know it."""
    return MODEL_LABELS.get(identity, identity)


def metric_label(name: str) -> str:
    """Return the engine's own display name of a metric, such as "Macro F1"."""
    from engine.evaluator import get_metric_spec

    return get_metric_spec(name).display_name


def preprocessing_label(parts: dict[str, str]) -> str:
    """Describe a preprocessing strategy in plain words from its four parts."""
    words = [
        labels[parts[part]]
        for part, labels in PREPROCESSING_PART_LABELS.items()
        if parts.get(part) in labels
    ]
    phrase = ", ".join(words) or "no preprocessing"
    return phrase[0].upper() + phrase[1:]


def ranked_candidates(result: dict[str, Any]) -> pd.DataFrame:
    """Return one row per evaluated candidate, best cross-validation score first.

    ``result`` is what ``engine.orchestrator.run_automl`` returns. The page only uses the
    default metrics (macro F1 and R²), where a higher score is better. Candidates that failed
    have no score and come last. ``note`` says "winner" for the engine's pick and "tied" for
    every other candidate with the same score at the four decimals the page shows.
    """
    winner_id = (result.get("best_info") or {}).get("candidate_id")
    columns = [
        "candidate_id",
        "model_name",
        "preprocessing_name",
        "selection_cv_mean",
        "selection_cv_std",
        "status",
    ]
    table = pd.DataFrame(result["all_results"], columns=columns).rename(
        columns={
            "model_name": "model",
            "preprocessing_name": "preprocessing",
            "selection_cv_mean": "cv_mean",
            "selection_cv_std": "cv_std",
        }
    )
    table["cv_mean"] = pd.to_numeric(table["cv_mean"])
    table["winner"] = table["candidate_id"] == winner_id
    table = table.sort_values(
        ["cv_mean", "winner"], ascending=False, na_position="last", kind="stable"
    )
    table.insert(0, "rank", range(1, len(table) + 1))
    table = table.reset_index(drop=True)

    # The engine's result objects carry the parts of each preprocessing strategy.
    parts = {
        found.candidate.candidate_id: found.candidate.preprocessing.to_component_dict()
        for found in result["search_result"].candidate_results
    }
    table["model_label"] = table["model"].map(model_label)
    table["preprocessing_label"] = [
        preprocessing_label(parts[candidate]) for candidate in table["candidate_id"]
    ]
    winner_score = table.loc[table["winner"], "cv_mean"].round(4)
    tied = table["cv_mean"].round(4).isin(winner_score) & ~table["winner"]
    table["note"] = table["winner"].map({True: "winner", False: ""}).mask(tied, "tied")
    return table


def contenders(table: pd.DataFrame) -> pd.DataFrame:
    """Return the candidates whose score is within one spread of the winner.

    A candidate counts when its mean cross-validation score is no further below the winner's
    than the winner's own standard deviation over the folds. Its own spread does not count,
    so a weak candidate with wildly varying folds is not shown as a contender.
    """
    scored = table.dropna(subset=["cv_mean"])
    winner = scored[scored["winner"]]
    if winner.empty:
        return scored
    floor = winner["cv_mean"].iloc[0] - winner["cv_std"].iloc[0]
    return scored[scored["cv_mean"] >= floor]


def verdict(result: dict[str, Any], table: pd.DataFrame) -> str:
    """Say in plain words which pipeline won and how far its scores can be trusted."""
    best = result["best_info"]
    winner = table[table["winner"]].iloc[0]
    metric = metric_label(best["metric_name"])
    text = (
        f"Best pipeline: {winner['model_label']} ({winner['preprocessing_label']}). "
        f"It scores {metric} {result['test_score']:.2f} on the {result['n_test_rows']} "
        f"held-back test rows and {best['selection_cv_mean']:.2f} ± "
        f"{best['selection_cv_std']:.2f} in cross-validation."
    )
    ties = int((table["note"] == "tied").sum())
    if ties:
        others = "1 other candidate has" if ties == 1 else f"{ties} other candidates have"
        text += (
            f" {others} the same cross-validation score to four decimals. "
            "Between exactly equal scores the engine keeps the candidate it tried first."
        )
    return text


def score_chart(table: pd.DataFrame, metric_name: str) -> dict[str, Any]:
    """Return the Vega-Lite chart of the given rows of the ranked table.

    Each scored candidate gets one row: a dot at its mean cross-validation score and a line
    that reaches one standard deviation over the folds to either side. The scores sit close
    together, so the axis does not start at zero, and that is why the marks are dots and not
    bars. The winner takes the accent colour and is named in its row label, and a dashed line
    marks its score so that the distance of the others can be read off. Both colours keep a
    contrast of at least 3:1 on the light and on the dark page background, so the chart
    stays right when the reader switches theme.
    """
    accent, grey = "#257de0", "#808080"
    rows = [
        {
            "candidate": f"{row.rank}. {row.model_label} · {row.preprocessing_label}"
            + (" (winner)" if row.winner else ""),
            "mean": row.cv_mean,
            "low": row.cv_mean - row.cv_std,
            "high": row.cv_mean + row.cv_std,
            "winner": bool(row.winner),
        }
        for row in table.dropna(subset=["cv_mean"]).itertuples()
    ]
    colour = {"condition": {"test": "datum.winner", "value": accent}, "value": grey}
    name = {
        "field": "candidate",
        "type": "nominal",
        "sort": None,
        "title": None,
        "axis": {"labelLimit": 460},
    }
    score = {
        "type": "quantitative",
        "scale": {"zero": False},
        "axis": {"tickCount": 8},
        "title": f"Cross-validation score ({metric_label(metric_name)})",
    }
    layers = [
        {
            "mark": {"type": "rule", "strokeWidth": 2, "strokeCap": "round"},
            "encoding": {
                "y": name,
                "x": {"field": "low", **score},
                "x2": {"field": "high"},
                "color": colour,
            },
        },
        {
            "mark": {"type": "point", "filled": True, "opacity": 1, "size": 90},
            "encoding": {"y": name, "x": {"field": "mean", **score}, "color": colour},
        },
        {
            # A see-through band over the whole row, so the pointer does not have to
            # land on the dot to read the values.
            "mark": {"type": "rule", "strokeWidth": 24, "opacity": 0},
            "encoding": {
                "y": name,
                "tooltip": [
                    {"field": "candidate", "title": "Candidate"},
                    {"field": "mean", "title": "Mean", "format": ".4f"},
                    {"field": "low", "title": "Mean - 1 SD", "format": ".4f"},
                    {"field": "high", "title": "Mean + 1 SD", "format": ".4f"},
                ],
            },
        },
    ]
    best_mean = next((row["mean"] for row in rows if row["winner"]), None)
    if best_mean is not None:
        at_winner = {"datum": best_mean, "type": "quantitative"}
        layers += [
            {
                "data": {"values": [{}]},
                "mark": {"type": "rule", "strokeDash": [6, 4], "strokeWidth": 1.5, "color": grey},
                "encoding": {"x": at_winner},
            },
            {
                "data": {"values": [{}]},
                "mark": {
                    "type": "text",
                    "text": f"winner {best_mean:.4f}",
                    "align": "right",
                    "baseline": "bottom",
                    "dx": -4,
                    "dy": -4,
                    "color": grey,
                },
                "encoding": {"x": at_winner, "y": {"value": 0}},
            },
        ]
    return {
        "data": {"values": rows},
        "height": {"step": 28},
        "padding": {"top": 18, "left": 5, "right": 5, "bottom": 5},
        "layer": layers,
    }


def save_upload(name: str, data: bytes, folder: Path) -> Path:
    """Write an uploaded CSV into ``folder`` and return its path.

    The name comes from the browser, so only its last part is used, every character
    outside letters, digits, ``_`` and ``-`` is replaced, and the result is cut at 80
    characters. The engine names its report and its saved pipeline after this file.
    """
    stem = PurePosixPath(name.replace("\\", "/")).stem
    clean = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")[:80]
    if not clean:
        # A name with no ASCII letter or digit still gets a file, and a pipeline, of its own.
        clean = "upload_" + hashlib.sha256(name.encode()).hexdigest()[:8]
    path = folder / f"{clean}.csv"
    path.write_bytes(data)
    return path


def predict_upload(bundle_path: str, name: str, data: bytes, folder: Path) -> pd.DataFrame:
    """Return the rows of an uploaded CSV with the predictions of a saved pipeline.

    ``folder`` holds the uploaded copy and is made when it is not there. Raises ``ValueError``
    or ``FileNotFoundError`` when the rows or the pipeline cannot be used.
    """
    from engine.bundle import predict_table

    folder.mkdir(parents=True, exist_ok=True)
    return predict_table(bundle_path, save_upload(name, data, folder))


def run_search(
    csv_path: Path, target: str, task: str | None = None, dropped: tuple[str, ...] = ()
) -> dict[str, Any]:
    """Run the v2 search on one CSV with the defaults of the command line.

    ``task`` is "classification", "regression" or, for a guess from the target, None.
    ``dropped`` names the columns that the search leaves out.

    Reports, history and the saved pipeline go under the current folder, as they do for
    ``python main.py --autopilot``. Raises ``ValueError`` when the engine refuses the table.
    """
    from engine.config import AutoMLConfig
    from engine.orchestrator import run_automl

    return run_automl(
        AutoMLConfig(
            csv_path=str(csv_path),
            label_col=target,
            task_type=task,
            drop_columns=dropped,
            n_jobs=1,
        )
    )


@st.cache_resource
def _search_lock() -> threading.Lock:
    """One lock for the whole server: a run writes shared files and seeds the global generators."""
    return threading.Lock()


def _session_folder() -> Path:
    """Return the folder for the uploads of this session.

    An uploaded CSV is removed again when the session ends. The saved pipeline is not, and it
    can hold rows of the table.
    """
    if "upload_folder" not in st.session_state:
        st.session_state["upload_folder"] = tempfile.TemporaryDirectory(prefix="metalearnml_")
    return Path(st.session_state["upload_folder"].name)


def _show_prediction(bundle_path: str) -> None:
    st.subheader("Predict new rows")
    # The key ties the upload to this pipeline, so another search starts without it.
    uploaded = st.file_uploader(
        "CSV file with the same columns, without the target", type="csv", key=f"new:{bundle_path}"
    )
    if uploaded is None:
        return
    # A folder of its own: the new rows can have the file name of the first table.
    folder = _session_folder() / "new_rows"
    try:
        predicted = predict_upload(bundle_path, uploaded.name, uploaded.getvalue(), folder)
    except (OSError, ValueError) as error:
        st.error("These rows could not be predicted.")
        st.text(str(error))
        return
    st.dataframe(predicted.head(), hide_index=True)
    st.caption(
        f"The first {min(len(predicted), 5)} of {len(predicted)} rows. The last column is new."
    )
    st.download_button(
        "Download all rows as CSV", predicted.to_csv(index=False), "predicted.csv", "text/csv"
    )


def _show_result(result: dict[str, Any]) -> None:
    best = result["best_info"]
    table = ranked_candidates(result)
    headings = {
        "rank": "Rank",
        "model_label": "Model",
        "preprocessing_label": "Preprocessing",
        "ids": "Engine ids",
        "cv_mean": "CV mean",
        "cv_std": "CV std",
        "status": "Status",
        "note": "Note",
    }
    all_candidates = table.assign(ids=table["model"] + " · " + table["preprocessing"])
    all_candidates = all_candidates.rename(columns=headings)[list(headings.values())]
    table_settings = {
        "hide_index": True,
        # As tall as its rows: a table that scrolls inside itself hides candidates and
        # catches the scroll of the page.
        "height": "content",
        "column_config": {
            "CV mean": st.column_config.NumberColumn(format="%.4f"),
            "CV std": st.column_config.NumberColumn(format="%.4f"),
        },
    }
    if best is None:
        st.error("No candidate could be evaluated on this table.")
        st.text("\n".join(result["failure_reasons"]))
        st.dataframe(all_candidates, **table_settings)
        st.caption(f"Report: {result['report_paths']['markdown']}.")
        return

    metric = metric_label(best["metric_name"])
    st.markdown(verdict(result, table))
    winner, test, cv = st.columns(3)
    winner.metric("Winner", table.loc[table["winner"], "model_label"].iloc[0])
    test.metric(f"Test score ({metric})", f"{result['test_score']:.4f}")
    cv.metric(
        f"Cross-validation score ({metric})",
        f"{best['selection_cv_mean']:.4f} ± {best['selection_cv_std']:.4f}",
    )
    st.caption(
        f"Always guessing the same answer would score {result['naive_score']:.4f} on the same "
        "test rows."
    )

    close, everyone = st.tabs(["Contenders", "All candidates"])
    with close:
        shown = contenders(table)
        scored = int(table["cv_mean"].notna().sum())
        if len(shown) < scored:
            if st.toggle(f"Show all {scored} scored candidates"):
                shown = table
                st.caption(f"All {scored} scored candidates are shown.")
            else:
                st.caption(
                    f"{len(shown)} of {scored} scored candidates are within one spread of the "
                    "winner. The others score clearly lower."
                )
        st.vega_lite_chart(score_chart(shown, best["metric_name"]), width="stretch")
        st.caption(
            "Dot: mean score over the folds. Line: one standard deviation to either side. "
            "Dashed line: the winner's score."
        )
    with everyone:
        st.dataframe(all_candidates, **table_settings)
    st.caption(
        f"Report: {result['report_paths']['markdown']}. Saved pipeline: {result['bundle_path']}. "
        "A later run on a table with the same name, columns and target replaces this pipeline, "
        "and the pipeline can hold rows of the table."
    )
    # Says when the run could not use the history of earlier runs or add to it.
    if result["search_result"].meta_ranking_reason:
        st.text(f"Learned order: {result['search_result'].meta_ranking_reason}")
    _show_prediction(result["bundle_path"])


def main() -> None:
    from utils.datasets import load_csv_with_fallback, row_labels

    st.set_page_config(page_title="MetaLearnML", layout="wide")
    st.title("MetaLearnML")
    st.caption(
        "Pick a table, name the target column and run the search. The engine scores a set of "
        "candidate pipelines by cross-validation, picks the best and tests it once on rows it "
        "has not seen."
    )

    with st.sidebar:
        if st.radio("Table", [SAMPLE_CHOICE, UPLOAD_CHOICE]) == SAMPLE_CHOICE:
            csv_path = SAMPLE_CSV
        else:
            uploaded = st.file_uploader("CSV file", type="csv")
            if uploaded is None:
                csv_path = None
            else:
                csv_path = save_upload(uploaded.name, uploaded.getvalue(), _session_folder())
    if csv_path is None:
        st.info("Upload a CSV file in the sidebar to continue.")
        return

    # Engine messages can quote column names from the file, so they are shown as plain text
    # and never as Markdown.
    try:
        frame = load_csv_with_fallback(csv_path)
    except ValueError as error:
        st.error("This file could not be loaded.")
        st.text(str(error))
        return
    columns = list(frame.columns)
    with st.sidebar:
        target = st.selectbox("Target column", columns, index=len(columns) - 1)
        task = TASK_CHOICES[
            st.selectbox(
                "Task",
                list(TASK_CHOICES),
                help="Classification picks one of a few values. Regression estimates a number.",
            )
        ]
        features = [column for column in columns if column != target]
        dropped = tuple(st.multiselect("Columns to leave out", features))
        labels = row_labels(frame[features].drop(columns=list(dropped)))
        if labels:
            st.caption(
                "Different in nearly every row, like an id or a date. You can leave them out:"
            )
            st.text("\n".join(labels))
        pressed = st.button("Run search", type="primary")

    # The content is part of the key: a second upload can arrive under the same name.
    chosen = (hashlib.sha256(csv_path.read_bytes()).hexdigest(), target, task, dropped)
    if pressed:
        st.session_state.pop("run", None)
        with st.spinner("Running the search. The bundled sample takes a few seconds."):
            try:
                with _search_lock():
                    st.session_state["run"] = (chosen, run_search(csv_path, target, task, dropped))
            except ValueError as error:
                st.error("The search could not run.")
                st.text(str(error))
    run = st.session_state.get("run")
    has_result = run is not None and run[0] == chosen
    if has_result:
        _show_result(run[1])
    else:
        st.info("Choose the target column in the sidebar, then press Run search.")
    with st.expander(
        f"Preview of the table: {len(frame)} rows and {frame.shape[1]} columns",
        expanded=not has_result,
    ):
        st.dataframe(frame.head(), hide_index=True)


if __name__ == "__main__":
    main()
