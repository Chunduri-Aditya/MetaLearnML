"""The Streamlit page in examples/app.py: its public functions and the page itself."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from engine.candidates import CandidateResult, CandidateSpec, SearchResult, TrainingConfig
from engine.preprocessing_strategies import PreprocessingStrategy
from examples.app import (
    UPLOAD_CHOICE,
    contenders,
    model_label,
    predict_upload,
    preprocessing_label,
    ranked_candidates,
    run_search,
    save_upload,
    score_chart,
    verdict,
)

PAGE = Path(__file__).resolve().parents[2] / "examples" / "app.py"


def _engine_result(rows, winner=0):
    """A run result built from real engine objects.

    Each row is (model id, numeric imputer, CV mean, CV std); a row without a mean stands
    for a candidate that failed. ``winner`` is the position of the engine's pick.
    """
    found, summaries = [], []
    for model, imputer, mean, std in rows:
        strategy = PreprocessingStrategy.from_components(
            numeric_scaler="standard",
            numeric_imputer=imputer,
            categorical_encoder="none",
            categorical_imputer="none",
            name=f"{imputer}_standard",
        )
        spec = CandidateSpec.create(model, strategy, TrainingConfig())
        found.append(
            CandidateResult(spec, fold_results=[], selection_cv_mean=mean, selection_cv_std=std)
        )
        summaries.append(
            {
                "candidate_id": spec.candidate_id,
                "model_name": model,
                "preprocessing_name": strategy.name,
                "selection_cv_mean": mean,
                "selection_cv_std": std,
                "status": "failed" if mean is None else "success",
            }
        )
    best = found[winner]
    return {
        "best_info": {
            "candidate_id": best.candidate.candidate_id,
            "model_name": best.candidate.model_identity,
            "metric_name": "f1_macro",
            "selection_cv_mean": best.selection_cv_mean,
            "selection_cv_std": best.selection_cv_std,
        },
        "all_results": summaries,
        "test_score": 0.9333,
        "n_test_rows": 30,
        "search_result": _search_result(found, best.candidate),
    }


def _search_result(found, best=None):
    return SearchResult(
        best_candidate=best, candidate_results=found, proposed_ranking=[], metric_name="f1_macro"
    )


@pytest.mark.parametrize(
    ("identity", "label"),
    [
        ("svm_clf", "Support vector machine"),
        ("gb_reg", "Gradient boosting"),
        ("mlp_deep", "Neural network (deep)"),
        ("a_model_added_later", "a_model_added_later"),
    ],
)
def test_model_label_gives_a_readable_name_and_keeps_an_unknown_id(identity, label):
    assert model_label(identity) == label


def test_preprocessing_label_describes_the_parts_in_plain_words():
    parts = {
        "numeric_scaler": "standard",
        "numeric_imputer": "knn",
        "categorical_encoder": "onehot",
        "categorical_imputer": "most_frequent",
    }
    assert preprocessing_label(parts) == (
        "KNN fill, standard scaling, one-hot categories, most frequent category fill"
    )


def test_preprocessing_label_leaves_out_parts_that_do_nothing():
    parts = {
        "numeric_scaler": "none",
        "numeric_imputer": "median",
        "categorical_encoder": "none",
        "categorical_imputer": "none",
    }
    assert preprocessing_label(parts) == "Median fill"


def test_ranked_candidates_lists_the_best_cv_score_first_and_failures_last():
    result = _engine_result(
        [
            ("logreg", "median", 0.5, 0.0),
            ("mlp_small", "median", None, None),
            ("rf", "median", 0.9, 0.0),
        ],
        winner=2,
    )
    table = ranked_candidates(result)
    assert table["model"].tolist() == ["rf", "logreg", "mlp_small"]
    assert table["rank"].tolist() == [1, 2, 3]


def test_ranked_candidates_marks_the_engine_winner_and_puts_it_first_among_equal_scores():
    result = _engine_result(
        [("logreg", "median", 0.9, 0.0), ("rf", "median", 0.9, 0.0), ("gb", "median", 0.4, 0.0)],
        winner=1,
    )
    table = ranked_candidates(result)
    assert table["model"].tolist() == ["rf", "logreg", "gb"]
    assert table["winner"].tolist() == [True, False, False]


def test_ranked_candidates_is_an_empty_table_when_the_engine_built_no_candidate():
    table = ranked_candidates(
        {"best_info": None, "all_results": [], "search_result": _search_result([])}
    )
    assert table.empty
    assert list(table.columns) == [
        "rank",
        "candidate_id",
        "model",
        "preprocessing",
        "cv_mean",
        "cv_std",
        "status",
        "winner",
        "model_label",
        "preprocessing_label",
        "note",
    ]


def test_ranked_candidates_adds_readable_names_and_notes_the_winner_and_its_ties():
    result = _engine_result(
        [
            ("svm_clf", "knn", 0.9, 0.03),
            ("svm_clf", "median", 0.9, 0.03),
            ("rf", "median", 0.8, 0.02),
        ]
    )
    table = ranked_candidates(result)
    assert table["model_label"].tolist() == [
        "Support vector machine",
        "Support vector machine",
        "Random forest",
    ]
    assert table["preprocessing_label"].tolist() == [
        "KNN fill, standard scaling",
        "Median fill, standard scaling",
        "Median fill, standard scaling",
    ]
    assert table["note"].tolist() == ["winner", "tied", ""]


def test_contenders_are_the_candidates_within_one_spread_of_the_winner():
    result = _engine_result(
        [
            ("svm_clf", "knn", 0.90, 0.05),
            ("logreg", "median", 0.86, 0.01),
            ("rf", "median", 0.84, 0.20),
            ("gb", "median", None, None),
        ]
    )
    shown = contenders(ranked_candidates(result))
    assert shown["model"].tolist() == ["svm_clf", "logreg"]


def test_verdict_names_the_winner_its_scores_and_the_rows_behind_the_test_score():
    result = _engine_result([("rf", "median", 0.8012, 0.0251), ("logreg", "median", 0.7, 0.02)])
    assert verdict(result, ranked_candidates(result)) == (
        "Best pipeline: Random forest (Median fill, standard scaling). "
        "It scores Macro F1 0.93 on the 30 held-back test rows "
        "and 0.80 ± 0.03 in cross-validation."
    )


def test_verdict_says_when_other_candidates_share_the_top_score():
    result = _engine_result(
        [
            ("svm_clf", "knn", 0.9666, 0.0312),
            ("svm_clf", "median", 0.9666, 0.0312),
            ("rf", "median", 0.9497, 0.0314),
        ]
    )
    assert verdict(result, ranked_candidates(result)).endswith(
        " 1 other candidate has the same cross-validation score to four decimals. "
        "Between exactly equal scores the engine keeps the candidate it tried first."
    )


def test_score_chart_plots_the_scored_candidates_best_first_under_readable_names():
    result = _engine_result(
        [
            ("rf", "median", 0.75, 0.25),
            ("logreg", "median", 0.5, 0.125),
            ("gb", "median", None, None),
        ]
    )
    chart = score_chart(ranked_candidates(result), "f1_macro")
    assert chart["data"]["values"] == [
        {
            "candidate": "1. Random forest · Median fill, standard scaling (winner)",
            "mean": 0.75,
            "low": 0.5,
            "high": 1.0,
            "winner": True,
        },
        {
            "candidate": "2. Logistic regression · Median fill, standard scaling",
            "mean": 0.5,
            "low": 0.375,
            "high": 0.625,
            "winner": False,
        },
    ]


@pytest.mark.parametrize(
    ("uploaded_name", "saved_name"),
    [
        ("../../My table (v2).csv", "My_table_v2.csv"),
        ("C:\\Users\\someone\\data.csv", "data.csv"),
        ("x" * 250 + ".csv", "x" * 80 + ".csv"),
    ],
)
def test_save_upload_keeps_the_file_inside_its_folder_under_a_clean_name(
    tmp_path, uploaded_name, saved_name
):
    saved = save_upload(uploaded_name, b"a,b\n1,2\n", tmp_path)
    assert saved == tmp_path / saved_name
    assert saved.read_bytes() == b"a,b\n1,2\n"


def test_save_upload_gives_names_without_ascii_letters_a_file_of_their_own(tmp_path):
    saved = [save_upload(name, b"a\n1\n", tmp_path) for name in ("..", "数据.csv", "отчет.csv")]
    assert len(set(saved)) == 3
    assert all(re.fullmatch(r"upload_[0-9a-f]{8}\.csv", path.name) for path in saved)
    assert all(path.parent == tmp_path for path in saved)


@pytest.fixture
def work_folder(tmp_path, monkeypatch):
    """The engine writes its reports, history and saved pipeline under the current folder."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_run_search_ranks_the_engine_winner_first_and_reports_the_test_score_and_its_rows(
    work_folder, tiny_csv
):
    result = run_search(tiny_csv, "label")
    table = ranked_candidates(result)
    assert table.loc[0, "model"] == result["best_info"]["model_name"]
    assert table["winner"].tolist() == [True] + [False] * (len(table) - 1)
    assert table["cv_mean"].is_monotonic_decreasing
    assert 0.0 <= result["test_score"] <= 1.0
    # tiny_csv has 30 rows and the engine holds back 20 percent of them.
    assert result["n_test_rows"] == 6


def _open_page():
    return AppTest.from_file(str(PAGE), default_timeout=120).run()


def _ranking(page):
    return next(shown.value for shown in page.dataframe if "Rank" in shown.value.columns)


def _predicted(page):
    return next(shown.value for shown in page.dataframe if "predicted_label" in shown.value.columns)


def _metric(page, label_start: str) -> str:
    return next(shown.value for shown in page.metric if shown.label.startswith(label_start))


def _run(page):
    page.sidebar.button[0].click().run()
    return page


def _captions(page) -> str:
    return " ".join(shown.value for shown in page.caption)


def test_page_runs_the_bundled_sample_and_shows_verdict_winner_scores_and_ranking_with_ids(
    work_folder,
):
    page = _open_page()
    assert not page.exception
    assert page.sidebar.selectbox[0].value == "species"

    _run(page)

    assert not page.exception
    ranking = _ranking(page)
    assert ranking["Rank"].tolist() == list(range(1, len(ranking) + 1))
    assert ranking.loc[0, "Note"] == "winner"
    assert ranking.loc[0, "Engine ids"].startswith("svm_clf · ")
    assert _metric(page, "Winner") == ranking.loc[0, "Model"]
    assert 0.0 <= float(_metric(page, "Test score")) <= 1.0
    told = next(shown.value for shown in page.markdown if shown.value.startswith("Best pipeline:"))
    assert ranking.loc[0, "Model"] in told
    assert "on the 30 held-back test rows" in told
    assert "Always guessing the same answer would score 0.1667" in _captions(page)
    assert len(page.get("vega_lite_chart")) == 1


def test_page_keeps_every_input_in_the_sidebar_and_the_preview_in_an_expander(work_folder):
    page = _open_page()
    assert [button.label for button in page.sidebar.button] == ["Run search"]
    assert not (page.main.button or page.main.selectbox or page.main.radio)
    assert len(page.main.expander) == 1
    assert len(page.main.expander[0].dataframe) == 1


def test_page_draws_only_the_contenders_until_all_candidates_are_asked_for(work_folder):
    page = _run(_open_page())
    scored = len(_ranking(page))
    assert f"of {scored} scored candidates are within one spread of the winner" in _captions(page)

    page.toggle[0].set_value(True).run()

    assert f"All {scored} scored candidates are shown" in _captions(page)


def _upload(page, name: str, data: bytes):
    page.sidebar.radio[0].set_value(UPLOAD_CHOICE).run()
    page.sidebar.file_uploader[0].set_value((name, data, "text/csv")).run()
    return page


def test_page_runs_the_search_on_an_uploaded_table(work_folder, tiny_csv):
    page = _open_page()
    _upload(page, "../My table.csv", tiny_csv.read_bytes())
    assert page.sidebar.selectbox[0].value == "label"

    _run(page)

    assert not page.exception
    assert _ranking(page).loc[0, "Note"] == "winner"
    assert (work_folder / "saved_models" / "My_table_best_pipeline" / "manifest.json").exists()


def test_predict_upload_adds_the_prediction_to_the_uploaded_rows(work_folder, tiny_csv):
    bundle = run_search(tiny_csv, "label")["bundle_path"]
    rows = b"id,number,category\n7,3.0,a\n8,4.0,b\n"

    table = predict_upload(bundle, "../new rows.csv", rows, work_folder / "session")

    assert list(table.columns) == ["id", "number", "category", "predicted_label"]
    assert table["id"].tolist() == ["7", "8"]
    assert table["number"].tolist() == ["3.0", "4.0"]
    assert set(table["predicted_label"]) <= {0, 1}
    assert not (work_folder / "new_rows.csv").exists()


def test_page_predicts_the_rows_of_a_second_upload_after_a_search(work_folder, tiny_csv):
    page = _open_page()
    assert "Predict new rows" not in [shown.value for shown in page.subheader]
    _upload(page, "table.csv", tiny_csv.read_bytes())
    _run(page)
    assert "Predict new rows" in [shown.value for shown in page.subheader]

    page.main.file_uploader[0].set_value(
        ("table.csv", b"number,category\n3.0,a\n4.0,b\n", "text/csv")
    ).run()

    assert not page.exception and not page.error
    assert _predicted(page)["predicted_label"].isin([0, 1]).tolist() == [True, True]
    # The upload of new rows has the name of the first table and must not take its place.
    assert page.metric
    page.run()
    assert page.metric and len(_predicted(page)) == 2


def test_page_explains_new_rows_that_lack_a_column(work_folder):
    page = _run(_open_page())

    page.main.file_uploader[0].set_value(("new.csv", b"sepal_length\n5.1\n", "text/csv")).run()

    assert not page.exception
    assert page.error[0].value == "These rows could not be predicted."
    assert "petal_length" in page.text[-1].value
    assert page.metric


def test_page_shows_the_reason_when_the_engine_refuses_a_table(work_folder):
    notes = "\n".join(f"{i},{i % 2},a long free text remark number {i}" for i in range(40))
    page = _open_page()
    _upload(page, "remarks.csv", f"number,label,remark\n{notes}\n".encode())
    page.sidebar.selectbox[0].set_value("label").run()

    _run(page)

    assert not page.exception
    assert page.error[0].value == "The search could not run."
    assert "free-text" in page.text[0].value


def test_page_script_finds_the_engine_when_started_from_another_folder(tmp_path):
    # `streamlit run examples/app.py` puts only examples/ on the import path, like this run.
    completed = subprocess.run(
        [sys.executable, str(PAGE)], cwd=tmp_path, capture_output=True, text=True, timeout=120
    )
    assert completed.returncode == 0, completed.stderr[-2000:]


def test_page_runs_the_task_that_was_chosen_and_drops_the_result_when_it_changes(
    work_folder, tiny_csv
):
    page = _open_page()
    _upload(page, "d.csv", tiny_csv.read_bytes())
    task = page.sidebar.selectbox[1]
    assert (task.label, task.value) == ("Task", "Guess from the target")
    _run(page)
    assert _metric(page, "Test score (Macro F1)")

    page.sidebar.selectbox[1].set_value("Regression").run()
    assert not page.metric
    _run(page)

    assert not page.exception
    assert _metric(page, "Test score (R²)")


def test_page_names_a_column_that_labels_the_rows_and_can_leave_it_out(work_folder, tiny_csv):
    header, *rows = tiny_csv.read_text().splitlines()
    table = "\n".join([f"customer_id,{header}", *(f"C{i},{row}" for i, row in enumerate(rows))])
    page = _open_page()
    _upload(page, "d.csv", table.encode())
    assert "customer_id" in page.sidebar.text[0].value
    choice = page.sidebar.multiselect[0]
    assert (choice.value, choice.options) == ([], ["customer_id", "number", "category"])

    choice.set_value(["customer_id"]).run()
    assert not page.sidebar.text
    _run(page)

    assert not page.exception and page.metric
    manifest = work_folder / "saved_models" / "d_best_pipeline" / "manifest.json"
    assert json.loads(manifest.read_text())["input_columns"] == ["number", "category"]

    page.sidebar.multiselect[0].set_value([]).run()
    assert not page.metric


def test_page_drops_the_old_result_when_another_table_arrives_under_the_same_name(
    work_folder, tiny_csv
):
    page = _open_page()
    _upload(page, "d.csv", tiny_csv.read_bytes())
    _run(page)
    assert page.metric

    other_rows = tiny_csv.read_bytes().replace(b",a,", b",z,")
    page.sidebar.file_uploader[0].set_value(("d.csv", other_rows, "text/csv")).run()

    assert not page.metric


def test_page_explains_empty_target_values(work_folder):
    rows = "\n".join(f"{i},{'' if i % 10 == 0 else i % 2}" for i in range(40))
    page = _open_page()
    _upload(page, "gaps.csv", f"number,label\n{rows}\n".encode())

    _run(page)

    assert not page.exception
    assert "'label' has empty values in 4 of 40 rows" in page.text[0].value


def test_page_explains_column_names_that_repeat(work_folder):
    page = _open_page()
    _upload(page, "twice.csv", b"a,a ,label\n1,2,x\n3,4,y\n")

    assert not page.exception
    assert page.error[0].value == "This file could not be loaded."
    assert "more than once: a" in page.text[0].value


def test_page_says_so_when_the_table_has_no_column_besides_the_target(work_folder):
    rows = "\n".join(str(i % 2) for i in range(40))
    page = _open_page()
    _upload(page, "bare.csv", f"label\n{rows}\n".encode())

    _run(page)

    assert not page.exception
    assert page.error[0].value == "The search could not run."
    assert "no column besides the target 'label'" in page.text[0].value


def test_page_lists_the_engine_reasons_when_every_candidate_fails(work_folder):
    rows = "\n".join(f"{i},{'inf' if i == 3 else i * 0.5}" for i in range(60))
    page = _open_page()
    _upload(page, "endless.csv", f"x,y\n{rows}\n".encode())

    _run(page)

    assert not page.exception
    assert page.error[0].value == "No candidate could be evaluated on this table."
    assert "infinity" in page.text[0].value
    assert not [shown for shown in page.caption if "Saved pipeline" in shown.value]


def test_page_shows_the_result_and_the_reason_when_the_history_is_unreadable(work_folder, tiny_csv):
    (work_folder / "experiments").mkdir()
    (work_folder / "experiments" / "meta_train.csv").write_text("dataset_name,metric\nold,0.8\n")
    page = _open_page()
    _upload(page, "table.csv", tiny_csv.read_bytes())

    _run(page)

    assert not page.exception and not page.error
    assert _ranking(page).loc[0, "Note"] == "winner"
    assert "Meta-model retraining disabled" in page.text[0].value
