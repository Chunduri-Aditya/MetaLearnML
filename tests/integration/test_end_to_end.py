from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from engine.bundle import predict_table
from engine.config import AutoMLConfig
from engine.orchestrator import run_automl
from engine.predictor import BestModelPredictor
from engine.splitting import create_outer_split

pytestmark = pytest.mark.integration


def test_end_to_end_untouched_test_and_raw_bundle(tmp_path, tiny_csv):
    config = AutoMLConfig(
        csv_path=str(tiny_csv),
        label_col="label",
        use_proxy_ranking=False,
        use_meta_learning=False,
        ordering_mode="registry",
        max_candidates=1,
        cv_folds=3,
        max_epochs=1,
        early_stopping_patience=1,
        n_jobs=1,
        results_csv=str(tmp_path / "results.csv"),
        ckpt_dir=str(tmp_path / "models"),
        report_dir=str(tmp_path / "reports"),
    )
    result = run_automl(config)
    assert result["selection_cv_mean"] is not None
    assert result["test_score"] is not None
    bundle = result["best_info"]["bundle_path"]
    assert Path(bundle, "manifest.json").exists()
    assert Path(bundle, "label_encoder.joblib").exists()
    predictor = BestModelPredictor(bundle_path=bundle)
    raw = pd.read_csv(tiny_csv).drop(columns=["label"]).iloc[:3]
    assert len(predictor.predict_raw(raw)) == 3
    assert len(predictor.predict_dataframe(raw)) == 3
    assert Path(result["report_paths"]["json"]).exists()
    persisted = pd.read_csv(tmp_path / "results.csv")
    assert persisted["candidate_id"].nunique() == len(result["search_result"].proposed_ranking)
    assert "skipped" in set(persisted["status"])


def test_r2_on_too_few_rows_is_refused_before_the_search(tmp_path, monkeypatch):
    # 12 rows leave 9 for five folds, so one fold has a single row and R2 has no value there.
    monkeypatch.chdir(tmp_path)
    csv_path = tmp_path / "small.csv"
    pd.DataFrame({"x": range(12), "y": [value * 1.5 for value in range(12)]}).to_csv(
        csv_path, index=False
    )
    config = AutoMLConfig(
        str(csv_path), label_col="y", task_type="regression", max_candidates=1, n_jobs=1
    )
    with pytest.raises(ValueError, match="R² needs at least 2 rows"):
        run_automl(config)
    assert not (tmp_path / "saved_models").exists()


def test_the_reason_names_the_task_option_when_numbers_have_too_few_rows_as_classes(tmp_path):
    # 45 ages with 4 rows each: enough for the test split, too few for five folds.
    csv_path = tmp_path / "people.csv"
    ages = [20 + index % 45 for index in range(180)]
    pd.DataFrame({"visits": range(180), "age": ages}).to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match="every class.*use --task regression"):
        run_automl(AutoMLConfig(str(csv_path), label_col="age", n_jobs=1))


def _quick_run(csv_path: Path, label: str, **options):
    return run_automl(
        AutoMLConfig(
            str(csv_path),
            label_col=label,
            max_candidates=1,
            cv_folds=3,
            max_epochs=1,
            early_stopping_patience=1,
            n_jobs=1,
            **options,
        )
    )


def test_the_naive_accuracy_is_the_share_of_the_most_common_class_in_the_test_rows(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    table = pd.DataFrame({"width": range(100), "label": (["a"] * 7 + ["b"] * 3) * 10})
    table.to_csv("table.csv", index=False)

    result = _quick_run(Path("table.csv"), "label", metric_name="accuracy")

    assert result["n_test_rows"] == 20
    assert result["naive_score"] == pytest.approx(14 / 20)
    report = json.loads(Path(result["report_paths"]["json"]).read_text())
    assert report["run"]["naive_score"] == result["naive_score"]
    assert report["run"]["target_name"] == "label"
    assert report["run"]["test_rows"] == 20
    assert (report["run"]["candidates_tried"], report["run"]["candidates_total"]) == (1, 14)
    assert result["bundle_path"] in report["run"]["predict_command"]
    # The naive score is not a candidate: it is not in the results and not in the history.
    assert len(result["all_results"]) == 1
    assert pd.read_csv("experiments/meta_train.csv")["candidate_id"].nunique() == 1


def test_the_naive_score_of_a_number_is_the_error_of_the_mean(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    table = pd.DataFrame({"width": range(60), "price": [value * 1.5 for value in range(60)]})
    table.to_csv("table.csv", index=False)

    result = _quick_run(Path("table.csv"), "price", metric_name="rmse")

    test_rows = create_outer_split(table["price"], "regression", test_ratio=0.2, random_state=42)
    held_back = table["price"].iloc[test_rows.test_indices]
    mean = table["price"].iloc[test_rows.development_indices].mean()
    assert result["naive_score"] == pytest.approx(((held_back - mean) ** 2).mean() ** 0.5)


def test_a_table_of_the_same_name_does_not_replace_another_saved_pipeline(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tables = {
        "flowers": pd.DataFrame({"width": range(30), "label": ["a", "b"] * 15}),
        "houses": pd.DataFrame({"rooms": range(30), "label": ["x", "y"] * 15}),
    }
    for name, table in tables.items():
        Path(name).mkdir()
        table.to_csv(Path(name, "data.csv"), index=False)

    flowers = _quick_run(Path("flowers/data.csv"), "label")["bundle_path"]
    houses = _quick_run(Path("houses/data.csv"), "label")["bundle_path"]

    assert Path(flowers) == Path("saved_models/data_best_pipeline")
    assert houses != flowers
    for folder, table in ((flowers, tables["flowers"]), (houses, tables["houses"])):
        predicted = BestModelPredictor(bundle_path=folder).predict_dataframe(table.head(3))
        assert set(predicted) <= set(table["label"])
    # A new version of a table, with the same columns and target, takes the place of the old one.
    tables["houses"].head(28).to_csv("houses/data.csv", index=False)
    assert _quick_run(Path("houses/data.csv"), "label")["bundle_path"] == houses
    # The same input columns with another target are another task.
    tables["flowers"].rename(columns={"label": "colour"}).to_csv("flowers/data.csv", index=False)
    assert _quick_run(Path("flowers/data.csv"), "colour")["bundle_path"] not in {flowers, houses}


def test_predict_table_estimates_a_number_for_every_new_row(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    houses = pd.DataFrame({"floor area": range(20, 80), "rooms": [1, 2, 3] * 20})
    houses["price"] = houses["floor area"] * 2.5 + 0.25
    houses.to_csv("houses.csv", index=False)
    bundle = _quick_run(Path("houses.csv"), "price")["bundle_path"]
    # The target in the new file is left as it is and plays no part.
    houses.head(4).assign(price="unknown").to_csv("new.csv", index=False)

    table = predict_table(bundle, "new.csv")

    assert list(table.columns) == ["floor area", "rooms", "price", "predicted_price"]
    assert table["price"].tolist() == ["unknown"] * 4
    assert pd.api.types.is_float_dtype(table["predicted_price"])
    assert table["predicted_price"].notna().all()


def test_a_dropped_column_is_not_needed_later_and_makes_another_task_in_the_history(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    table = pd.DataFrame({"width": range(30), "label": ["a", "b"] * 15})
    table.insert(0, "customer_id", [f"C{index}" for index in range(30)])
    table.insert(1, "order_id", range(30))
    table.to_csv("table.csv", index=False)

    whole = _quick_run(Path("table.csv"), "label")["bundle_path"]
    smaller = _quick_run(Path("table.csv"), "label", drop_columns=("order_id", "customer_id"))[
        "bundle_path"
    ]

    assert json.loads(Path(whole, "manifest.json").read_text())["input_columns"] == [
        "customer_id",
        "order_id",
        "width",
    ]
    assert json.loads(Path(smaller, "manifest.json").read_text())["input_columns"] == ["width"]
    # A file that still has the columns can be used as it is.
    predicted = predict_table(smaller, "table.csv")
    assert list(predicted.columns) == [*table.columns, "predicted_label"]
    raw = hashlib.sha256(Path("table.csv").read_bytes()).hexdigest()
    first, second = pd.read_csv("experiments/meta_train.csv")["dataset_checksum"].unique()
    # Without dropped columns the checksum is the one that earlier versions wrote.
    assert first == hashlib.sha256(json.dumps([raw, "label"]).encode()).hexdigest()
    assert second != first
    _quick_run(Path("table.csv"), "label", drop_columns=("customer_id", "order_id"))
    assert pd.read_csv("experiments/meta_train.csv")["dataset_checksum"].nunique() == 2


def test_a_second_run_takes_over_the_history_rows_of_an_older_version(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pd.DataFrame({"width": range(30), "label": ["a", "b"] * 15}).to_csv("table.csv", index=False)
    _quick_run(Path("table.csv"), "label")
    history = pd.read_csv("experiments/meta_train.csv")
    current = history["dataset_checksum"].unique().tolist()
    # An older version wrote the checksum of the file alone.
    history["dataset_checksum"] = hashlib.sha256(Path("table.csv").read_bytes()).hexdigest()
    history["repository_commit"] = "older"
    history.to_csv("experiments/meta_train.csv", index=False)

    _quick_run(Path("table.csv"), "label")

    after = pd.read_csv("experiments/meta_train.csv")
    assert len(after) == 2 * len(history)
    assert after["dataset_checksum"].unique().tolist() == current


def test_predict_table_reads_codes_as_text_when_all_new_codes_are_digits(tmp_path, monkeypatch):
    # In the training table "B" makes the code column text. In the new file it is all digits.
    monkeypatch.chdir(tmp_path)
    codes = pd.DataFrame({"code": ["1", "07", "B"] * 20, "label": ["x", "y", "x"] * 20})
    codes.to_csv("codes.csv", index=False)
    bundle = _quick_run(Path("codes.csv"), "label", ordering_mode="registry")["bundle_path"]
    Path("new.csv").write_text("code\n07\n1\n07\n")

    assert predict_table(bundle, "new.csv")["predicted_label"].tolist() == ["y", "x", "y"]


def test_predict_table_takes_an_empty_cell_in_a_true_or_false_column_and_refuses_text(
    tmp_path, monkeypatch
):
    # Without a gap pandas reads True and False as numbers. With one it does not.
    monkeypatch.chdir(tmp_path)
    members = pd.DataFrame({"active": [True, False] * 30, "label": ["stays", "leaves"] * 30})
    members.to_csv("members.csv", index=False)
    bundle = _quick_run(Path("members.csv"), "label", ordering_mode="registry")["bundle_path"]
    manifest = json.loads(Path(bundle, "manifest.json").read_text())
    assert manifest["numeric_columns"] == ["active"]

    Path("gap.csv").write_text("name,active\nAnn,True\nBen,\nCid,False\n")
    predicted = predict_table(bundle, "gap.csv")["predicted_label"].tolist()
    assert [predicted[0], predicted[2]] == ["stays", "leaves"]
    assert predicted[1] in {"stays", "leaves"}

    Path("text.csv").write_text("name,active\nAnn,True\nBen,maybe\nCid,\n")
    with pytest.raises(ValueError, match="'active' holds text in text.csv"):
        predict_table(bundle, "text.csv")


def test_predict_table_reads_true_and_false_as_text_when_training_had_a_third_word(
    tmp_path, monkeypatch
):
    # "unknown" makes the training column text. In the new file it holds TRUE and FALSE alone.
    monkeypatch.chdir(tmp_path)
    members = {"active": ["TRUE", "FALSE", "unknown"] * 20, "label": ["stays", "goes", "goes"] * 20}
    pd.DataFrame(members).to_csv("members.csv", index=False)
    bundle = _quick_run(Path("members.csv"), "label", ordering_mode="registry")["bundle_path"]
    Path("new.csv").write_text("active\nTRUE\nFALSE\n")

    assert predict_table(bundle, "new.csv")["predicted_label"].tolist() == ["stays", "goes"]


def test_predict_table_gives_every_cell_back_as_it_was_written(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    people = pd.DataFrame({"visits": range(60), "label": ["x", "y"] * 30})
    people.to_csv("people.csv", index=False)
    bundle = _quick_run(Path("people.csv"), "label")["bundle_path"]
    # Zeros in front, a whole number next to an empty cell, a closing zero, a word for "no value".
    rows = ["007,3,1.50,NA", "010,,2.00,None", "011,12,1e3,"]
    Path("new.csv").write_text("\n".join(["code,visits,price,note", *rows]) + "\n")

    predict_table(bundle, "new.csv").to_csv("out.csv", index=False)

    header, *written = Path("out.csv").read_text().splitlines()
    assert header == "code,visits,price,note,predicted_label"
    assert [line.rpartition(",")[0] for line in written] == rows
    assert {line.rpartition(",")[2] for line in written} <= {"x", "y"}


def test_predict_table_keeps_a_column_that_already_has_the_name_of_the_prediction(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    people = pd.DataFrame({"visits": range(60), "label": ["x", "y"] * 30})
    people.to_csv("people.csv", index=False)
    bundle = _quick_run(Path("people.csv"), "label")["bundle_path"]
    Path("new.csv").write_text("visits,predicted_label\n3,last week\n4,last week\n")

    table = predict_table(bundle, "new.csv")

    assert list(table.columns) == ["visits", "predicted_label", "predicted_label_new"]
    assert table["predicted_label"].tolist() == ["last week"] * 2
    assert set(table["predicted_label_new"]) <= {"x", "y"}
    assert "'predicted_label_new'" in capsys.readouterr().out


def test_predict_table_names_the_folder_when_a_file_of_the_pipeline_is_damaged(
    tmp_path, monkeypatch, tiny_csv
):
    monkeypatch.chdir(tmp_path)
    bundle = Path(_quick_run(tiny_csv, "label", ordering_mode="registry")["bundle_path"])
    files = sorted(path.name for path in bundle.iterdir())
    assert files == ["label_encoder.joblib", "manifest.json", "model.joblib", "preprocessor.joblib"]
    for name in files:
        whole = (bundle / name).read_bytes()
        for left in (whole[:1], whole[: len(whole) // 2]):
            (bundle / name).write_bytes(left)
            with pytest.raises(ValueError, match="saved_models/tiny_best_pipeline cannot be read"):
                predict_table(bundle, tiny_csv)
        (bundle / name).write_bytes(whole)
    assert len(predict_table(bundle, tiny_csv)) == 30


def test_the_history_keeps_the_rows_of_every_target_of_one_table(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    csv_path = tmp_path / "data.csv"
    pd.DataFrame(
        {"number": range(30), "colour": ["r", "g"] * 15, "shape": ["o", "o", "x"] * 10}
    ).to_csv(csv_path, index=False)

    first = _quick_run(csv_path, "colour")["history_summary"].accepted_rows
    both = _quick_run(csv_path, "shape")["history_summary"].accepted_rows
    again = _quick_run(csv_path, "shape")["history_summary"].accepted_rows

    assert first == 3  # one candidate on three folds
    assert both == 6
    assert again == 6


def test_an_unreadable_history_does_not_cost_the_report(tmp_path, monkeypatch, tiny_csv):
    monkeypatch.chdir(tmp_path)
    history = tmp_path / "experiments" / "meta_train.csv"
    history.parent.mkdir()
    history.write_text("dataset_name,metric\nold,0.8\n")

    result = _quick_run(tiny_csv, "label")

    assert Path(result["report_paths"]["markdown"]).exists()
    assert "migrate_meta_history.py" in result["search_result"].meta_ranking_reason
    assert history.read_text() == "dataset_name,metric\nold,0.8\n"


@pytest.mark.parametrize(
    "content",
    [b"", b'dataset_name,metric\nold,"0.8\n', b"\xff\xfe\xfd\n" * 40],
    ids=["empty", "open quote", "not text"],
)
def test_a_history_that_is_no_csv_does_not_cost_the_report(
    tmp_path, monkeypatch, tiny_csv, content
):
    monkeypatch.chdir(tmp_path)
    history = tmp_path / "experiments" / "meta_train.csv"
    history.parent.mkdir()
    history.write_bytes(content)

    result = _quick_run(tiny_csv, "label")

    assert Path(result["report_paths"]["markdown"]).exists()
    assert "meta_train.csv" in result["search_result"].meta_ranking_reason
    assert history.read_bytes() == content


def test_the_graph_warning_comes_only_when_the_graph_is_partly_configured(
    tmp_path, monkeypatch, tiny_csv, capsys
):
    monkeypatch.chdir(tmp_path)
    for name in ("NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
    _quick_run(tiny_csv, "label")
    assert "NEO4J" not in capsys.readouterr().out
    monkeypatch.setenv("NEO4J_USER", "somebody")
    _quick_run(tiny_csv, "label")
    assert "NEO4J_PASSWORD is not set" in capsys.readouterr().out


def test_notes_on_another_task_are_not_called_missing(tmp_path, monkeypatch, tiny_csv):
    monkeypatch.chdir(tmp_path)
    first = _quick_run(tiny_csv, "label")["search_result"].meta_ranking_reason
    second = _quick_run(tiny_csv, "number")["search_result"].meta_ranking_reason
    assert first.startswith("no notes from earlier runs yet")
    assert second.startswith("too few notes from earlier runs on this task and metric yet")


def test_config_defaults_and_compatibility_alias(tmp_path):
    csv_path = tmp_path / "data.csv"
    pd.DataFrame({"x": range(20), "label": [0, 1] * 10}).to_csv(csv_path, index=False)
    config = AutoMLConfig(
        str(csv_path),
        use_proxy_ranking=False,
        use_meta_learning=True,
    )
    assert config.ordering_mode == "meta"
    assert config.test_ratio == 0.2 and config.cv_folds == 5 and config.random_state == 42
    with pytest.warns(DeprecationWarning):
        translated = AutoMLConfig(str(csv_path), train_ratio=0.75)
    assert translated.test_ratio == 0.25
    with pytest.raises(ValueError, match="test_ratio"):
        AutoMLConfig(str(csv_path), test_ratio=1.0)
