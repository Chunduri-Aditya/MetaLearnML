from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from utils.datasets import (
    _auto_detect_label_column,
    analyze_target,
    compute_dataset_metadata,
    infer_feature_types,
    infer_task_type,
    load_csv_classification,
    load_csv_with_fallback,
    load_raw_tabular_dataset,
    load_tabular_dataset,
    row_labels,
    validate_dataset_size,
)


def test_missing_fraction_exact_and_empty_edge_case():
    frame = pd.DataFrame(np.arange(20, dtype=float).reshape(5, 4))
    frame.iloc[0, :] = np.nan
    meta = compute_dataset_metadata(frame, np.arange(5), "regression")
    assert meta["missing_value_fraction"] == 0.2
    empty = compute_dataset_metadata(pd.DataFrame(index=range(3)), [1, 2, 3], "regression")
    assert empty["missing_value_fraction"] == 0.0


def test_text_is_inferred_and_rejected():
    frame = pd.DataFrame(
        {"notes": [f"long natural language sentence number {index}" for index in range(20)]}
    )
    assert infer_feature_types(frame)["notes"] == "text"
    with pytest.raises(ValueError, match="free-text"):
        compute_dataset_metadata(frame, np.arange(20), "regression", reject_text=True)


def test_codes_are_categorical_not_text():
    frame = pd.DataFrame({"zip": [f"{90000 + index}" for index in range(30)]})
    assert infer_feature_types(frame)["zip"] == "categorical"


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([0.1, 0.2, 0.3], "regression"),
        ([0, 1, 0, 1], "binary_classification"),
        ([0.0, 1.0, 1.0, 0.0], "binary_classification"),
        ([0.0, 0.5, 0.5, 0.0], "regression"),
        ([0.0, 1.0, 2.0, 0.0], "regression"),
    ],
)
def test_task_inference(values, expected):
    assert infer_task_type(pd.Series(values)) == expected


def test_raw_and_compatibility_loaders(tiny_csv):
    raw = load_raw_tabular_dataset(str(tiny_csv), label_col="label")
    loaded = load_tabular_dataset(str(tiny_csv), label_col="label")
    assert raw["X_df"].shape == (30, 2)
    assert loaded["meta"]["missing_value_fraction"] == 0.0
    assert set(loaded["y"]) == {0, 1}


def test_dataset_id_holds_the_file_name_and_no_folder(tiny_csv):
    raw = load_raw_tabular_dataset(str(tiny_csv), label_col="label")
    assert raw["dataset_id"] == "local:tiny.csv"


def test_legacy_classification_loader_and_target_helpers(tiny_csv):
    descriptor = load_csv_classification(str(tiny_csv), label_col="label")
    assert descriptor.n_samples == 30
    assert descriptor.n_classes == 2
    assert len(descriptor.to_tensor_dataset()) == 30
    assert _auto_detect_label_column(pd.read_csv(tiny_csv)) == "label"
    assert analyze_target(pd.Series(["a", "a", "b"]))["target_type"] == "binary"
    with pytest.raises(ValueError, match="too small"):
        validate_dataset_size(4, 2)


def test_csv_loader_refuses_column_names_that_repeat_after_cleaning(tmp_path):
    path = tmp_path / "twice.csv"
    path.write_text("a,a ,label\n1,2,x\n3,4,y\n")
    with pytest.raises(ValueError, match="more than once: a"):
        load_csv_with_fallback(str(path))


@pytest.mark.parametrize(
    "text",
    ["a,label\n1,x,\n2,y,\n", "a,label\n1,x,,\n2,y,,\n", "a,label\nfirst,1,x\nsecond,2,y\n"],
    ids=["comma at the end", "two commas at the end", "column without a name"],
)
def test_csv_loader_refuses_rows_with_more_cells_than_the_header(tmp_path, text):
    path = tmp_path / "shifted.csv"
    path.write_text(text)
    with pytest.raises(ValueError, match="shifted.csv have more cells than its header"):
        load_csv_with_fallback(str(path))


def test_csv_loader_reads_rows_that_end_with_a_comma_when_the_header_does_too(tmp_path):
    path = tmp_path / "even.csv"
    path.write_text("a,label,\n1,x,\n2,y,\n")
    frame = load_csv_with_fallback(str(path))
    assert frame["a"].tolist() == [1, 2]
    assert frame["label"].tolist() == ["x", "y"]


def test_a_true_or_false_column_with_a_gap_holds_numbers_as_it_does_without_one(tmp_path):
    path = tmp_path / "members.csv"
    path.write_text("active,paid,answer\nTrue,True,True\n,False,maybe\nFalse,True,\n")
    frame = load_csv_with_fallback(str(path))
    assert infer_feature_types(frame) == {
        "active": "numeric",
        "paid": "numeric",
        "answer": "categorical",
    }
    assert frame["active"].fillna(-1).tolist() == [1, -1, 0]
    assert load_csv_with_fallback(str(path), dtype=str)["active"].fillna("").tolist() == [
        "True",
        "",
        "False",
    ]


def test_raw_loader_refuses_a_target_with_empty_values(tmp_path):
    path = tmp_path / "gaps.csv"
    path.write_text("number,label\n1,a\n2,\n3,b\n")
    with pytest.raises(ValueError, match="'label' has empty values in 1 of 3 rows"):
        load_raw_tabular_dataset(str(path), label_col="label")


def test_raw_loader_counts_target_cells_that_hold_only_spaces_as_empty(tmp_path):
    path = tmp_path / "spaces.csv"
    path.write_text("number,price\n1,2.5\n2, \n3,4.1\n")
    with pytest.raises(ValueError, match="'price' has empty values in 1 of 3 rows"):
        load_raw_tabular_dataset(str(path), label_col="price")


def test_raw_loader_refuses_a_table_with_no_column_besides_the_target(tmp_path):
    path = tmp_path / "bare.csv"
    path.write_text("id,label\n1,a\n2,b\n")
    with pytest.raises(ValueError, match="no column besides the target 'label'"):
        load_raw_tabular_dataset(str(path), label_col="label")


def _customers(rows: int = 40) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_id": [f"C{i:03}" for i in range(rows)],
            "order_id": range(1000, 1000 + rows),
            "joined": pd.date_range("2024-01-01", periods=rows).strftime("%Y-%m-%d"),
            "visits": range(rows),
            "town_id": [i % 5 for i in range(rows)],
            "town": ["Rome", "Oslo"] * (rows // 2),
            "label": ["yes", "no"] * (rows // 2),
        }
    )


def test_row_labels_are_texts_and_id_numbers_that_differ_in_nearly_every_row():
    table = _customers().drop(columns=["label"])
    assert row_labels(table) == ["customer_id", "order_id", "joined"]
    # 38 of 40 rows are 95 percent, 37 are not.
    table["customer_id"] = [*table["customer_id"][:38], "C000", "C000"]
    assert "customer_id" in row_labels(table)
    table["customer_id"] = [*table["customer_id"][:37], "C000", "C000", "C000"]
    assert "customer_id" not in row_labels(table)
    # In a short table many columns differ in every row.
    assert row_labels(_customers(18)) == []


def test_raw_loader_names_the_row_labels_and_keeps_them(tmp_path, capsys):
    path = tmp_path / "customers.csv"
    _customers().to_csv(path, index=False)
    raw = load_raw_tabular_dataset(str(path), label_col="label")
    printed = capsys.readouterr().out
    assert "'customer_id' is different in nearly every row" in printed
    assert "--drop customer_id" in printed
    assert list(raw["X_df"].columns) == list(_customers().columns[:-1])


def test_raw_loader_leaves_out_the_columns_to_drop(tmp_path, capsys):
    path = tmp_path / "customers.csv"
    _customers().to_csv(path, index=False)
    dropped = ["customer_id", "order_id", "joined"]
    raw = load_raw_tabular_dataset(str(path), label_col="label", drop_columns=dropped)
    assert list(raw["X_df"].columns) == ["visits", "town_id", "town"]
    assert "nearly every row" not in capsys.readouterr().out


@pytest.mark.parametrize(
    ("dropped", "reason"),
    [("nothing", "Columns to drop that are not in the table: nothing"), ("label", "is the target")],
)
def test_raw_loader_refuses_to_drop_the_target_or_an_unknown_column(tmp_path, dropped, reason):
    path = tmp_path / "customers.csv"
    _customers().to_csv(path, index=False)
    with pytest.raises(ValueError, match=reason):
        load_raw_tabular_dataset(str(path), label_col="label", drop_columns=[dropped])
