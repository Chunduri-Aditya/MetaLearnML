"""The README quickstart command runs on the CSV that ships with the repo."""

from __future__ import annotations

import io
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.integration

REPO = Path(__file__).resolve().parents[2]
SAMPLE_CSV = REPO / "examples" / "data" / "iris.csv"


def _main(folder: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    """Run main.py from ``folder``, so its default output paths land there."""
    return subprocess.run(
        [sys.executable, str(REPO / "main.py"), *arguments],
        cwd=folder,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_sample_csv_is_bundled():
    frame = pd.read_csv(SAMPLE_CSV)
    assert frame.shape == (150, 5)
    assert frame["species"].nunique() == 3


def test_autopilot_cli_runs_on_bundled_csv(tmp_path):
    # Run from tmp_path so the default relative output paths land there, not in the repo.
    completed = subprocess.run(
        [
            sys.executable,
            str(REPO / "main.py"),
            "--autopilot",
            str(SAMPLE_CSV),
            "--label",
            "species",
            "--max-candidates",
            "1",
            "--cv-folds",
            "3",
            "--ordering",
            "registry",
            "--no-use-proxy",
            "--no-use-meta-learning",
            "--target",
            "1.5",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stdout[-2000:] + completed.stderr[-2000:]
    results = pd.read_csv(tmp_path / "experiments" / "results.csv")
    assert len(results) >= 1
    # The person who runs the command reads the outcome in the terminal, not only in a file.
    for expected in ("Best model", "Untouched test", "Saved pipeline", "Learned order"):
        assert expected in completed.stdout
    assert "Target 1.5 not reached\n" in completed.stdout
    assert "Learned order: not used (switched off)\n" in completed.stdout
    assert (
        "Task: classification (guessed from the target column; set it with --task)"
        in completed.stdout
    )


@pytest.mark.parametrize(
    ("rows", "reason"),
    [
        (None, "CSV file not found"),
        ("number,label\n1,a\n2,\n3,b\n", "'label' has empty values in 1 of 3 rows"),
        ("x,label\n" + "".join(f"{i},{i * 1.5}\n" for i in range(12)), "R² needs at least 2 rows"),
        (
            "remark,label\n" + "".join(f"a long free remark {i},{i % 2}\n" for i in range(40)),
            "does not support inferred free-text features",
        ),
        (
            "x,label\n" + "".join(f"{i},{i % 2},\n" for i in range(40)),
            "more cells than its header",
        ),
    ],
    ids=["missing file", "empty target", "too small", "free text", "comma at the end"],
)
def test_autopilot_cli_gives_the_reason_without_a_traceback(tmp_path, rows, reason):
    csv_path = tmp_path / "table.csv"
    if rows is not None:
        csv_path.write_text(rows)
    completed = subprocess.run(
        [sys.executable, str(REPO / "main.py"), "--autopilot", str(csv_path), "--label", "label"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert completed.returncode == 2
    assert reason in completed.stderr
    assert "Traceback" not in completed.stderr


@pytest.mark.parametrize(
    ("metric", "values", "reason"),
    [
        ("r2", ["yes", "no"], "r2 is a regression metric and this target is classification"),
        (
            "accuracy",
            [0.5, 1.25],
            "accuracy is a classification metric and this target is regression",
        ),
    ],
)
def test_a_metric_that_does_not_fit_the_task_is_refused_before_the_search(
    tmp_path, metric, values, reason
):
    rows = "".join(f"{i},{values[i % 2]}\n" for i in range(40))
    (tmp_path / "table.csv").write_text(f"x,label\n{rows}")
    completed = _main(tmp_path, "--autopilot", "table.csv", "--label", "label", "--metric", metric)
    assert completed.returncode == 2
    assert reason in completed.stderr
    assert "Traceback" not in completed.stderr
    assert not (tmp_path / "experiments" / "results.csv").exists()


def _ages(folder: Path) -> None:
    """A table of 200 people with 45 different ages, and one age that only one person has."""
    ages = [99] + [20 + (i * 7) % 44 for i in range(1, 200)]
    rows = "".join(f"{i % 13},{age * 0.5 + i % 3},{age}\n" for i, age in enumerate(ages))
    (folder / "people.csv").write_text(f"visits,score,age\n{rows}")


def test_a_number_that_looks_like_classes_can_be_estimated_with_the_task_option(tmp_path):
    _ages(tmp_path)
    people = ("--autopilot", "people.csv", "--label", "age")

    guessed = _main(tmp_path, *people)
    assert guessed.returncode == 2
    assert "at least two rows" in guessed.stderr
    assert "--task regression" in guessed.stderr

    told = _main(
        tmp_path, *people, "--task", "regression", "--max-candidates", "1", "--ordering", "registry"
    )
    assert told.returncode == 0, told.stdout[-2000:] + told.stderr[-2000:]
    assert "Task: regression\n" in told.stdout


def test_a_column_that_names_the_rows_can_be_left_out_with_the_drop_option(tmp_path):
    rows = "".join(
        f"C{i},written on day {i},{i % 7},{'no' if i % 2 else 'yes'}\n" for i in range(40)
    )
    (tmp_path / "customers.csv").write_text(f"customer_id,remark,visits,label\n{rows}")
    customers = ("--autopilot", "customers.csv", "--label", "label", "--max-candidates", "1")

    refused = _main(tmp_path, *customers)
    assert refused.returncode == 2
    assert "'customer_id' is different in nearly every row" in refused.stdout
    assert "--drop" in refused.stderr and "remark" in refused.stderr

    unknown = _main(tmp_path, *customers, "--drop", "remarks")
    assert unknown.returncode == 2
    assert "remarks" in unknown.stderr and "Traceback" not in unknown.stderr

    done = _main(tmp_path, *customers, "--drop", "customer_id", "--drop", "remark")
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    manifest = tmp_path / "saved_models" / "customers_best_pipeline" / "manifest.json"
    assert json.loads(manifest.read_text())["input_columns"] == ["visits"]


def test_regression_on_a_text_target_is_refused(tmp_path):
    completed = _main(
        tmp_path, "--autopilot", str(SAMPLE_CSV), "--label", "species", "--task", "regression"
    )
    assert completed.returncode == 2
    assert "'species' does not hold numbers" in completed.stderr
    assert "Traceback" not in completed.stderr


NEW_FLOWERS = """id,sepal_length,sepal width ,petal_length,petal_width
7,5.1,3.5,1.4,0.2
8,6.0,2.7,5.1,1.6
9,6.7,3.1,5.6,2.4
"""


@pytest.fixture(scope="module")
def iris_run(tmp_path_factory):
    """One quick search on the iris sample: its folder and what it printed."""
    folder = tmp_path_factory.mktemp("iris")
    quick = ("--max-candidates", "1", "--cv-folds", "3", "--target", "0.1")
    completed = _main(folder, "--autopilot", str(SAMPLE_CSV), "--label", "species", *quick)
    assert completed.returncode == 0, completed.stdout[-2000:] + completed.stderr[-2000:]
    return folder, completed.stdout


def test_the_output_says_that_the_target_was_reached_and_why_no_notes_were_used(iris_run):
    _, printed = iris_run
    assert printed.splitlines()[2] == "MetaLearnML autopilot"
    assert "Target 0.1 reached\n" in printed
    assert "Learned order: not used (no notes from earlier runs yet" in printed


def test_the_output_sets_the_test_score_against_always_guessing_the_same_answer(iris_run):
    _, printed = iris_run
    # Ten of the 30 test rows belong to each species: F1 is 0.5 for one of them and 0 for two.
    assert "(30 rows)\nAlways guessing the same answer: 0.1667\n" in printed


def test_options_without_a_table_are_refused_and_no_options_print_the_help(tmp_path):
    lost = _main(tmp_path, "--label", "species")
    assert lost.returncode == 2
    assert lost.stdout == ""
    assert "--autopilot" in lost.stderr and len(lost.stderr.splitlines()) == 1
    alone = _main(tmp_path)
    assert alone.returncode == 0
    assert alone.stdout.startswith("usage:")
    assert "MetaLearnML: " in alone.stdout and "Thinking Machine" not in alone.stdout


def test_the_printed_predict_command_adds_a_species_to_new_rows(iris_run):
    folder, printed = iris_run
    command = shlex.split(printed.strip().splitlines()[-1].partition(": ")[2])
    assert command[:3] == ["python", str(REPO / "main.py"), "--predict"]
    (folder / command[-1]).write_text(NEW_FLOWERS)

    completed = _main(folder, *command[2:])

    assert completed.returncode == 0, completed.stderr[-2000:]
    table = pd.read_csv(io.StringIO(completed.stdout))
    given = pd.read_csv(io.StringIO(NEW_FLOWERS))
    pd.testing.assert_frame_equal(table[list(given.columns)], given)
    assert list(table.columns) == [*given.columns, "predicted_species"]
    assert table["predicted_species"].iloc[0] == "setosa"
    assert set(table["predicted_species"]) <= set(pd.read_csv(SAMPLE_CSV)["species"])


def test_predict_writes_the_same_table_into_a_file(iris_run):
    folder, _ = iris_run
    (folder / "rows.csv").write_text(NEW_FLOWERS)
    command = ("--predict", "saved_models/iris_best_pipeline", "--input", "rows.csv")

    to_file = _main(folder, *command, "--output", "out.csv")

    assert to_file.returncode == 0, to_file.stderr[-2000:]
    assert "3 predictions" in to_file.stdout
    assert (folder / "out.csv").read_text() == _main(folder, *command).stdout


@pytest.mark.parametrize(
    ("arguments", "rows", "reason"),
    [
        (("--input", "bad.csv"), NEW_FLOWERS.replace("petal_width", "width"), "petal_width"),
        (("--input", "bad.csv"), NEW_FLOWERS.replace("1.4", "short"), "'petal_length'"),
        (("--input", "bad.csv"), NEW_FLOWERS.splitlines()[0] + "\n", "no rows"),
        (
            ("--input", "bad.csv"),
            NEW_FLOWERS.replace("\n", ",\n").replace("petal_width,", "petal_width"),
            "more cells than its header",
        ),
        (("--input", "bad.csv"), "", "bad.csv"),
        (("--input", "not_there.csv"), "", "not_there.csv"),
        (("--input", "bad.csv", "--output", "no_folder/out.csv"), NEW_FLOWERS, "no_folder"),
        ((), "", "--input"),
        (("--input", "bad.csv", "--autopilot", "bad.csv"), "", "--autopilot"),
    ],
    ids=[
        "missing column",
        "text for a number",
        "no rows",
        "comma at the end",
        "empty file",
        "no file",
        "no output folder",
        "no input",
        "with autopilot",
    ],
)
def test_predict_gives_the_reason_on_one_line(iris_run, arguments, rows, reason):
    folder, _ = iris_run
    (folder / "bad.csv").write_text(rows)
    completed = _main(folder, "--predict", "saved_models/iris_best_pipeline", *arguments)
    assert completed.returncode == 2
    assert completed.stdout == ""
    last = completed.stderr.splitlines()[-1]
    assert reason in last
    assert "Traceback" not in completed.stderr


def test_predict_names_a_pipeline_folder_that_is_not_there(tmp_path):
    (tmp_path / "rows.csv").write_text(NEW_FLOWERS)
    completed = _main(tmp_path, "--predict", "nowhere", "--input", "rows.csv")
    assert completed.returncode == 2
    assert "nowhere" in completed.stderr
    assert "Traceback" not in completed.stderr


def test_predict_explains_a_damaged_pipeline_on_one_line(iris_run, tmp_path):
    folder, _ = iris_run
    pipeline = tmp_path / "damaged"
    shutil.copytree(folder / "saved_models" / "iris_best_pipeline", pipeline)
    (pipeline / "preprocessor.joblib").write_bytes(b"x")
    (tmp_path / "rows.csv").write_text(NEW_FLOWERS)
    completed = _main(tmp_path, "--predict", "damaged", "--input", "rows.csv")
    assert completed.returncode == 2
    assert completed.stdout == ""
    assert len(completed.stderr.splitlines()) == 1
    assert "damaged cannot be read" in completed.stderr


def test_input_without_predict_is_refused(tmp_path):
    completed = _main(tmp_path, "--input", "rows.csv")
    assert completed.returncode == 2
    assert "--predict" in completed.stderr


NOTES = REPO / "benchmarks" / "results" / "meta_history_v2.csv"


@pytest.fixture
def orders(tmp_path) -> tuple[str, ...]:
    """A small table that is not one of the benchmark, and the quick search on it."""
    rows = "".join(f"{i % 7},{(i * 5) % 11},{'yes' if i % 7 > 3 else 'no'}\n" for i in range(60))
    (tmp_path / "orders.csv").write_text(f"visits,items,label\n{rows}")
    return ("--autopilot", "orders.csv", "--label", "label", "--cv-folds", "2")


def test_a_first_run_can_use_the_notes_of_the_benchmark(tmp_path, orders):
    before = NOTES.read_bytes()

    completed = _main(tmp_path, *orders, "--benchmark-notes", "--max-candidates", "2")

    assert completed.returncode == 0, completed.stdout[-2000:] + completed.stderr[-2000:]
    used = "Learned order: used, from the notes on the 8 classification tables of the benchmark"
    # Behind it stands why the own notes, 4 rows so far, cannot be used the next time.
    assert used in completed.stdout
    assert "Tried: 2 of 14 candidates\n" in completed.stdout
    assert "Every recipe was tested" not in completed.stdout
    assert "already in the notes" not in completed.stdout
    (report,) = (tmp_path / "experiments" / "reports").glob("*.md")
    assert f"- {used}" in report.read_text()
    # The run writes its own notes as always, and leaves the committed ones alone.
    own = pd.read_csv(tmp_path / "experiments" / "meta_train.csv")
    assert set(own["dataset_name"]) == {"orders"}
    assert NOTES.read_bytes() == before


def test_the_output_says_when_the_order_could_not_leave_a_test_out(tmp_path, orders):
    completed = _main(tmp_path, *orders, "--benchmark-notes", "--ordering", "meta")
    assert completed.returncode == 0, completed.stdout[-2000:] + completed.stderr[-2000:]
    assert "Tried: 14 of 14 candidates\n" in completed.stdout
    assert (
        "Every recipe was tested, so the order left no test out. "
        "It can do that with --max-candidates below 14.\n"
    ) in completed.stdout


def test_a_table_with_the_name_of_a_benchmark_table_is_named(tmp_path):
    completed = _main(
        tmp_path,
        *("--autopilot", str(SAMPLE_CSV), "--label", "species", "--cv-folds", "2"),
        *("--benchmark-notes", "--max-candidates", "1"),
    )
    assert completed.returncode == 0, completed.stdout[-2000:] + completed.stderr[-2000:]
    assert "[WARN] A table named 'iris' is already in the notes" in completed.stdout


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        (("--ordering", "random"), "needs an order that uses notes"),
        (("--no-use-meta-learning",), "needs an order that uses notes"),
        (("--metric", "accuracy"), "hold no accuracy results"),
    ],
    ids=["random order", "notes switched off", "metric without notes"],
)
def test_the_notes_of_the_benchmark_are_refused_where_they_cannot_be_used(
    tmp_path, orders, options, reason
):
    completed = _main(tmp_path, *orders, "--benchmark-notes", *options)
    assert completed.returncode == 2
    assert reason in completed.stderr
    assert "Traceback" not in completed.stderr
    assert not (tmp_path / "experiments" / "results.csv").exists()


def test_the_help_says_which_of_the_benchmark_tables_a_run_uses(tmp_path):
    printed = " ".join(_main(tmp_path).stdout.split())
    assert "the 8 classification or the 7 regression tables of the benchmark" in printed
    assert "the 15 benchmark tables" not in printed


def test_a_benchmark_table_under_another_name_is_not_named(tmp_path):
    """The README says that the warning looks at the file name alone."""
    shutil.copy(SAMPLE_CSV, tmp_path / "flowers.csv")
    completed = _main(
        tmp_path,
        *("--autopilot", "flowers.csv", "--label", "species", "--cv-folds", "2"),
        *("--benchmark-notes", "--max-candidates", "1"),
    )
    assert completed.returncode == 0, completed.stdout[-2000:] + completed.stderr[-2000:]
    assert "already in the notes" not in completed.stdout
