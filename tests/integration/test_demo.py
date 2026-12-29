"""The demo that the README points to runs offline and uses the learned order."""

from __future__ import annotations

import re
import sys

import pandas as pd
import pytest

from engine.search import generate_candidate_universe
from scripts import demo

pytestmark = pytest.mark.integration


WINE = next(table for table in demo.TABLES if table[0] == "wine")


@pytest.fixture
def quick_demo(tmp_path, monkeypatch):
    """Run the demo on one table. Connections that other tests made do not count."""
    monkeypatch.setattr(demo.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(demo, "contacted", set())
    monkeypatch.setattr(demo, "checks", [])

    def run(table) -> int:
        monkeypatch.setattr(demo, "TABLES", [table])
        return demo.main()

    return run


def test_demo_ranks_a_new_table_and_uses_the_saved_pipeline(tmp_path, quick_demo, capsys):
    assert quick_demo(WINE) == 0
    output = capsys.readouterr().out
    assert "take about a minute together" in output
    assert "On a busy computer" in output
    assert "Recipes tested: 14 in " in output
    assert " s, 0 failed" in output
    assert output.count("Tries to reach") == 2
    assert output.count("  predicted class_") == 3
    assert list(tmp_path.glob("metalearnml_demo_*/wine_pipeline/manifest.json"))
    assert re.search(
        r"^Average order, 7 of 14 recipes .* good enough +\d+, the best +\d+$", output, re.M
    )
    assert re.search(r"^wine +\d+ / \d+\.\d +\d+ / \d+\.\d +\d+ / \d+$", output, re.M)
    assert output.count("  [ok] ") == 3
    assert "NOT OK" not in output
    assert output.splitlines()[-1] == "DEMO OK"


def test_demo_fails_when_a_table_is_in_the_stored_history(quick_demo, capsys):
    assert quick_demo(("iris", *WINE[1:])) == 1
    output = capsys.readouterr().out
    assert output.count("  [NOT OK] ") == 1
    assert output.splitlines()[-1] == "DEMO FAILED"


def test_demo_notes_every_connection(monkeypatch):
    monkeypatch.setattr(demo, "contacted", set())
    # Raises the event of a connection without making one.
    sys.audit("socket.connect", None, ("host.example", 80))
    assert demo.contacted == {"('host.example', 80)"}


def _notes(scores: dict[str, list[float]]) -> pd.DataFrame:
    """Two stored folds for each model on each table, all with the same cleaning."""
    parts = dict.fromkeys(demo.RECIPE[1:], "none") | {
        "numeric_scaler": "standard",
        "numeric_imputer": "median",
    }
    return pd.DataFrame(
        {
            "dataset_id": f"table {table}",
            "outer_split_seed": 13,
            "task_type": "classification",
            "model_identity": model,
            "metric_objective_value": value + step,
            **parts,
        }
        for model, values in scores.items()
        for table, value in enumerate(values)
        for step in (-0.01, 0.01)
    )


def test_the_average_order_starts_with_the_best_on_average_and_ends_with_the_unknown(
    numeric_strategy,
):
    candidates = generate_candidate_universe(
        {"n_numeric": 2, "n_categorical": 0}, "classification", strategies=[numeric_strategy]
    )
    # rf is best on one table and near the best on the other. The scales of the tables differ.
    notes = _notes(
        {"rf": [0.9, 0.58], "gb": [0.5, 0.6], "svm_clf": [0.7, 0.5], "logreg": [0.6, 0.55]}
    )

    known, order = demo.average_order(candidates, notes)

    assert known == 4
    assert [candidate.model_identity for candidate in order[:4]] == [
        "rf",
        "gb",
        "logreg",
        "svm_clf",
    ]
    unknown = [candidate.candidate_id for candidate in order[4:]]
    assert len(unknown) == 3 and unknown == sorted(unknown)
