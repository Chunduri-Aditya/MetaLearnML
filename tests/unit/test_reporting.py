from __future__ import annotations

import json
from datetime import UTC, datetime

from engine.report_generator import (
    generate_json_report,
    generate_markdown_report,
    generate_report,
    generate_text_report,
)

RUN = {
    "target_name": "species",
    "test_rows": 20,
    "candidates_tried": 9,
    "candidates_total": 14,
    "naive_score": 0.1667,
    "learned_order_used": False,
    "learned_order_reason": "no notes from earlier runs yet",
    "target_metric": 0.7,
    "target_reached": True,
    "failure_reasons": ["3 folds: Input\ncontains infinity"],
    "predict_command": "python main.py --predict saved_models/x --input new_rows.csv",
}


def _payload(run=None):
    return generate_json_report(
        "fixture",
        "classification",
        {
            "candidate_id": "abc",
            "model_name": "rf",
            "preprocessing_name": "standard",
            "metric_name": "f1_macro",
            "selection_cv_mean": 0.8,
            "selection_cv_std": 0.02,
            "test_score": 0.75,
            "generalization_gap": 0.05,
        },
        [
            {
                "model_name": "rf",
                "preprocessing_name": "standard",
                "selection_cv_mean": 0.8,
                "selection_cv_std": 0.02,
                "status": "success",
            }
        ],
        {"n_samples": 80, "n_features": 4, "missing_value_fraction": 0.1},
        1.2,
        generated_at=datetime(2026, 1, 1, tzinfo=UTC),
        run=run,
    )


def test_the_report_explains_the_run():
    payload = _payload(RUN)
    assert payload["run"] == RUN
    markdown = generate_markdown_report(payload)
    for line in (
        "- Untouched test score: 0.75\n- Always guessing the same answer: 0.1667\n",
        "- Target column: species\n",
        "- Test rows: 20\n",
        "- Candidates tried: 9 of 14\n",
        "- Learned order: not used (no notes from earlier runs yet)\n",
        "- Target score 0.7: reached\n",
        "- Failures: 3 folds: Input contains infinity\n",
        "- Predict new rows: `python main.py --predict saved_models/x --input new_rows.csv`\n",
    ):
        assert line in markdown


def test_the_report_leaves_out_what_the_run_did_not_have():
    quiet = {**RUN, "target_metric": None, "failure_reasons": [], "learned_order_used": True}
    quiet |= {"learned_order_reason": None, "naive_score": None, "predict_command": None}
    markdown = generate_markdown_report(_payload(quiet))
    assert "- Learned order: used, from earlier runs\n" in markdown
    for absent in ("Always guessing", "Target score", "Failures", "Predict new rows"):
        assert absent not in markdown
    assert "Target column" not in generate_markdown_report(_payload())


def test_the_report_leaves_the_label_encoder_out():
    payload = generate_json_report(
        "fixture", "classification", {}, [], {"n_samples": 80, "label_encoder": object()}, 1.0
    )
    assert payload["dataset_meta"] == {"n_samples": 80}


def test_reports_distinguish_cv_and_untouched_test(tmp_path):
    payload = _payload()
    markdown = generate_markdown_report(payload)
    text = generate_text_report(payload)
    assert "Selection CV mean" in markdown
    assert "Untouched test score" in markdown
    assert "Untouched test" in text
    paths = generate_report(
        "fixture",
        "classification",
        {
            "candidate_id": "abc",
            "model_name": "rf",
            "preprocessing_name": "standard",
            "selection_cv_mean": 0.8,
            "test_score": 0.75,
        },
        [],
        {"n_samples": 80},
        1.0,
        str(tmp_path),
    )
    saved = json.loads(open(paths["json"]).read())
    assert saved["report_schema_version"] == 2
    assert saved["final_test"]["test_score"] == 0.75
