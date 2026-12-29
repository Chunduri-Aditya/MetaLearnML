from __future__ import annotations

from pathlib import Path

import pytest
import torch

from engine.search import generate_candidate_universe
from models.model_zoo import MODEL_REGISTRY, build_model, validate_model_registry


def test_registry_has_stable_required_fields():
    snapshot = validate_model_registry()
    assert len(snapshot) == len(MODEL_REGISTRY)
    assert {identity for identity, _, _ in snapshot} == set(MODEL_REGISTRY)


@pytest.mark.parametrize("identity", ["rf", "gb", "logreg", "svm_clf"])
def test_classification_registry_models_build_and_forward(identity):
    model = build_model(identity, 3, 2)
    if MODEL_REGISTRY[identity]["backend"] == "sklearn":
        features = torch.tensor([[0.0, 1.0, 2.0], [1.0, 0.0, 3.0], [2.0, 1.0, 0.0]])
        target = torch.tensor([0, 1, 1])
        model.fit(features, target)
        assert model(features).shape == (3, 2)


@pytest.mark.parametrize("identity", ["linreg", "ridge", "lasso", "rf_reg", "gb_reg", "svm_reg"])
def test_regression_registry_models_build_and_forward(identity):
    model = build_model(identity, 2, 1)
    features = torch.tensor([[0.0, 1.0], [1.0, 0.0], [2.0, 1.0], [3.0, 2.0]])
    target = torch.tensor([0.0, 1.0, 2.0, 3.0])
    model.fit(features, target)
    assert model(features).shape == (4, 1)


def test_the_candidates_are_the_same_from_any_folder(tmp_path, monkeypatch):
    def candidate_ids(folder):
        monkeypatch.chdir(folder)
        meta = {"n_samples": 150, "n_features": 4, "n_numeric": 4, "n_categorical": 0}
        return [
            candidate.candidate_id
            for candidate in generate_candidate_universe(meta, "classification")
        ]

    assert candidate_ids(tmp_path) == candidate_ids(Path(__file__).resolve().parents[2])


def test_unknown_registry_model_fails():
    with pytest.raises(ValueError, match="Unknown"):
        build_model("does-not-exist", 2, 2)
