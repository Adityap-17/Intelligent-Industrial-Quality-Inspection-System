import json

import pytest
import torch

from ml.classification.models import build_model
from ml.classification.train import train
from ml.evaluation.metrics import compute_metrics
from ml.inference.predict import Classifier, ModelNotReady
from tests.test_loader import make_csv


@pytest.mark.parametrize("name", ["cnn", "resnet18"])
def test_model_output_shape(name):
    assert build_model(name)(torch.randn(2, 3, 64, 64)).shape == (2, 2)


def test_metrics_count_missed_defects():
    result = compute_metrics([1, 1, 0, 0], [0.9, 0.2, 0.8, 0.1])
    assert (result["missed_defects"], result["false_alarms"]) == (1, 1)
    assert result["recall"] == 0.5


@pytest.mark.parametrize("name", ["cnn", "resnet18"])
def test_train_then_predict(tmp_path, monkeypatch, name):
    monkeypatch.chdir(tmp_path)
    data = {"splits_csv": make_csv(tmp_path), "image_size": 64,
            "batch_size": 4, "num_workers": 0}
    settings = {"epochs": 2, "lr": 1e-3, "head_lr": 1e-3,
                "freeze_epochs": 1, "patience": 2}
    config = {"seed": 1, "output_dir": str(tmp_path / "models"),
              "tracking_uri": "sqlite:///mlflow.db", "experiment": "test",
              "weight_decay": 0.0, "models": {name: settings}}
    folder = train(name, config, data, pretrained=False, device="cpu")
    for file in ["best.pt", "metadata.json", "confusion_matrix.png", "errors.csv"]:
        assert (folder / file).is_file()
    info = json.loads((folder / "metadata.json").read_text())
    assert info["model"] == name
    result = Classifier(folder, device="cpu").predict(tmp_path / "0.png")
    assert 0.0 <= result["defect_probability"] <= 1.0
    assert result["prediction"] in {"ok", "defective"}


def test_missing_model_is_reported(tmp_path):
    with pytest.raises(ModelNotReady):
        Classifier(tmp_path)
