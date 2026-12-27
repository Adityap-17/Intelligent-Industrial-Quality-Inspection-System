import numpy as np
import pytest
from PIL import Image, ImageDraw

from ml.classification.train import train
from ml.evaluation.calibrate import calibrate
from ml.evaluation.compare import main as compare
from ml.evaluation.final_test import evaluate, wilson_upper
from ml.evaluation.gradcam import grad_cam
from ml.inference.decision import InspectionEngine, decide
from ml.inference.familiarity import build_reference, similarity_to_reference
from ml.inference.predict import Classifier
from tests.test_loader import make_csv

RULES = {"accept_below": 0.05, "defective_above": 0.95, "similarity_margin": 0.05}


@pytest.mark.parametrize("probability, similarity, expected", [
    (0.01, 0.9, "accepted"), (0.99, 0.9, "defective"),
    (0.50, 0.9, "manual_review"), (0.01, 0.1, "manual_review"),
    (0.99, 0.1, "manual_review")])
def test_decision_rules(probability, similarity, expected):
    assert decide(probability, similarity, 0.5, RULES)[0] == expected


def test_unrelated_image_is_unfamiliar(tmp_path):
    ring = Image.new("L", (128, 128), 180)
    ImageDraw.Draw(ring).ellipse((14, 20, 100, 106), outline=40, width=18)
    ring.save(tmp_path / "ring.png")
    ring.rotate(90).save(tmp_path / "turned.png")
    noise = np.random.default_rng(0).integers(0, 256, (128, 128), dtype=np.uint8)
    Image.fromarray(noise).save(tmp_path / "noise.png")
    reference = build_reference([tmp_path / "ring.png"])
    assert similarity_to_reference(tmp_path / "turned.png", reference) > 0.95
    assert similarity_to_reference(tmp_path / "noise.png", reference) < 0.3


@pytest.mark.parametrize("name", ["cnn", "resnet18", "efficientnet_b0"])
def test_full_phase3_flow(tmp_path, monkeypatch, name):
    monkeypatch.chdir(tmp_path)
    csv = make_csv(tmp_path)
    # give the synthetic data a test split
    text = (tmp_path / "splits.csv").read_text().splitlines()
    text += [line.replace(",val", ",test") for line in text if line.endswith(",val")]
    (tmp_path / "splits.csv").write_text("\n".join(text) + "\n")
    data = {"splits_csv": csv, "image_size": 64, "batch_size": 4, "num_workers": 0}
    config = {"seed": 1, "output_dir": str(tmp_path / "models"),
              "tracking_uri": "sqlite:///mlflow.db", "experiment": "test",
              "weight_decay": 0.0,
              "models": {name: {"epochs": 2, "lr": 1e-3, "head_lr": 1e-3,
                                "freeze_epochs": 1, "patience": 2}}}
    folder = train(name, config, data, pretrained=False, device="cpu")
    result = calibrate(folder, csv, RULES, device="cpu")
    assert 1.0 <= result["temperature"] <= 5.0

    heatmap, _, _ = grad_cam(Classifier(folder, "cpu"), tmp_path / "0.png")
    assert heatmap.shape == (64, 64) and 0 <= heatmap.min() and heatmap.max() <= 1
    inspection = InspectionEngine(folder, RULES, "cpu").inspect(tmp_path / "0.png")
    assert inspection["status"] in {"accepted", "defective", "manual_review"}

    report = evaluate(folder, csv, RULES, device="cpu")
    assert report["test_images"] == 4
    with pytest.raises(FileExistsError):
        evaluate(folder, csv, RULES, device="cpu")
    assert name in compare(str(tmp_path / "models"))


def test_wilson_upper_bound():
    assert wilson_upper(1, 117) == pytest.approx(0.047, abs=0.002)
