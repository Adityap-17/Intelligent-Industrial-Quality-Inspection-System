"""Run: python -m ml.evaluation.calibrate --model-dir models/resnet18"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from ml.inference.decision import decide, load_rules
from ml.inference.familiarity import build_reference, similarity_to_reference
from ml.inference.predict import Classifier
from ml.preprocessing.loader import CLASSES, to_model_input


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Temperature in [1, 5]: may soften confidence, never sharpens it."""
    grid = np.linspace(1.0, 5.0, 401)
    losses = [torch.nn.functional.cross_entropy(logits / t, labels).item() for t in grid]
    return float(grid[int(np.argmin(losses))])


@torch.inference_mode()
def calibrate(model_dir, splits_csv: str, rules: dict, device: str | None = None) -> dict:
    folder = Path(model_dir)
    classifier = Classifier(folder, device)
    frame = pd.read_csv(splits_csv)
    train, val = frame[frame.split == "train"], frame[frame.split == "val"]

    logits = torch.cat([classifier.model(to_model_input(
        p, classifier.transform).unsqueeze(0).to(classifier.device)).cpu()
        for p in val.path])
    labels = torch.tensor([CLASSES.index(x) for x in val.label])
    temperature = fit_temperature(logits, labels)
    probabilities = (logits / temperature).softmax(1)[:, 1].tolist()

    reference = build_reference(train.path)
    similarities = [similarity_to_reference(p, reference) for p in val.path]
    minimum = min(similarities) - rules["similarity_margin"]

    outcomes = Counter()
    for label, probability, similarity in zip(val.label, probabilities, similarities):
        status, _ = decide(probability, similarity, minimum, rules)
        outcomes[f"{label} -> {status}"] += 1

    result = {"temperature": temperature, "minimum_similarity": minimum,
              "validation_outcomes": dict(sorted(outcomes.items()))}
    np.savez_compressed(folder / "reference.npz", thumbnails=reference)
    (folder / "calibration.json").write_text(json.dumps(result, indent=2),
                                             encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    args = parser.parse_args()
    data = yaml.safe_load(Path("configs/loader.yaml").read_text(encoding="utf-8"))
    print(json.dumps(calibrate(args.model_dir, data["splits_csv"], load_rules()),
                     indent=2))


if __name__ == "__main__":
    main()
