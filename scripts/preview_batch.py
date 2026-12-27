"""Run: python -m scripts.preview_batch"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from ml.preprocessing.loader import CLASSES, build_loader


def brightness_baseline(frame: pd.DataFrame) -> float:
    """Balanced accuracy on val using only mean brightness (threshold from train)."""
    train, val = frame[frame.split == "train"], frame[frame.split == "val"]

    def score(part, threshold):
        predicted = np.where(part["mean"] < threshold, "def_front", "ok_front")
        return np.mean([(predicted[part.label == c] == c).mean() for c in CLASSES])

    best = max(np.unique(train["mean"]), key=lambda t: score(train, t))
    return float(score(val, best))


def main() -> None:
    config = yaml.safe_load(Path("configs/loader.yaml").read_text(encoding="utf-8"))
    images, labels = next(iter(build_loader(config, "train")))
    print("Batch shape:", tuple(images.shape))
    print("Defective in batch:", int(labels.sum()), "of", len(labels))
    value = brightness_baseline(pd.read_csv(config["splits_csv"]))
    print(f"Brightness-only balanced accuracy on val: {value:.3f}")

    fig, axes = plt.subplots(2, 4, figsize=(10, 5))
    for ax, image, label in zip(axes.ravel(), images, labels):
        ax.imshow(image[0].numpy(), cmap="gray")
        ax.set_title(CLASSES[int(label)], fontsize=8)
        ax.axis("off")
    output = Path("datasets/processed/augmented_batch.png")
    fig.tight_layout()
    fig.savefig(output, dpi=110)
    print("Saved", output)


if __name__ == "__main__":
    main()
