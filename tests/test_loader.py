import numpy as np
import pandas as pd
import torch
from PIL import Image

from ml.preprocessing.loader import CastingDataset, build_loader, build_transform


def make_csv(tmp_path):
    """Synthetic images, used only to test the code."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(12):
        path = tmp_path / f"{i}.png"
        Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)).save(path)
        rows.append({"path": path.as_posix(), "label": ["ok_front", "def_front"][i % 2],
                     "split": "train" if i < 8 else "val"})
    pd.DataFrame(rows).to_csv(tmp_path / "splits.csv", index=False)
    return str(tmp_path / "splits.csv")


def test_batch_shape_labels_and_standardisation(tmp_path):
    config = {"splits_csv": make_csv(tmp_path), "image_size": 32,
              "batch_size": 4, "num_workers": 0}
    images, labels = next(iter(build_loader(config, "train")))
    assert images.shape == (4, 3, 32, 32)
    assert set(labels.tolist()) <= {0, 1}
    assert torch.allclose(images.mean(dim=(1, 2, 3)), torch.zeros(4), atol=1e-5)


def test_validation_has_no_random_augmentation(tmp_path):
    dataset = CastingDataset(make_csv(tmp_path), "val", image_size=32)
    assert torch.equal(dataset[0][0], dataset[0][0])


def test_brightness_shift_is_removed():
    pixels = np.random.default_rng(1).integers(40, 180, (64, 64), dtype=np.uint8)
    transform = build_transform(32, train=False)
    dark = transform(Image.fromarray(pixels))
    bright = transform(Image.fromarray(pixels + 30))
    assert torch.allclose(dark, bright, atol=1e-4)
