import numpy as np
from PIL import Image

from ml.preprocessing.dataset import assign_groups, scan, similarity, split_groups

CLASSES = ["ok_front", "def_front"]
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


def make_dataset(root):
    """Synthetic noise images, used only to test the code."""
    rng = np.random.default_rng(0)
    for label in CLASSES:
        folder = root / "nested" / label
        folder.mkdir(parents=True)
        for i in range(20):
            pixels = rng.integers(0, 256, (8, 8), dtype=np.uint8)
            Image.fromarray(pixels).resize((64, 64), Image.Resampling.BICUBIC).save(folder / f"{i}.png")
    ok = root / "nested" / "ok_front"
    with Image.open(ok / "0.png") as image:
        image.save(ok / "copy.png")
        image.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(ok / "flipped.png")
    (ok / "broken.png").write_bytes(b"not an image")


def test_scan_duplicates_and_split(tmp_path):
    make_dataset(tmp_path)
    frame = scan(tmp_path, CLASSES)
    assert (~frame.valid).sum() == 1
    frame = frame[frame.valid].reset_index(drop=True)
    assert len(frame) == 42

    distance, correlation = similarity(frame.path.tolist())
    frame["group"] = assign_groups(frame, distance, correlation, 20, 0.98)
    names = frame.path.str.split("/").str[-2:].str.join("/")
    trio = frame[names.isin(["ok_front/0.png", "ok_front/copy.png", "ok_front/flipped.png"])]
    assert trio.group.nunique() == 1
    assert frame.group.nunique() == 40

    frame["split"] = split_groups(frame, RATIOS, seed=42)
    assert set(frame.split) == set(RATIOS)
    assert (frame.groupby("group").split.nunique() == 1).all()
    assert frame.split.equals(split_groups(frame, RATIOS, seed=42))


def test_identical_images_with_two_labels_are_excluded(tmp_path):
    make_dataset(tmp_path)
    source = tmp_path / "nested" / "ok_front" / "1.png"
    (tmp_path / "nested" / "def_front" / "conflict.png").write_bytes(source.read_bytes())
    frame = scan(tmp_path, CLASSES)
    frame = frame[frame.valid].reset_index(drop=True)
    distance, correlation = similarity(frame.path.tolist())
    frame["group"] = assign_groups(frame, distance, correlation, 20, 0.98)
    frame["split"] = split_groups(frame, RATIOS, seed=42)
    assert (frame.split == "excluded").sum() == 2
