"""Run: python -m scripts.analyze_dataset [--config configs/data.yaml]"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image

from ml.preprocessing.dataset import (EXTENSIONS, assign_groups, scan,
                                      similarity, split_groups)


def show(ax, path, title):
    with Image.open(path) as image:
        ax.imshow(image.convert("L"), cmap="gray")
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--reports", default="reports")
    parser.add_argument("--metadata", default="datasets/metadata")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    reports, metadata = Path(args.reports), Path(args.metadata)
    reports.mkdir(parents=True, exist_ok=True)
    metadata.mkdir(parents=True, exist_ok=True)
    classes = config["classes"]

    raw = Path(config["raw_root"])
    inventory = pd.Series(
        [p.parent.relative_to(raw).as_posix() for p in raw.rglob("*")
         if p.suffix.lower() in EXTENSIONS], dtype=str).value_counts().sort_index()

    frame = scan(Path(config["source_dir"]), classes)
    if frame.empty:
        sys.exit(f"No images found under {config['source_dir']}")
    invalid = frame[~frame.valid]
    frame = frame[frame.valid].reset_index(drop=True)
    missing = set(classes) - set(frame.label)
    if missing:
        sys.exit(f"No readable images for: {', '.join(sorted(missing))}")

    print(f"Comparing {len(frame)} images for duplicates...")
    distance, correlation = similarity(frame.path.tolist())
    rule = config["near_duplicate"]
    frame["group"] = assign_groups(frame, distance, correlation,
                                   rule["max_phash_distance"], rule["min_correlation"])
    frame["split"] = split_groups(frame, config["split"], config["seed"])
    frame.to_csv(metadata / "splits.csv", index=False)

    table = pd.crosstab(frame.split, frame.label, margins=True)
    group_sizes = frame.group.value_counts()
    lines = [
        "# Dataset report", "",
        "## Images per folder", *[f"- {k}: {v}" for k, v in inventory.items()], "",
        "## Source set",
        f"- Valid images: {len(frame)}",
        f"- Corrupted images: {len(invalid)}",
        *[f"  - {p}" for p in invalid.path],
        f"- Sizes: {sorted({(int(w), int(h)) for w, h in zip(frame.width, frame.height)})}",
        f"- Colour modes: {frame['mode'].value_counts().to_dict()}",
        f"- Images in duplicate groups: {int(group_sizes[group_sizes > 1].sum())}",
        f"- Largest group: {int(group_sizes.max())}",
        f"- Excluded (same pixels, different labels): {int((frame.split == 'excluded').sum())}",
        "", "## Split", "```", table.to_string(), "```",
    ]
    (reports / "dataset_report.md").write_text("\n".join(lines), encoding="utf-8")

    counts = frame.label.value_counts()
    plt.figure(figsize=(5, 3))
    plt.bar(counts.index, counts.values)
    plt.ylabel("Images")
    plt.tight_layout()
    plt.savefig(reports / "class_distribution.png", dpi=120)
    plt.close()

    plt.figure(figsize=(6, 3))
    for label in classes:
        plt.hist(frame[frame.label == label]["mean"], bins=40, alpha=0.6, label=label)
    plt.xlabel("Mean pixel intensity per image")
    plt.legend()
    plt.tight_layout()
    plt.savefig(reports / "intensity_histogram.png", dpi=120)
    plt.close()

    fig, axes = plt.subplots(len(classes), 5, figsize=(12, 5), squeeze=False)
    for row, label in zip(axes, classes):
        subset = frame[frame.label == label]
        picks = subset.sample(min(5, len(subset)), random_state=config["seed"]).path
        for ax in row:
            ax.axis("off")
        for ax, path in zip(row, picks):
            show(ax, path, label)
    fig.tight_layout()
    fig.savefig(reports / "sample_images.png", dpi=110)
    plt.close(fig)

    rows, cols = np.triu_indices(len(frame), k=1)
    top = np.argsort(correlation[rows, cols])[::-1][:8]
    fig, axes = plt.subplots(len(top), 2, figsize=(6, 3 * len(top)), squeeze=False)
    for pair, k in zip(axes, top):
        i, j = rows[k], cols[k]
        note = f"corr {correlation[i, j]:.3f}, dist {int(distance[i, j])}"
        for ax, index in zip(pair, (i, j)):
            show(ax, frame.path[index], f"{frame.label[index]} | {note}")
    fig.tight_layout()
    fig.savefig(reports / "review_pairs.png", dpi=90)
    plt.close(fig)

    print("\n".join(lines))


if __name__ == "__main__":
    main()
