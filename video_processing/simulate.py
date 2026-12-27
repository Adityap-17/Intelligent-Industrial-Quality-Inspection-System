"""Build a SIMULATED conveyor video from held-out test images.

Run: python -m video_processing.simulate
It checks that the pipeline works. It says nothing about real-line accuracy.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml


def make_video(images: list[tuple[str, str]], output: Path, settings: dict) -> Path:
    """images: (path, true label). Writes the video and a .truth.json file."""
    rng = np.random.default_rng(settings["seed"])
    output.parent.mkdir(parents=True, exist_ok=True)
    writer, products, index = None, [], 0

    def write(frame):
        nonlocal index
        noisy = frame.astype(np.float32) + rng.normal(0, 2, frame.shape)
        writer.write(np.clip(noisy, 0, 255).astype(np.uint8))
        index += 1

    for path, label in images:
        image = cv2.imread(path)
        if image is None:
            raise OSError(f"Could not read {path}")
        height, width = image.shape[:2]
        if writer is None:
            size = (width, height)
            writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"),
                                     settings["fps"], size)
            if not writer.isOpened():
                raise OSError(f"Could not create {output}")
        image = cv2.resize(image, size)
        border = np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]])
        empty = np.full_like(image, np.median(border))
        for _ in range(settings["gap_frames"]):
            write(empty)
        start = index
        for _ in range(settings["frames_per_product"]):
            dx, dy = rng.uniform(-0.008, 0.008, 2) * size
            shift = np.float32([[1, 0, dx], [0, 1, dy]])
            write(cv2.warpAffine(image, shift, size, borderMode=cv2.BORDER_REPLICATE))
        products.append({"start_frame": start, "end_frame": index - 1,
                         "label": label, "source": path})
    for _ in range(settings["gap_frames"]):
        write(empty)
    writer.release()
    truth = {"simulated": True, "products": products}
    output.with_suffix(".truth.json").write_text(json.dumps(truth, indent=2),
                                                 encoding="utf-8")
    return output


def main() -> None:
    settings = yaml.safe_load(Path("configs/video.yaml").read_text(encoding="utf-8"))
    sim = settings["simulation"]
    data = yaml.safe_load(Path("configs/loader.yaml").read_text(encoding="utf-8"))
    frame = pd.read_csv(data["splits_csv"])
    test = frame[frame.split == "test"]
    picks = test.groupby("label").sample(sim["products"] // 2, random_state=sim["seed"])
    picks = picks.sample(frac=1, random_state=sim["seed"])
    output = make_video(list(zip(picks.path, picks.label)),
                        Path("datasets/processed/simulated_conveyor.mp4"), sim)
    print("Saved SIMULATED video:", output)


if __name__ == "__main__":
    main()
