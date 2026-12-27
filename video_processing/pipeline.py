"""Frame-by-frame video inspection with a single-image model.

No temporal model and no tracker. One product is a run of frames with a part in
view, so it assumes one part at a time with empty background between parts.

Run: python -m video_processing.pipeline VIDEO --model-dir models/efficientnet_b0
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

from ml.inference.decision import InspectionEngine, load_rules
from ml.inference.predict import ModelNotReady


def aggregate(statuses: list[str], settings: dict) -> tuple[str, str]:
    """Combine frame results. Accepting requires every frame to be accepted."""
    if len(statuses) < settings["min_frames"]:
        return "manual_review", "too few frames"
    defective = statuses.count("defective") / len(statuses)
    if defective >= settings["defective_fraction"]:
        return "defective", f"{defective:.0%} of frames defective"
    if all(s == "accepted" for s in statuses):
        return "accepted", "all frames accepted"
    return "manual_review", "frames disagree or are uncertain"


def inspect_video(video, engine, settings: dict, output: Path) -> dict:
    video, output = Path(video), Path(output)
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise OSError(f"Could not open video: {video}")
    folder = output / "frames"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("frame_*.png"):
        old.unlink()

    rows, index, product, present = [], 0, 0, False
    while True:
        ok, image = capture.read()
        if not ok:
            break
        if index % settings["frame_interval"] == 0:
            visible = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).std() >= settings["min_contrast"]
            if visible:
                if not present:
                    product += 1
                path = folder / f"frame_{index:06d}.png"
                if not cv2.imwrite(str(path), image):
                    raise OSError(f"Could not save {path}")
                result = engine.inspect(path)
                rows.append({"product": product, "frame": index, **result})
            present = visible
        index += 1
    capture.release()
    if index == 0:
        raise OSError(f"No frames could be read from {video}")

    products = []
    for number in range(1, product + 1):
        part = [r for r in rows if r["product"] == number]
        status, reason = aggregate([r["status"] for r in part], settings)
        products.append({
            "product": number, "status": status, "reason": reason,
            "first_frame": part[0]["frame"], "last_frame": part[-1]["frame"],
            "frames_inspected": len(part),
            "mean_defect_probability":
                sum(r["defect_probability"] for r in part) / len(part),
        })

    summary = {
        "video": video.name, "total_frames": index, "frames_inspected": len(rows),
        "products": len(products),
        "outcomes": dict(Counter(p["status"] for p in products)),
        "model_version": rows[0]["model_version"] if rows else None,
        "simulated": False,
    }
    truth_file = video.with_suffix(".truth.json")
    if truth_file.is_file():
        truth = json.loads(truth_file.read_text(encoding="utf-8"))
        summary["simulated"] = truth["simulated"]
        comparison = Counter()
        matched = set()
        for actual in truth["products"]:
            hits = [p for p in products if p["first_frame"] <= actual["end_frame"]
                    and p["last_frame"] >= actual["start_frame"]]
            matched.update(p["product"] for p in hits)
            status = hits[0]["status"] if len(hits) == 1 else "segmentation_error"
            comparison[f"{actual['label']} -> {status}"] += 1
        summary["expected_products"] = len(truth["products"])
        summary["unmatched_detections"] = len(products) - len(matched)
        summary["against_truth"] = dict(sorted(comparison.items()))

    pd.DataFrame(rows).to_csv(output / "frames.csv", index=False)
    pd.DataFrame(products).to_csv(output / "products.csv", index=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if products:
        save_gallery(folder, products, summary["simulated"], output / "gallery.png")
    return summary


def save_gallery(folder: Path, products: list, simulated: bool, path: Path) -> None:
    """The middle of each product's run, with its result."""
    shown = products[:24]
    columns = min(4, len(shown))
    lines = (len(shown) + columns - 1) // columns
    fig, axes = plt.subplots(lines, columns, figsize=(3 * columns, 3.2 * lines),
                             squeeze=False)
    saved = sorted(folder.glob("frame_*.png"))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, item in zip(axes.ravel(), shown):
        run = [f for f in saved
               if item["first_frame"] <= int(f.stem.split("_")[1]) <= item["last_frame"]]
        ax.imshow(cv2.imread(str(run[len(run) // 2]), cv2.IMREAD_GRAYSCALE), cmap="gray")
        ax.set_title(f"Product {item['product']}: {item['status']}", fontsize=9)
    fig.suptitle("SIMULATED video" if simulated else "Video inspection")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("--model-dir", required=True)
    args = parser.parse_args()
    settings = yaml.safe_load(Path("configs/video.yaml").read_text(encoding="utf-8"))
    output = Path("reports/video") / Path(args.video).stem
    try:
        engine = InspectionEngine(args.model_dir, load_rules())
        summary = inspect_video(args.video, engine, settings, output)
    except ModelNotReady as error:
        sys.exit(f"Model not ready: {error}")
    except OSError as error:
        sys.exit(str(error))
    print(json.dumps(summary, indent=2))
    print("Saved to", output)


if __name__ == "__main__":
    main()
