"""Grad-CAM: regions that influenced a prediction. NOT a defect segmentation.

Run: python -m ml.evaluation.gradcam --model-dir models/resnet18 [IMAGE ...]
Without images it shows the validation errors plus a few correct examples.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

from ml.classification.models import cam_layer
from ml.inference.predict import Classifier
from ml.preprocessing.loader import to_model_input


def grad_cam(classifier: Classifier, path) -> tuple[np.ndarray, int, float]:
    """Return (heatmap in [0, 1], predicted class, raw probability)."""
    image = to_model_input(path, classifier.transform).unsqueeze(0)
    image = image.to(classifier.device).requires_grad_(True)
    saved = {}
    layer = cam_layer(classifier.info["model"], classifier.model)
    hook = layer.register_forward_hook(lambda m, i, o: saved.update(maps=o))
    try:
        with torch.enable_grad():
            logits = classifier.model(image)
            index = int(logits.argmax(1))
            gradients = torch.autograd.grad(logits[0, index], saved["maps"])[0]
    finally:
        hook.remove()
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * saved["maps"]).sum(1, keepdim=True))
    cam = torch.nn.functional.interpolate(cam, image.shape[-2:], mode="bilinear")
    cam = cam[0, 0].detach().cpu().numpy()
    cam = (cam - cam.min()) / (np.ptp(cam) + 1e-8)
    return cam, index, float(logits.detach().softmax(1)[0, index])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("images", nargs="*")
    args = parser.parse_args()
    classifier = Classifier(args.model_dir)
    paths = args.images
    if not paths:
        data = yaml.safe_load(Path("configs/loader.yaml").read_text(encoding="utf-8"))
        frame = pd.read_csv(data["splits_csv"])
        errors = pd.read_csv(Path(args.model_dir) / "errors.csv").path.tolist()[:4]
        correct = frame[(frame.split == "val") & ~frame.path.isin(errors)]
        picks = correct.groupby("label").sample(3, random_state=1).path.tolist()
        paths = errors + picks

    fig, axes = plt.subplots(len(paths), 3, figsize=(9, 3 * len(paths)), squeeze=False)
    size = classifier.info["image_size"]
    for row, path in zip(axes, paths):
        heatmap, index, probability = grad_cam(classifier, path)
        with Image.open(path) as source:
            gray = np.asarray(source.convert("L").resize((size, size)))
        row[0].imshow(gray, cmap="gray")
        row[0].set_title(f"{Path(path).parent.name} / {Path(path).name}", fontsize=8)
        row[1].imshow(heatmap, cmap="jet")
        row[1].set_title("Grad-CAM (influence, not a mask)", fontsize=8)
        row[2].imshow(gray, cmap="gray")
        row[2].imshow(heatmap, cmap="jet", alpha=0.4)
        label = "defective" if index == 1 else "ok"
        row[2].set_title(f"predicted {label} ({probability:.3f})", fontsize=8)
        for ax in row:
            ax.axis("off")
    output = Path(args.model_dir) / "gradcam.png"
    fig.tight_layout()
    fig.savefig(output, dpi=100)
    print("Saved", output)


if __name__ == "__main__":
    main()
