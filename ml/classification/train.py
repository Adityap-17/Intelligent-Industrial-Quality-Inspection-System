"""Run: python -m ml.classification.train --model resnet18

Uses only the train and val splits. The test split is not touched here.
"""
import argparse
import hashlib
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn

from ml.classification.models import build_model, head
from ml.evaluation.metrics import compute_metrics, save_reports
from ml.preprocessing.loader import CLASSES, build_loader


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, loss_fn, device, optimizer=None, scaler=None,
              frozen=False):
    """One pass over the data. Trains if an optimizer is given."""
    training = optimizer is not None
    model.train(training and not frozen)  # frozen backbone keeps BatchNorm fixed
    total, labels_all, probabilities = 0.0, [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        with torch.set_grad_enabled(training):
            with torch.amp.autocast(device, enabled=device == "cuda"):
                logits = model(images)
                loss = loss_fn(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        total += loss.item() * len(labels)
        labels_all += labels.tolist()
        probabilities += logits.detach().float().softmax(1)[:, 1].tolist()
    return total / len(labels_all), labels_all, probabilities


@torch.no_grad()
def latency_ms(model, image_size: int, device: str) -> float:
    """Median time for one image, after warm-up (model only, no file loading)."""
    model.eval()
    image = torch.randn(1, 3, image_size, image_size, device=device)
    times = []
    for i in range(30):
        start = time.perf_counter()
        model(image)
        if device == "cuda":
            torch.cuda.synchronize()
        if i >= 10:
            times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


def train(name: str, config: dict, data: dict, pretrained: bool = True,
          device: str | None = None, image_size: int | None = None) -> Path:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    settings = config["models"][name]
    pretrained = pretrained and name != "cnn"
    seed_everything(config["seed"])
    run_name = name
    if image_size and image_size != data["image_size"]:
        data, run_name = {**data, "image_size": image_size}, f"{name}_{image_size}"
    loaders = {split: build_loader(data, split) for split in ["train", "val"]}
    model = build_model(name, pretrained).to(device)

    counts = np.bincount(loaders["train"].dataset.labels, minlength=2)
    weights = torch.tensor(counts.sum() / (2 * counts), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights.to(device))
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    freeze = settings["freeze_epochs"] if name != "cnn" else 0

    def make_optimizer(parameters, lr):
        return torch.optim.AdamW(parameters, lr=lr,
                                 weight_decay=config["weight_decay"])

    if freeze:
        for parameter in model.parameters():
            parameter.requires_grad = False
        head(name, model).requires_grad_(True)
        optimizer = make_optimizer(head(name, model).parameters(), settings["head_lr"])
    else:
        optimizer = make_optimizer(model.parameters(), settings["lr"])

    folder = Path(config["output_dir"]) / run_name
    folder.mkdir(parents=True, exist_ok=True)
    history, best, best_row, best_probs, waited = [], None, None, None, 0

    mlflow.set_tracking_uri(config["tracking_uri"])
    mlflow.set_experiment(config["experiment"])
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({**settings, "model": name, "pretrained": pretrained,
                           "seed": config["seed"], "batch_size": data["batch_size"],
                           "image_size": data["image_size"], "device": device})
        for epoch in range(1, settings["epochs"] + 1):
            if freeze and epoch == freeze + 1:
                model.requires_grad_(True)
                optimizer = make_optimizer(model.parameters(), settings["lr"])
            frozen = epoch <= freeze
            train_loss, y, p = run_epoch(model, loaders["train"], loss_fn, device,
                                         optimizer, scaler, frozen)
            val_loss, val_y, val_p = run_epoch(model, loaders["val"], loss_fn, device)
            val = compute_metrics(val_y, val_p)
            row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                   "train_accuracy": compute_metrics(y, p)["accuracy"],
                   "val_accuracy": val["accuracy"], "val_f1": val["f1"],
                   "val_recall": val["recall"]}
            history.append(row)
            mlflow.log_metrics({k: v for k, v in row.items() if k != "epoch"},
                               step=epoch)
            print(f"epoch {epoch:2d} | train loss {train_loss:.4f} | val loss "
                  f"{val_loss:.4f} | val F1 {val['f1']:.4f}")

            score = (val["f1"], -val_loss)  # best F1, ties broken by lower loss
            if best is None or score > best:
                best, best_row, best_probs, waited = score, row, val_p, 0
                torch.save(model.state_dict(), folder / "best.pt")
            elif not frozen:
                waited += 1
                if waited >= settings["patience"]:
                    print("Early stopping")
                    break

        model.load_state_dict(torch.load(folder / "best.pt", map_location=device,
                                         weights_only=True))
        summary = compute_metrics(val_y, best_probs)
        summary["latency_ms"] = latency_ms(model, data["image_size"], device)
        metadata = {
            "model": name, "classes": CLASSES, "image_size": data["image_size"],
            "preprocessing": "grayscale, resize, per-image standardisation",
            "threshold": 0.5, "best_epoch": best_row["epoch"],
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "seed": config["seed"], "pretrained": pretrained,
            "splits_sha256": hashlib.sha256(
                Path(data["splits_csv"]).read_bytes()).hexdigest(),
            "latency_device": device, "validation_metrics": summary,
        }
        (folder / "metadata.json").write_text(json.dumps(metadata, indent=2),
                                              encoding="utf-8")
        pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
        errors = loaders["val"].dataset.frame[["path", "label"]].copy()
        errors["defect_probability"] = best_probs
        wrong = (errors.defect_probability >= 0.5) != (errors.label == "def_front")
        errors[wrong].to_csv(folder / "errors.csv", index=False)
        save_reports(folder, val_y, best_probs, history)
        mlflow.log_metrics({f"best_{k}": v for k, v in summary.items()})
        mlflow.log_artifacts(str(folder))

    print("\nBest validation results:")
    for key, value in summary.items():
        print(f"  {key}: {value:.4f}" if isinstance(value, float) else f"  {key}: {value}")
    print("Saved to", folder)
    return folder


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["cnn", "resnet18", "efficientnet_b0"],
                        required=True)
    parser.add_argument("--image-size", type=int)
    args = parser.parse_args()
    config = yaml.safe_load(Path("configs/train.yaml").read_text(encoding="utf-8"))
    data = yaml.safe_load(Path("configs/loader.yaml").read_text(encoding="utf-8"))
    train(args.model, config, data, image_size=args.image_size)


if __name__ == "__main__":
    main()
