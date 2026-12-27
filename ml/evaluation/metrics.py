"""Metrics and plots. 'Defective' (label 1) is the positive class."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn import metrics

from ml.preprocessing.loader import CLASSES


def compute_metrics(labels, probabilities, threshold: float = 0.5) -> dict:
    predicted = [int(p >= threshold) for p in probabilities]
    tn, fp, fn, tp = metrics.confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    precision, recall, f1, _ = metrics.precision_recall_fscore_support(
        labels, predicted, average="binary", zero_division=0)
    return {
        "accuracy": float(metrics.accuracy_score(labels, predicted)),
        "precision": float(precision), "recall": float(recall), "f1": float(f1),
        "roc_auc": float(metrics.roc_auc_score(labels, probabilities)),
        "missed_defects": int(fn), "false_alarms": int(fp),
    }


def save_reports(folder: Path, labels, probabilities, history) -> None:
    predicted = [int(p >= 0.5) for p in probabilities]
    (folder / "classification_report.txt").write_text(
        metrics.classification_report(labels, predicted, labels=[0, 1],
                                      target_names=CLASSES, zero_division=0),
        encoding="utf-8")

    metrics.ConfusionMatrixDisplay.from_predictions(
        labels, predicted, labels=[0, 1], display_labels=CLASSES, cmap="Blues")
    plt.title("Validation")
    plt.savefig(folder / "confusion_matrix.png", dpi=120)
    plt.close()

    metrics.RocCurveDisplay.from_predictions(labels, probabilities)
    plt.title("Validation ROC")
    plt.savefig(folder / "roc_curve.png", dpi=120)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    for ax, name in zip(axes, ["loss", "accuracy"]):
        for split in ["train", "val"]:
            ax.plot([row["epoch"] for row in history],
                    [row[f"{split}_{name}"] for row in history], label=split)
        ax.set_title(name)
        ax.set_xlabel("epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "curves.png", dpi=120)
    plt.close(fig)
