"""One-time test-set evaluation. Fix the model and thresholds BEFORE running.

Run: python -m ml.evaluation.final_test --model-dir models/resnet18
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

from ml.evaluation.metrics import compute_metrics
from ml.inference.decision import InspectionEngine, load_rules
from ml.preprocessing.loader import CLASSES


def wilson_upper(events: int, total: int, z: float = 1.96) -> float:
    """Upper end of the 95% Wilson interval for a proportion."""
    p = events / total
    centre = p + z * z / (2 * total)
    spread = z * ((p * (1 - p) + z * z / (4 * total)) / total) ** 0.5
    return (centre + spread) / (1 + z * z / total)


def evaluate(model_dir, splits_csv: str, rules: dict, reports: str = "reports",
             force: bool = False, device: str | None = None) -> dict:
    folder = Path(reports)
    if list(folder.glob("final_test_*.json")) and not force:
        raise FileExistsError("The test set has already been evaluated")
    engine = InspectionEngine(model_dir, rules, device)
    frame = pd.read_csv(splits_csv)
    test = frame[frame.split == "test"]
    results = [engine.inspect(p) for p in test.path]
    labels = [CLASSES.index(x) for x in test.label]
    metrics = compute_metrics(labels, [r["defect_probability"] for r in results])
    outcomes = Counter(f"{a} -> {r['status']}" for a, r in zip(test.label, results))
    report = {
        "model_version": results[0]["model_version"], "rules": rules,
        "calibration": engine.calibration, "test_images": len(test),
        "metrics_at_0.5": metrics,
        "miss_rate_95pct_upper": wilson_upper(metrics["missed_defects"], sum(labels)),
        "decision_outcomes": dict(sorted(outcomes.items())),
    }
    folder.mkdir(parents=True, exist_ok=True)
    name = Path(model_dir).name
    (folder / f"final_test_{name}.json").write_text(json.dumps(report, indent=2),
                                                    encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    data = yaml.safe_load(Path("configs/loader.yaml").read_text(encoding="utf-8"))
    try:
        report = evaluate(args.model_dir, data["splits_csv"], load_rules(), force=args.force)
    except FileExistsError as error:
        sys.exit(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
