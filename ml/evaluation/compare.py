"""Run: python -m ml.evaluation.compare"""
import json
from pathlib import Path


def main(models_dir: str = "models", output: str = "reports/model_comparison.md") -> str:
    rows = []
    for file in sorted(Path(models_dir).glob("*/metadata.json")):
        info = json.loads(file.read_text(encoding="utf-8"))
        rows.append((file.parent.name, info["validation_metrics"], info["latency_device"]))
    # fewest missed defects, then fewest false alarms, then speed
    rows.sort(key=lambda r: (r[1]["missed_defects"], r[1]["false_alarms"], r[1]["latency_ms"]))
    lines = ["# Model comparison (validation set only)", "",
             "| Model | Missed defects | False alarms | F1 | ROC-AUC | Latency ms |",
             "|---|---|---|---|---|---|"]
    lines += [f"| {name} | {m['missed_defects']} | {m['false_alarms']} | {m['f1']:.4f} "
              f"| {m['roc_auc']:.4f} | {m['latency_ms']:.1f} ({device}) |"
              for name, m, device in rows]
    text = "\n".join(lines)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(text, encoding="utf-8")
    print(text)
    return text


if __name__ == "__main__":
    main()
