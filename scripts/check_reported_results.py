"""Compare the public table to saved output. No notebook code is executed."""
import csv
import json
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    notebook = json.loads((ROOT / "notebooks/archive/Untitled.ipynb").read_text(encoding="utf-8"))
    cell = notebook["cells"][9]
    log = "\n".join("".join(out.get("text", [])) for out in cell["outputs"])
    lines = [line.split() for line in log.splitlines() if line.strip()]
    with (ROOT / "results/holdouts.csv").open(encoding="utf-8", newline="") as f:
        records = list(csv.DictReader(f))
    if len(records) != 7 or len({r["dataset"] for r in records}) != 7:
        raise ValueError("Expected seven distinct holdouts")
    scores = []
    for row in records:
        name = row["dataset"]
        values = [row[key] for key in ("swin", "clip", "stack")]
        if row["metric"] == "auroc":
            expected = [name, *values]
            scores.append(Decimal(row["stack"]))
        elif row["metric"] == "detection_rate":
            expected = [name] + [s for value in values for s in (value, "(det)")]
        else:
            raise ValueError("Unknown metric")
        if expected not in lines:
            raise ValueError(f"Archived row mismatch for {name}")
    if len(scores) != 5:
        raise ValueError("Expected five two-class folds")
    mean = sum(scores) / len(scores)
    if f"Mean ensemble AUROC across 5 mixed-class holdouts: {mean:.4f}" not in log:
        raise ValueError("Archived mean mismatch")
    for path in ("README.md", "docs/evaluation.md"):
        if f"{mean:.4f}" not in (ROOT / path).read_text(encoding="utf-8"):
            raise ValueError(f"Check the reported mean in {path}")
    print(f"Matched all 7 archived rows. Mean AUROC across 5 two-class folds = {mean:.4f}")


if __name__ == "__main__":
    main()
