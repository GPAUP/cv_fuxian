import argparse
import csv
import re
from pathlib import Path

import matplotlib.pyplot as plt


TRAIN_RE = re.compile(r"Epoch (\d+)\s+Batch\s+\d+.*?Top1 Acc\.\s*:\s*([0-9.]+).*?Tot\. Loss\s*:\s*([0-9.]+)")
VAL_RE = re.compile(r"Validation Epoch (\d+)\s+(.*)")
METRIC_RE = re.compile(r"([A-Za-z0-9. ]+):\s*([-+0-9.]+)")


def parse_log(path: Path):
    train_rows = []
    val_rows = []
    for line in path.read_text(errors="ignore").splitlines():
        m = TRAIN_RE.search(line)
        if m:
            train_rows.append({"epoch": int(m.group(1)), "top1_acc": float(m.group(2)), "tot_loss": float(m.group(3))})
        m = VAL_RE.search(line)
        if m:
            row = {"epoch": int(m.group(1))}
            for key, value in METRIC_RE.findall(m.group(2)):
                row[key.strip()] = float(value)
            val_rows.append(row)
    return train_rows, val_rows


def save_csv(rows, path: Path):
    if not rows:
        return
    keys = sorted({k for row in rows for k in row}, key=lambda x: (x != "epoch", x))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def plot_xy(rows, y_key, ylabel, title, path: Path):
    if not rows or y_key not in rows[-1]:
        return
    xs = [r["epoch"] for r in rows if y_key in r]
    ys = [r[y_key] for r in rows if y_key in r]
    if not xs:
        return
    plt.figure(figsize=(7, 4.2))
    plt.plot(xs, ys, marker="o", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=180)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Plot SURE training curves from run.log")
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--out-dir", default=Path("report_assets/reproduced_figures"), type=Path)
    parser.add_argument("--table-dir", default=Path("results/tables"), type=Path)
    args = parser.parse_args()

    train_rows, val_rows = parse_log(args.log)
    args.table_dir.mkdir(parents=True, exist_ok=True)
    save_csv(train_rows, args.table_dir / "train_metrics.csv")
    save_csv(val_rows, args.table_dir / "val_metrics.csv")
    plot_xy(train_rows, "tot_loss", "Total Loss", "Training Loss", args.out_dir / "train_loss_curve.png")
    plot_xy(train_rows, "top1_acc", "Top-1 Accuracy (%)", "Training Accuracy", args.out_dir / "train_accuracy_curve.png")
    plot_xy(val_rows, "Acc.", "Accuracy (%)", "Validation Accuracy", args.out_dir / "accuracy_curve.png")
    plot_xy(val_rows, "ECE", "ECE (%)", "Validation Calibration Error", args.out_dir / "reliability_curve.png")
    print(f"parsed {len(train_rows)} train rows and {len(val_rows)} validation rows")


if __name__ == "__main__":
    main()
