import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def main():
    parser = argparse.ArgumentParser(description="Visualize CIFAR-10 ImageFolder samples")
    parser.add_argument("--data-dir", default=Path("data/CIFAR10/train"), type=Path)
    parser.add_argument("--out", default=Path("report_assets/reproduced_figures/cifar10_samples.png"), type=Path)
    parser.add_argument("--per-class", default=5, type=int)
    args = parser.parse_args()

    rows, cols = 10, args.per_class
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.35, rows * 1.35))
    for cls in range(rows):
        files = sorted((args.data_dir / str(cls)).glob("*.png"))[:cols]
        for j in range(cols):
            ax = axes[cls][j]
            ax.axis("off")
            if j == 0:
                ax.set_ylabel(CLASS_NAMES[cls], rotation=0, ha="right", va="center", fontsize=8)
            if j < len(files):
                ax.imshow(Image.open(files[j]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(pad=0.2)
    plt.savefig(args.out, dpi=180)
    plt.close()
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
