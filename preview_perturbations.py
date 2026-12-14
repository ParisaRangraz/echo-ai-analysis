"""
preview_perturbations.py

Draws every stage-5 perturbation at every level for a few validation images,
so the pictures can be checked by eye before any model is evaluated on them.

For each chosen image one PNG is written: one row per perturbation, the
original on the left, then one column per level. In the geometry rows the thin
line is the outline of the reference left-ventricle cavity AFTER the same
transformation, so the picture can be checked against its mask. The other rows
leave the mask unchanged and are drawn without the outline.

Usage (from the repository root):
    python preview_perturbations.py
    python preview_perturbations.py --n 5 --out runs/perturbation_preview

The output folder is inside runs/, which git ignores: the pictures contain
CAMUS images and must not be committed or shared.
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "evaluation"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import perturbations as P


def pick_files(folder, n):
    """n files spread evenly over the sorted validation folder."""
    files = sorted(f for f in os.listdir(folder) if f.endswith(".npz"))
    if not files:
        raise SystemExit(f"no .npz files in {folder}")
    positions = np.linspace(0, len(files) - 1, min(n, len(files))).round().astype(int)
    return [files[i] for i in positions]


def draw(ax, image, mask, title, outline=True):
    ax.imshow(image, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
    if outline and (mask == P.LV).any():
        ax.contour(mask == P.LV, levels=[0.5], colors="#3fa7ff", linewidths=0.6)
    ax.set_title(title, fontsize=7, pad=2)
    ax.set_xticks([])
    ax.set_yticks([])


def preview_one(path, out_path, seed):
    data = np.load(path)
    image, mask = data["image"], data["mask"]
    inside = P.sector_mask(image)

    names = list(P.PERTURBATIONS)
    n_cols = 1 + max(len(P.PERTURBATIONS[name][1]) for name in names)
    fig, axes = plt.subplots(len(names), n_cols, figsize=(2.7 * n_cols, 2.85 * len(names)))

    for row, name in enumerate(names):
        _, levels, group, unit = P.PERTURBATIONS[name]
        draw(axes[row, 0], image, mask, f"{name}\n({unit})", outline=(group == "geometry"))
        for col in range(1, n_cols):
            ax = axes[row, col]
            if col - 1 >= len(levels):
                ax.axis("off")
                continue
            level = levels[col - 1]
            new_image, new_mask = P.apply(name, level, image, mask, seed=seed)
            stats = P.clip_stats(new_image, inside)
            # The outline is drawn only where the mask moves (geometry). In the
            # other rows it would hide the wall, which is where dropout acts.
            draw(ax, new_image, new_mask, outline=(group == "geometry"), title=
                 f"{level}\nblack {100 * stats['black_fraction']:.0f}%  "
                 f"white {100 * stats['white_fraction']:.0f}%")

    fig.suptitle(os.path.basename(path) + "   (first column: original)", fontsize=9, y=0.999)
    fig.tight_layout(rect=(0, 0, 1, 0.995))
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=os.path.join(ROOT, "data", "processed", "validation"))
    parser.add_argument("--out", default=os.path.join(ROOT, "runs", "perturbation_preview"))
    parser.add_argument("--n", type=int, default=5, help="number of images to draw")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    for index, name in enumerate(pick_files(args.data, args.n)):
        out_path = os.path.join(args.out, name.replace(".npz", ".png"))
        # One seed per image, so shadows, dropout and reverberation do not
        # fall in the same place in every picture.
        preview_one(os.path.join(args.data, name), out_path, args.seed + index)
        print("wrote", out_path)


if __name__ == "__main__":
    main()
