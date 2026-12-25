"""
make_figures_v2.py

Draws the three v2 figures used in README.md from the result tables already
committed in results/, so they can be regenerated without data or models:

    figures/label_efficiency.png   stage 3 + 4: Dice vs labelled CAMUS patients
    figures/robustness.png         stage 5b: Dice drop under image perturbations
    figures/camus_vs_echonet.png   stage 6: CAMUS validation vs EchoNet-Dynamic test

Only aggregate numbers are read (per-run means), never images, so nothing from
CAMUS or EchoNet-Dynamic is needed or shown.

Run from anywhere:
    python make_figures_v2.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # write files without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

MODELS = ["unet", "pvt_rta", "convnext_imagenet", "convnext_dinov3", "convnext_panecho"]
NAMES = {"unet": "U-Net (no pretraining)", "pvt_rta": "PVTv2-RTA (ImageNet)",
         "convnext_imagenet": "ConvNeXt, ImageNet", "convnext_dinov3": "ConvNeXt, DINOv3",
         "convnext_panecho": "ConvNeXt, PanEcho (echo)"}
SHORT = {"unet": "U-Net", "pvt_rta": "PVTv2", "convnext_imagenet": "ImageNet",
         "convnext_dinov3": "DINOv3", "convnext_panecho": "PanEcho"}
# Why these colours: PanEcho, the echo-pretrained encoder, is the focus and
# gets the one saturated hue; the others are muted. Each model also has its
# own marker, so the figures read in greyscale too.
COLOUR = {"unet": "#567183", "pvt_rta": "#a98261", "convnext_imagenet": "#476a47",
          "convnext_dinov3": "#855050", "convnext_panecho": "#C1272D"}
MARKER = {"unet": "o", "pvt_rta": "s", "convnext_imagenet": "^",
          "convnext_dinov3": "D", "convnext_panecho": "o"}
GRID = "#E5E5E5"
WIDTH = 7.2   # inches: the width a README shows comfortably


def style():
    plt.rcParams.update({
        "font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "savefig.dpi": 400, "savefig.bbox": "tight",
    })


def grid(ax):
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def label_efficiency():
    """Stage 3 + 4: mean Dice over 3 structures and both views, CAMUS validation."""
    runs = pd.read_csv(RESULTS / "stage4_per_run.csv")
    runs["patients"] = (runs["fraction"] * 400).round().astype(int)
    fig, ax = plt.subplots(figsize=(WIDTH, 3.9), layout="constrained")
    for m in MODELS:
        d = runs[runs.model == m]
        means = d.groupby("patients")["mean"].mean()
        ax.scatter(d.patients, d["mean"], s=12, color=COLOUR[m], alpha=0.45,
                   marker=MARKER[m], linewidths=0, zorder=2)           # the three seeds
        ax.plot(means.index, means.values, color=COLOUR[m], marker=MARKER[m], ms=6,
                lw=2.4 if m == "convnext_panecho" else 1.4, zorder=3)  # their mean
    ax.set_xscale("log")
    ax.set_xticks([40, 100, 200, 400])
    ax.set_xticklabels(["40", "100", "200", "400"])
    ax.minorticks_off()
    ax.set_xlim(34, 470)
    ax.margins(y=0.06)
    ax.set_xlabel("Labelled training patients (CAMUS)")
    ax.set_ylabel("Mean Dice, CAMUS validation")
    ax.set_title("Echo pretraining helps most when labels are scarce")
    grid(ax)
    handles = [Line2D([], [], marker=MARKER[m], color=COLOUR[m], ms=6,
                      lw=2.4 if m == "convnext_panecho" else 1.4, label=NAMES[m]) for m in MODELS]
    fig.legend(handles=handles, loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(FIGURES / "label_efficiency.png")
    plt.close(fig)


def robustness():
    """Stage 5b: mean Dice drop over the settings of each perturbation group."""
    table = pd.read_csv(RESULTS / "stage5b_summary.csv")
    table = table[table.group != "clean"]
    drops = table.groupby(["fraction", "group", "model"])["drop"].mean()
    groups = ["intensity", "artifact", "geometry"]
    group_names = {"intensity": "Brightness, gain,\nblur, noise", "artifact": "Acoustic\nshadow",
                   "geometry": "Depth, sector,\nrotation, resolution"}
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.9), sharey=True, layout="constrained")
    for ax, fraction, title in zip(axes, (0.1, 1.0),
                                   ("40 labelled patients (10 %)", "400 labelled patients (100 %)")):
        for i, group in enumerate(groups):
            centre = 1.4 * i
            ax.axvspan(centre - 0.48, centre + 0.48, color="#F4F4F4", zorder=0, lw=0)
            for k, m in enumerate(MODELS):
                ax.scatter(centre + (k - 2) * 0.19, drops[(fraction, group, m)], s=42,
                           marker=MARKER[m], color=COLOUR[m], zorder=3)
        ax.set_xticks([1.4 * i for i in range(3)])
        ax.set_xticklabels([group_names[g] for g in groups])
        ax.set_xlim(-0.6, 3.4)
        ax.set_ylim(0, 0.088)
        ax.set_title(title)
        grid(ax)
    axes[0].set_ylabel("Mean Dice drop (CAMUS validation)")
    axes[0].text(0.02, 0.98, "\u2193 lower = more robust", transform=axes[0].transAxes,
                 ha="left", va="top", fontsize=10, color="#6B6B6B")
    handles = [Line2D([], [], marker=MARKER[m], ls="", ms=7, color=COLOUR[m], label=NAMES[m])
               for m in MODELS]
    fig.legend(handles=handles, loc="outside lower center", ncols=2, frameon=False)
    fig.suptitle("Geometry hurts every model; intensity hurts mainly the U-Net",
                 x=0.01, ha="left", fontsize=11)
    fig.savefig(FIGURES / "robustness.png")
    plt.close(fig)


def camus_vs_echonet():
    """Stage 6: left-ventricle Dice (mean of ED and ES) per seed, CAMUS vs EchoNet-Dynamic."""
    phases = pd.read_csv(RESULTS / "stage6_phases_per_run.csv")
    camus = phases.pivot_table(index=["model", "fraction", "seed"], columns="phase",
                               values="lv").reset_index()
    camus["score"] = (camus["ED"] + camus["ES"]) / 2
    echonet = pd.read_csv(RESULTS / "stage6_test_summary.csv")
    echonet["score"] = echonet["dice_mean"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 4.1), sharey=True, layout="constrained")
    for ax, fraction, title in zip(axes, (0.1, 1.0),
                                   ("40 labelled patients (10 %)", "400 labelled patients (100 %)")):
        for i, m in enumerate(MODELS):
            means = []
            for source, offset, filled in ((camus, -0.19, False), (echonet, 0.19, True)):
                values = source[(source.model == m) & (source.fraction == fraction)] \
                    .sort_values("seed")["score"].values
                ax.scatter(i + offset + np.array([-0.06, 0, 0.06])[:len(values)], values, s=34,
                           marker=MARKER[m], facecolors=COLOUR[m] if filled else "white",
                           edgecolors=COLOUR[m], linewidths=1.3, zorder=3)
                ax.plot([i + offset - 0.12, i + offset + 0.12], [values.mean()] * 2,
                        color=COLOUR[m], lw=2.2, zorder=4)
                means.append(values.mean())
            ax.plot([i - 0.19, i + 0.19], means, color=COLOUR[m], lw=0.8, alpha=0.6, zorder=2)
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels([SHORT[m] for m in MODELS])
        ax.set_xlim(-0.6, len(MODELS) - 0.4)
        ax.set_ylim(0.22, 0.98)
        ax.set_title(title)
        grid(ax)
    axes[0].set_ylabel("Left-ventricle Dice (mean of ED, ES)")
    handles = [
        Line2D([], [], marker="o", ls="", ms=7, mfc="white", mec="#444", mew=1.3,
               label="Open: CAMUS validation (hospital the models were trained on)"),
        Line2D([], [], marker="o", ls="", ms=7, mfc="#444", mec="#444",
               label="Filled: EchoNet-Dynamic test (another hospital, unseen)"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=1, frameon=False)
    fig.suptitle("On another hospital, the choice of pretraining matters far more than on CAMUS",
                 x=0.01, ha="left", fontsize=11)
    fig.savefig(FIGURES / "camus_vs_echonet.png")
    plt.close(fig)


def main():
    style()
    FIGURES.mkdir(exist_ok=True)
    label_efficiency()
    robustness()
    camus_vs_echonet()
    print(f"wrote 3 figures to {FIGURES}")


if __name__ == "__main__":
    main()
