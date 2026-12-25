"""
evaluate_phases.py

Dice on the CAMUS validation split, separately for end-diastole (ED) and
end-systole (ES), for every trained run found under --runs-root. No training.

Why it exists: the training log only reports ED (the per-view validation
number), so that it stays comparable with stages 3 to 5. Stage 6 measures the
left ventricle at ED and at ES on another dataset, and an ejection fraction
needs both. Before going there, this script checks on CAMUS that the models
trained on ED + ES really segment ES as well as ED.

Usage (CPU is enough: 200 images per run):

    python evaluate_phases.py --runs-root C:/data/stage6_weights
        --data-root data/processed_edes --out results/stage6_phases_per_run.csv

Output: one row per run and phase with the mean Dice over the three structures
and both views (same definition as "mean" in train.evaluate) the Dice of each
structure, and for the left ventricle the standard deviation over images and the
lowest single-image Dice.
"""

import argparse
import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
for _sub in ("data", "models", "evaluation"):
    sys.path.insert(0, os.path.join(ROOT, _sub))

import numpy as np

# Why: finding runs, rebuilding each model, predicting and scoring are already
# written and tested for stage 5b. Reusing them means ED here is computed in
# exactly the same way as there.
import evaluate_robustness as R

PHASES = ("ED", "ES")


def phase_of(file_name):
    """'patient0001_4CH.npz' -> 'ED', 'patient0001_4CH_ES.npz' -> 'ES'."""
    return "ES" if file_name.endswith("_ES.npz") else "ED"


def view_of(file_name):
    """'patient0001_4CH.npz' and 'patient0001_4CH_ES.npz' -> '4CH'."""
    return file_name[:-len(".npz")].split("_")[1]


def evaluate_run(model, samples, device, batch_size=16):
    """
    One row per phase for one model.
    `samples` are (file name, image, mask) as returned by R.load_validation.
    """
    images = np.stack([image for _, image, _ in samples])
    preds = R.predict(model, images, device, batch_size)

    rows = []
    for (name, _, mask), pred in zip(samples, preds):
        row = R.score(pred, mask)              # Dice of lv, myo, la for this image
        row["view"] = view_of(name)
        row["phase"] = phase_of(name)
        rows.append(row)

    result = []
    for phase in PHASES:
        of_phase = [r for r in rows if r["phase"] == phase]
        mean3, per_structure = R.mean_dice(of_phase)
        # Why: a mean can hide a few badly wrong masks, and a single bad ES mask
        # is enough to give an impossible ejection fraction. The spread over
        # images and the worst image show whether that happens.
        lv = np.array([r["lv"] for r in of_phase if not np.isnan(r["lv"])])
        result.append({"phase": phase, "n_images": len(of_phase), "mean3": mean3, **per_structure,
                       "lv_sd": float(lv.std(ddof=1)), "lv_min": float(lv.min())})
    return result


def logged_ed_mean(run):
    """The ED mean that training wrote for the last epoch, or None if absent."""
    path = os.path.join(os.path.dirname(run["weights"]), "final.json")
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)["last"]["mean"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="ED and ES Dice on the CAMUS validation split.")
    p.add_argument("--runs-root", nargs="+", required=True,
                   help="folder(s) searched for run folders holding last.pt and config.json")
    p.add_argument("--data-root", default=os.path.join(ROOT, "data", "processed_edes"))
    p.add_argument("--out", default=os.path.join(ROOT, "results", "stage6_phases_per_run.csv"))
    p.add_argument("--models", nargs="+", default=list(R.DEFAULT_MODELS))
    p.add_argument("--fractions", nargs="+", type=float, default=[1.0, 0.1])
    p.add_argument("--limit-images", type=int, default=None, help="first N images only (quick check)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default="auto")
    return p.parse_args(argv)


def main(argv=None):
    import torch

    args = parse_args(argv)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)

    runs = R.find_runs(args.runs_root, models=args.models, fractions=args.fractions)
    if not runs:
        raise SystemExit(f"no runs found under {args.runs_root}")
    samples = R.load_validation(os.path.join(args.data_root, "validation"), args.limit_images)
    counts = {phase: sum(phase_of(name) == phase for name, _, _ in samples) for phase in PHASES}
    print(f"{len(runs)} runs, {len(samples)} validation images "
          f"(ED {counts['ED']}, ES {counts['ES']}), device {device}")

    header = ["model", "fraction", "seed", "phase", "n_images", "mean3", "lv", "myo", "la",
              "lv_sd", "lv_min"]
    table = []
    for run in runs:
        model = R.load_run(run, device)
        result = evaluate_run(model, samples, device, args.batch_size)
        for row in result:
            table.append([run["model"], run["fraction"], run["seed"], row["phase"], row["n_images"],
                          round(row["mean3"], 4), round(row["lv"], 4),
                          round(row["myo"], 4), round(row["la"], 4),
                          round(row["lv_sd"], 4), round(row["lv_min"], 4)])
        ed, es = result[0], result[1]
        # Why: ED here and the ED number in the training log are the same
        # weights on the same images, so they must agree. A difference means
        # the weights or the data are not the ones the log describes.
        logged = logged_ed_mean(run)
        check = "" if logged is None or args.limit_images else f" | log ED {logged:.4f}"
        print(f"{run['run_name']}: ED mean {ed['mean3']:.4f} lv {ed['lv']:.4f} "
              f"(sd {ed['lv_sd']:.3f}, min {ed['lv_min']:.3f}) | "
              f"ES mean {es['mean3']:.4f} lv {es['lv']:.4f} "
              f"(sd {es['lv_sd']:.3f}, min {es['lv_min']:.3f}){check}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    R.write_csv(args.out, header, table)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
