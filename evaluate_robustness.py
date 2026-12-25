"""
evaluate_robustness.py

Stage 5b: how much does each trained model lose when the validation images are
changed in a controlled way?

Nothing is trained here. For every saved run (a folder holding last.pt and
config.json, as written by train.py) and every condition in
evaluation/perturbations.py, the script

    1. changes each validation image (and its mask, for geometric changes),
    2. lets the trained model segment the changed image,
    3. scores the result against the (changed) reference mask with Dice.

The unchanged images are scored too, as condition "none", so every drop is
measured against the same weights on the same images.

Which weights: last.pt, the weights after the final epoch. The numbers in
NOTES.md for stages 3 and 4 are means over epochs 26-30, so the "none" score
here is close to them but not identical.

Usage
    python evaluate_robustness.py --runs-root runs --data-root data/processed
    python evaluate_robustness.py --runs-root /kaggle/input --fractions 1.0 0.1
    python evaluate_robustness.py --audit-encoders        # needs internet

Outputs, in --out (default runs/robustness, which git ignores):
    runs_used.csv    the runs that were evaluated
    clip_stats.csv   share of black / white sector pixels per condition and image
    per_image.csv    Dice per run, condition and image
    summary.csv      per model, label fraction and condition: mean over images,
                     then mean and SD over training seeds, and the drop from "none"

Only the validation split is read.
"""

import argparse
import csv
import glob
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
for _sub in ("data", "models", "evaluation"):
    sys.path.insert(0, os.path.join(ROOT, _sub))

import numpy as np

import perturbations as P
from metrics import dice_score

CLASS_NAMES = {1: "lv", 2: "myo", 3: "la"}
VIEWS = ("4CH", "2CH")
DEFAULT_MODELS = ("unet", "pvt_rta", "convnext_imagenet", "convnext_panecho", "convnext_dinov3")
CLEAN = ("none", 0)


# --------------------------------------------------------------------------
# Finding the saved runs
# --------------------------------------------------------------------------

def find_runs(roots, models=DEFAULT_MODELS, fractions=(1.0, 0.1), subset_seed=0, epochs=30):
    """
    Every folder under `roots` that holds last.pt and config.json and matches
    the filters. Returns a list of dicts sorted by (model, fraction, seed).
    Two runs with the same (model, fraction, seed) are an error: the script
    must not silently pick one.
    """
    found = {}
    for root in roots:
        for weights in glob.glob(os.path.join(root, "**", "last.pt"), recursive=True):
            config_path = os.path.join(os.path.dirname(weights), "config.json")
            if not os.path.exists(config_path):
                continue
            with open(config_path) as fh:
                config = json.load(fh)
            fraction = float(config.get("train_fraction", 1.0))
            if config.get("model") not in models:
                continue
            if not any(abs(fraction - f) < 1e-9 for f in fractions):
                continue
            if int(config.get("subset_seed", 0)) != subset_seed:
                continue
            if epochs is not None and int(config.get("epochs", -1)) != epochs:
                continue
            key = (config["model"], fraction, int(config.get("seed", 0)))
            run = {"model": key[0], "fraction": fraction, "seed": key[2],
                   "run_name": config.get("run_name", os.path.basename(os.path.dirname(weights))),
                   "weights": weights}
            if key in found and os.path.abspath(found[key]["weights"]) != os.path.abspath(weights):
                raise SystemExit(f"two runs match {key}:\n  {found[key]['weights']}\n  {weights}")
            found[key] = run
    return [found[key] for key in sorted(found)]


# --------------------------------------------------------------------------
# Building the changed images (done once, shared by all models)
# --------------------------------------------------------------------------

def load_validation(val_dir, limit=None):
    """Sorted validation files as (file name, image, mask) with float32 / uint8 arrays."""
    names = sorted(f for f in os.listdir(val_dir) if f.endswith(".npz"))
    if limit:
        names = names[:limit]
    samples = []
    for name in names:
        data = np.load(os.path.join(val_dir, name))
        samples.append((name, data["image"].astype(np.float32), data["mask"].astype(np.uint8)))
    if not samples:
        raise SystemExit(f"no .npz files in {val_dir}")
    return samples


def build_conditions(samples, conditions):
    """
    Apply every condition to every image. Image i always gets seed i, so the
    random part of a perturbation (noise field, where a shadow falls) differs
    between images but is identical for every model.

    Returns {condition: (images [N, H, W] float32, masks [N, H, W] uint8)} and
    a list of clip-statistics rows.
    """
    out = {}
    clip_rows = []
    for name, level in [CLEAN] + list(conditions):
        images, masks = [], []
        for index, (file_name, image, mask) in enumerate(samples):
            if (name, level) == CLEAN:
                new_image, new_mask = image, mask
            else:
                new_image, new_mask = P.apply(name, level, image, mask, seed=index)
            stats = P.clip_stats(new_image, P.sector_mask(image))
            clip_rows.append([name, level, file_name,
                              f"{stats['black_fraction']:.4f}", f"{stats['white_fraction']:.4f}"])
            images.append(np.asarray(new_image, dtype=np.float32))
            masks.append(np.asarray(new_mask).astype(np.uint8))
        out[(name, level)] = (np.stack(images), np.stack(masks))
    return out, clip_rows


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------

def build_skeleton(model_name):
    """
    The model with the right layers but no pretrained download; the trained
    weights are loaded on top. The DINOv3 arm used a timm encoder, whose layer
    names differ from torchvision's, so it needs its own skeleton.
    """
    import train
    if model_name == "convnext_dinov3":
        import timm
        from convnext_unet import ConvNeXtUNet
        model = ConvNeXtUNet(num_classes=4, weights="none")
        model.encoder = timm.create_model(
            "convnext_tiny.dinov3_lvd1689m", pretrained=False, features_only=True)
        return model
    return train.build_model(model_name, pretrained=False)


def load_run(run, device):
    import torch
    model = build_skeleton(run["model"])
    state = torch.load(run["weights"], map_location="cpu", weights_only=True)
    model.load_state_dict(state)            # strict: every weight must match
    return model.to(device).eval()


def predict(model, images, device, batch_size=16):
    """Class map [N, H, W] for a stack of images [N, H, W]."""
    import torch
    preds = []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            batch = torch.from_numpy(images[start:start + batch_size]).unsqueeze(1).to(device)
            preds.append(model(batch).argmax(dim=1).cpu().numpy().astype(np.uint8))
    return np.concatenate(preds)


def score(pred, target):
    """
    Dice per structure. NaN where the reference does not contain the structure
    (a geometric change can cut it out of the picture): there is nothing to
    score, and the image is left out of that structure's mean.
    """
    row = {}
    for class_id, name in CLASS_NAMES.items():
        if (target == class_id).any():
            row[name] = float(dice_score(pred, target, class_id))
        else:
            row[name] = float("nan")
    return row


# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------

def mean_dice(rows):
    """
    The project's headline number for one run and one condition: the mean over
    the three structures and both views of the per-image mean Dice (the same
    definition as "mean" in train.evaluate). `rows` are dicts with view, lv,
    myo, la. Also returns the per-structure means over both views.
    """
    cells = []
    per_structure = {}
    for name in CLASS_NAMES.values():
        view_means = []
        for view in VIEWS:
            values = [r[name] for r in rows if r["view"] == view and not np.isnan(r[name])]
            if values:
                view_means.append(float(np.mean(values)))
        cells.extend(view_means)
        per_structure[name] = float(np.mean(view_means)) if view_means else float("nan")
    return (float(np.mean(cells)) if cells else float("nan")), per_structure


def summarise(per_image):
    """
    per_image: list of dicts (model, fraction, seed, condition, level, view,
    lv, myo, la). Returns summary rows: per (model, fraction, condition, level)
    the mean and SD over seeds, and the drop from the unchanged images computed
    seed by seed (paired) before averaging.
    """
    groups = {}
    for r in per_image:
        key = (r["model"], r["fraction"], r["seed"], r["condition"], r["level"])
        groups.setdefault(key, []).append(r)
    per_run = {key: mean_dice(rows) for key, rows in groups.items()}

    summary = []
    cells = sorted({(k[0], k[1], k[3], k[4]) for k in per_run}, key=lambda c: (c[0], -c[1], str(c[2]), float(c[3])))
    for model, fraction, condition, level in cells:
        seeds = sorted(k[2] for k in per_run if (k[0], k[1], k[3], k[4]) == (model, fraction, condition, level))
        means = np.array([per_run[(model, fraction, s, condition, level)][0] for s in seeds])
        clean = np.array([per_run.get((model, fraction, s) + CLEAN, (np.nan, None))[0] for s in seeds])
        drops = clean - means
        structure = {n: float(np.mean([per_run[(model, fraction, s, condition, level)][1][n] for s in seeds]))
                     for n in CLASS_NAMES.values()}
        summary.append({
            "model": model, "fraction": fraction, "condition": condition, "level": level,
            "group": "clean" if (condition, level) == CLEAN else P.PERTURBATIONS[condition][2],
            "n_seeds": len(seeds),
            "mean": float(means.mean()), "sd": float(means.std(ddof=1)) if len(seeds) > 1 else 0.0,
            "drop": float(drops.mean()), "drop_sd": float(drops.std(ddof=1)) if len(seeds) > 1 else 0.0,
            **structure,
        })
    return summary


# --------------------------------------------------------------------------
# Audit of the three pretrained encoders (plan, audit item 2)
# --------------------------------------------------------------------------

def audit_encoders():
    """
    Print, for each pretrained ConvNeXt encoder as train.py builds it, the
    number of trainable parameters and the stochastic-depth / drop-path rates.
    Downloads the weights, so it needs internet.
    """
    from convnext_unet import build_encoder
    for weights in ("imagenet", "panecho", "dinov3"):
        encoder = build_encoder(weights)
        total = sum(p.numel() for p in encoder.parameters())
        trainable = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
        rates = []
        for module in encoder.modules():
            kind = type(module).__name__
            if kind == "StochasticDepth":
                rates.append(float(module.p))
            elif kind == "DropPath":
                rates.append(float(getattr(module, "drop_prob", 0.0) or 0.0))
        text = (f"{len(rates)} layers, min {min(rates):.4f}, max {max(rates):.4f}"
                if rates else "no stochastic-depth layers")
        print(f"{weights:9s} parameters {total / 1e6:.2f} M, trainable {trainable / 1e6:.2f} M, "
              f"training mode {encoder.training}, stochastic depth: {text}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Stage 5b robustness evaluation (no training).")
    p.add_argument("--runs-root", nargs="+", default=[os.path.join(ROOT, "runs")],
                   help="folder(s) searched for run folders holding last.pt and config.json")
    p.add_argument("--data-root", default=os.path.join(ROOT, "data", "processed"))
    p.add_argument("--out", default=os.path.join(ROOT, "runs", "robustness"))
    p.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    p.add_argument("--fractions", nargs="+", type=float, default=[1.0, 0.1])
    p.add_argument("--subset-seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=30, help="only runs trained for this many epochs")
    p.add_argument("--only", nargs="+", default=None, help="evaluate only these perturbation names")
    p.add_argument("--limit-images", type=int, default=None, help="first N images only (quick check)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default="auto")
    p.add_argument("--audit-encoders", action="store_true",
                   help="print stochastic-depth rates of the three pretrained encoders and exit")
    return p.parse_args(argv)


def write_csv(path, header, rows):
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def main(argv=None):
    args = parse_args(argv)
    if args.audit_encoders:
        audit_encoders()
        return None

    import torch
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))

    runs = find_runs(args.runs_root, tuple(args.models), tuple(args.fractions),
                     args.subset_seed, args.epochs)
    if not runs:
        raise SystemExit(f"no matching runs under {args.runs_root}")
    print(f"{len(runs)} runs found:")
    for run in runs:
        print(f"  {run['model']:18s} fraction {run['fraction']:<5g} seed {run['seed']}  {run['weights']}")

    conditions = [c for c in P.conditions() if args.only is None or c[0] in args.only]
    samples = load_validation(os.path.join(args.data_root, "validation"), args.limit_images)
    started = time.time()
    data, clip_rows = build_conditions(samples, conditions)
    print(f"{len(samples)} images x {len(data)} conditions (including 'none') built "
          f"in {time.time() - started:.0f} s; device {device}")

    os.makedirs(args.out, exist_ok=True)
    write_csv(os.path.join(args.out, "runs_used.csv"),
              ["model", "fraction", "seed", "run_name", "weights"],
              [[r["model"], r["fraction"], r["seed"], r["run_name"], r["weights"]] for r in runs])
    write_csv(os.path.join(args.out, "clip_stats.csv"),
              ["condition", "level", "file", "black_fraction", "white_fraction"], clip_rows)

    file_names = [s[0] for s in samples]
    views = ["4CH" if "_4CH." in f else "2CH" for f in file_names]
    per_image = []
    for number, run in enumerate(runs, 1):
        started = time.time()
        model = load_run(run, device)
        for (name, level), (images, masks) in data.items():
            preds = predict(model, images, device, args.batch_size)
            for file_name, view, pred, target in zip(file_names, views, preds, masks):
                per_image.append({"model": run["model"], "fraction": run["fraction"],
                                  "seed": run["seed"], "condition": name, "level": level,
                                  "file": file_name, "view": view, **score(pred, target)})
        del model
        clean_rows = [r for r in per_image[-len(data) * len(samples):]
                      if (r["condition"], r["level"]) == CLEAN]
        print(f"[{number}/{len(runs)}] {run['run_name']}: unchanged images mean Dice "
              f"{mean_dice(clean_rows)[0]:.4f}  ({time.time() - started:.0f} s)")

    write_csv(os.path.join(args.out, "per_image.csv"),
              ["model", "fraction", "seed", "condition", "level", "file", "view", "lv", "myo", "la"],
              [[r["model"], r["fraction"], r["seed"], r["condition"], r["level"], r["file"], r["view"],
                f"{r['lv']:.4f}", f"{r['myo']:.4f}", f"{r['la']:.4f}"] for r in per_image])

    summary = summarise(per_image)
    write_csv(os.path.join(args.out, "summary.csv"),
              ["model", "fraction", "group", "condition", "level", "n_seeds",
               "mean", "sd", "drop", "drop_sd", "lv", "myo", "la"],
              [[s["model"], s["fraction"], s["group"], s["condition"], s["level"], s["n_seeds"],
                f"{s['mean']:.4f}", f"{s['sd']:.4f}", f"{s['drop']:.4f}", f"{s['drop_sd']:.4f}",
                f"{s['lv']:.4f}", f"{s['myo']:.4f}", f"{s['la']:.4f}"] for s in summary])
    print(f"results written to {args.out}")
    return summary


if __name__ == "__main__":
    main()
