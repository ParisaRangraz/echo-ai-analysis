"""
evaluate_echonet.py

Stage 6: scores the 30 models of stage 6a on EchoNet-Dynamic. No training, and
no step is tuned on EchoNet: images go in as the CAMUS images did (resized to
256 x 256, divided by 255), and nothing is flipped or normalised.

Run it on VAL first, with --limit-videos, to check that it works. The TEST
split is run once, after the prediction in NOTES.md ("Stage 6d") has been
committed; the script asks for --confirm-test before it opens TEST.

Data terms: EchoNet-Dynamic may not be redistributed in any part. Per-video
results therefore go to --per-video-dir, which must be outside the repository
(for example C:/data/stage6_eval). Only per-run means go to --summary, which
may be committed.

For each run and video it records the left-ventricle Dice at the ED and the ES
traced frame, and an ejection fraction from the predicted masks and from the
reference masks, both with the same single-plane area-length formula, so that
the formula's own error cancels in the comparison.

Usage:

    python evaluate_echonet.py --root C:/data/echonet_dynamic/EchoNet-Dynamic
        --runs-root C:/data/stage6_weights --split VAL --limit-videos 100
        --per-video-dir C:/data/stage6_eval --summary C:/data/stage6_eval/val_summary.csv
"""

import argparse
import csv
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
for _sub in ("data", "models", "evaluation"):
    sys.path.insert(0, os.path.join(ROOT, _sub))

import numpy as np

import echonet
import evaluate_robustness as R
from metrics import dice_score

LV = 1


def area_length_volume(mask):
    """
    Single-plane area-length volume, 8 A^2 / (3 pi L), in pixel units.
    L is the long axis of the ellipse with the same second moments as the mask.

    Why this formula: it needs one view and one mask, which is all EchoNet
    gives. Its absolute error does not matter here, because the same formula
    is applied to the predicted and to the reference masks.
    """
    rows, cols = np.nonzero(mask)
    if rows.size < 3:
        return 0.0
    eigen = np.linalg.eigvalsh(np.cov(np.stack([cols, rows]).astype(float)))
    length = 4.0 * np.sqrt(max(eigen.max(), 1e-9))
    return 8.0 * rows.size ** 2 / (3.0 * np.pi * length)


def ejection_fraction(ed_mask, es_mask):
    """EF in % from the two masks; NaN when the ED volume is zero."""
    edv, esv = area_length_volume(ed_mask), area_length_volume(es_mask)
    return float("nan") if edv <= 0 else 100.0 * (edv - esv) / edv


def load_videos(root, split, limit=None):
    """
    The videos of one split that have two traced frames, with their model
    inputs and reference masks. Returns (videos, counts): videos is a list of
    dicts, counts says how many were skipped and why.
    """
    rows = echonet.read_file_list(root, split)
    traces = echonet.read_tracings(root)
    counts = {"listed": len(rows), "no_tracing": 0, "not_two_frames": 0,
              "unreadable": 0, "not_112": 0}
    videos = []
    for row in rows:
        if limit and len(videos) >= limit:
            break
        shape = (row["height"], row["width"])
        trace = traces.get(row["name"])
        if trace is None:
            counts["no_tracing"] += 1
            continue
        pair = echonet.ed_and_es(trace, shape)
        if pair is None:
            counts["not_two_frames"] += 1
            continue
        ed_frame, ed_mask, es_frame, es_mask = pair
        try:
            frames = echonet.read_frames(os.path.join(root, "Videos", row["name"]), [ed_frame, es_frame])
        except (OSError, ValueError):
            counts["unreadable"] += 1
            continue
        # Why read the size from the frame: a few videos are not 112 x 112,
        # and the reference mask must match the frame it describes.
        shape = frames[ed_frame].shape[:2]
        if shape != (112, 112):
            counts["not_112"] += 1
            ed_mask = echonet.polygon_mask(trace[ed_frame], shape)
            es_mask = echonet.polygon_mask(trace[es_frame], shape)
        videos.append({"name": row["name"], "shape": shape,
                       "ed_input": echonet.to_model_input(frames[ed_frame]),
                       "es_input": echonet.to_model_input(frames[es_frame]),
                       "ed_mask": ed_mask, "es_mask": es_mask})
    counts["evaluated"] = len(videos)
    return videos, counts


def score_run(model, videos, device, batch_size=16):
    """Per-video rows for one model: Dice at ED and ES, EF predicted and reference."""
    images = np.stack([v[key] for v in videos for key in ("ed_input", "es_input")])
    preds = R.predict(model, images, device, batch_size)
    rows = []
    for i, video in enumerate(videos):
        ed_pred = echonet.to_native((preds[2 * i] == LV).astype(np.uint8), video["shape"])
        es_pred = echonet.to_native((preds[2 * i + 1] == LV).astype(np.uint8), video["shape"])
        rows.append({
            "video": video["name"],
            "dice_ed": float(dice_score(ed_pred, video["ed_mask"], 1)),
            "dice_es": float(dice_score(es_pred, video["es_mask"], 1)),
            "ef_pred": ejection_fraction(ed_pred, es_pred),
            "ef_ref": ejection_fraction(video["ed_mask"], video["es_mask"]),
        })
    return rows


def summarise_run(rows):
    """Means over videos for one run (the only numbers that may be committed)."""
    ed = np.array([r["dice_ed"] for r in rows])
    es = np.array([r["dice_es"] for r in rows])
    both = (ed + es) / 2
    ef_pred = np.array([r["ef_pred"] for r in rows])
    ef_ref = np.array([r["ef_ref"] for r in rows])
    ok = np.isfinite(ef_pred) & np.isfinite(ef_ref)
    return {"n_videos": len(rows),
            "dice_mean": float(both.mean()), "dice_ed": float(ed.mean()), "dice_es": float(es.mean()),
            "dice_ed_sd": float(ed.std(ddof=1)), "dice_es_sd": float(es.std(ddof=1)),
            "dice_es_min": float(es.min()),
            "ef_mae": float(np.abs(ef_pred[ok] - ef_ref[ok]).mean()),
            "ef_corr": float(np.corrcoef(ef_pred[ok], ef_ref[ok])[0, 1])}


def paired_bootstrap(a, b, n_boot=10000, seed=0):
    """Mean of a - b and its 95 % interval, resampling videos (a, b paired by video)."""
    diff = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, diff.size, size=(n_boot, diff.size))].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Stage 6: score the stage 6a models on EchoNet-Dynamic.")
    p.add_argument("--root", required=True, help="folder holding FileList.csv, VolumeTracings.csv, Videos/")
    p.add_argument("--runs-root", nargs="+", required=True)
    p.add_argument("--split", choices=["VAL", "TEST"], default="VAL")
    p.add_argument("--confirm-test", action="store_true",
                   help="required for --split TEST: the prediction in NOTES.md is committed")
    p.add_argument("--per-video-dir", required=True, help="outside the repository")
    p.add_argument("--summary", required=True, help="per-run means (CSV)")
    p.add_argument("--models", nargs="+", default=list(R.DEFAULT_MODELS))
    p.add_argument("--fractions", nargs="+", type=float, default=[1.0, 0.1])
    p.add_argument("--limit-videos", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default="auto")
    return p.parse_args(argv)


def main(argv=None):
    import torch

    args = parse_args(argv)
    if args.split == "TEST" and not args.confirm_test:
        raise SystemExit("--split TEST needs --confirm-test (the prediction must be committed first)")
    # Why: per-video results from EchoNet-Dynamic may not enter the repository.
    if os.path.abspath(args.per_video_dir).startswith(ROOT + os.sep):
        raise SystemExit("--per-video-dir must be outside the repository")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)

    runs = R.find_runs(args.runs_root, models=args.models, fractions=args.fractions)
    if not runs:
        raise SystemExit(f"no runs found under {args.runs_root}")
    start = time.time()
    videos, counts = load_videos(args.root, args.split, args.limit_videos)
    print(f"{args.split}: {counts} | {len(runs)} runs | device {device} | "
          f"loading took {time.time() - start:.0f} s", flush=True)

    os.makedirs(args.per_video_dir, exist_ok=True)
    per_video = {}
    header = ["model", "fraction", "seed", "split", "n_videos", "dice_mean", "dice_ed", "dice_es",
              "dice_ed_sd", "dice_es_sd", "dice_es_min", "ef_mae", "ef_corr"]
    table = []
    for run in runs:
        t0 = time.time()
        rows = score_run(R.load_run(run, device), videos, device, args.batch_size)
        per_video[(run["model"], run["fraction"], run["seed"])] = rows
        R.write_csv(os.path.join(args.per_video_dir, f"{args.split}_{run['run_name']}.csv"),
                    list(rows[0]), [list(r.values()) for r in rows])
        s = summarise_run(rows)
        table.append([run["model"], run["fraction"], run["seed"], args.split]
                     + [round(s[k], 4) if isinstance(s[k], float) else s[k] for k in header[4:]])
        print(f"{run['run_name']}: LV Dice ED {s['dice_ed']:.4f} ES {s['dice_es']:.4f} "
              f"(ES sd {s['dice_es_sd']:.3f}, min {s['dice_es_min']:.3f}) | "
              f"EF MAE {s['ef_mae']:.1f} r {s['ef_corr']:.3f} | {time.time() - t0:.0f} s", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.summary)), exist_ok=True)
    R.write_csv(args.summary, header, table)
    print(f"wrote {args.summary}")

    # The primary comparison of the prediction: PanEcho minus ImageNet, per
    # video mean over the three seeds of each, Dice averaged over ED and ES.
    for fraction in sorted(args.fractions):
        means = {}
        for model in ("convnext_panecho", "convnext_imagenet"):
            seeds = [per_video[k] for k in per_video if k[0] == model and k[1] == fraction]
            if seeds:
                means[model] = np.mean([[(r["dice_ed"] + r["dice_es"]) / 2 for r in rows]
                                        for rows in seeds], axis=0)
        if len(means) == 2:
            d, lo, hi = paired_bootstrap(means["convnext_panecho"], means["convnext_imagenet"])
            print(f"PanEcho - ImageNet at {fraction:g}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}] "
                  f"(LV Dice, mean of ED and ES; {len(videos)} videos)")


if __name__ == "__main__":
    main()
