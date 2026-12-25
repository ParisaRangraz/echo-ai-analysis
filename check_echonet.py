"""
check_echonet.py

Checks on the EchoNet-Dynamic TRAIN or VAL split that must pass before any
model is scored on its TEST split (stage 6). No model is involved, and the TEST
split cannot be selected here.

What it answers, using the reference tracings only:

1. Are the reference masks built correctly? If they are, the ejection fraction
   estimated from the two traced areas follows the EF given in FileList.csv.
2. Does the left ventricle sit and lean the same way as in CAMUS? If one
   dataset is the mirror image of the other, a model trained on CAMUS would
   fail for a reason that has nothing to do with its encoder.
3. Can the traced frames be read from the videos, and how bright are they
   compared with the CAMUS images the models were trained on?

Everything printed is a count, a mean or a correlation. Nothing per video is
written anywhere.

Usage:

    python check_echonet.py --root C:/data/echonet_dynamic/EchoNet-Dynamic --split TRAIN
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "data"))

import numpy as np

import echonet


def mask_geometry(mask):
    """
    Where a mask sits and how it leans, in units that do not depend on the
    image size: area as a share of the image, centre of mass as a share of the
    width and height, and the tilt of the long axis in degrees from vertical
    (positive when the upper end leans to the right).
    """
    rows, cols = np.nonzero(mask)
    height, width = mask.shape
    centred = np.stack([cols - cols.mean(), rows - rows.mean()])
    values, vectors = np.linalg.eigh(np.cov(centred))
    axis = vectors[:, np.argmax(values)]          # direction of the long axis (x, y)
    if axis[1] > 0:                                # make it point upwards (smaller row)
        axis = -axis
    return {"area": rows.size / mask.size,
            "x": cols.mean() / (width - 1),
            "y": rows.mean() / (height - 1),
            "tilt": float(np.degrees(np.arctan2(axis[0], -axis[1])))}


def describe(label, geometries):
    """One printed line of means and spreads for a list of mask_geometry results."""
    if not geometries:
        print(f"{label:<22} no masks")
        return
    area, x, y, tilt = (np.array([g[key] for g in geometries]) for key in ("area", "x", "y", "tilt"))
    print(f"{label:<22} n {len(geometries):>5} | area {area.mean():.3f} +/- {area.std():.3f} | "
          f"centre x {x.mean():.3f} +/- {x.std():.3f} (left of middle in {100 * (x < 0.5).mean():.0f} %) | "
          f"centre y {y.mean():.3f} | tilt {tilt.mean():+.1f} +/- {tilt.std():.1f} deg "
          f"(leans right in {100 * (tilt > 0).mean():.0f} %)")


def camus_geometry(camus_root, phase):
    """Geometry of the CAMUS 4CH left-ventricle masks (class 1) in the training cache."""
    folder = os.path.join(camus_root, "training")
    suffix = "_4CH_ES.npz" if phase == "ES" else "_4CH.npz"
    geometries, brightness = [], []
    for name in sorted(os.listdir(folder)):
        if not name.endswith(suffix):
            continue
        data = np.load(os.path.join(folder, name))
        lv = data["mask"] == 1
        if lv.any():
            geometries.append(mask_geometry(lv))
        brightness.append(float(data["image"].mean()))
    return geometries, brightness


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Checks on EchoNet-Dynamic before the test split is used.")
    p.add_argument("--root", required=True, help="folder holding FileList.csv, VolumeTracings.csv, Videos/")
    # Why no TEST here: the test split is looked at once, by the evaluation
    # script, after the predictions have been written down.
    p.add_argument("--split", choices=["TRAIN", "VAL"], default="TRAIN")
    p.add_argument("--camus-root", default=os.path.join(ROOT, "data", "processed_edes"))
    p.add_argument("--read-videos", type=int, default=50,
                   help="how many videos to open to check that the traced frames can be read")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    rows = echonet.read_file_list(args.root, args.split)
    traces = echonet.read_tracings(args.root)
    print(f"{args.split}: {len(rows)} videos in FileList.csv")

    sizes = {}
    ed_geometry, es_geometry, area_ef, listed_ef, usable = [], [], [], [], []
    no_trace = not_two = ed_listed_first = 0
    for row in rows:
        sizes[(row["height"], row["width"])] = sizes.get((row["height"], row["width"]), 0) + 1
        trace = traces.get(row["name"])
        if trace is None:
            no_trace += 1
            continue
        pair = echonet.ed_and_es(trace, (row["height"], row["width"]))
        if pair is None or pair[1].sum() == 0 or pair[3].sum() == 0:
            not_two += 1
            continue
        ed_frame, ed_mask, es_frame, es_mask = pair
        ed_listed_first += int(next(iter(trace)) == ed_frame)
        ed_geometry.append(mask_geometry(ed_mask))
        es_geometry.append(mask_geometry(es_mask))
        # Why the power 1.5: for a shape that keeps its proportions, volume
        # goes with area to the power 3/2. It is a rough estimate, used only to
        # see whether the masks follow the listed EF.
        area_ef.append(100.0 * (1.0 - (es_mask.sum() / ed_mask.sum()) ** 1.5))
        listed_ef.append(row["ef"])
        usable.append((row["name"], ed_frame, es_frame, (row["height"], row["width"])))

    print(f"frame sizes (height, width): {sizes}")
    print(f"usable (two traced frames): {len(usable)} | no tracing: {no_trace} | "
          f"not exactly two traced frames or an empty mask: {not_two}")
    if not usable:
        raise SystemExit("no usable videos")
    print(f"the larger traced frame is listed first in the file in "
          f"{100 * ed_listed_first / len(usable):.1f} % of videos")
    area_ef, listed_ef = np.array(area_ef), np.array(listed_ef)
    print(f"EF from the two traced areas vs EF in FileList.csv: correlation "
          f"{np.corrcoef(area_ef, listed_ef)[0, 1]:.3f}; means {area_ef.mean():.1f} and {listed_ef.mean():.1f}")

    print("\nLeft-ventricle mask geometry (share of image; tilt from vertical):")
    describe("EchoNet ED", ed_geometry)
    describe("EchoNet ES", es_geometry)
    camus_brightness = []
    if os.path.isdir(os.path.join(args.camus_root, "training")):
        for phase in ("ED", "ES"):
            geometries, brightness = camus_geometry(args.camus_root, phase)
            describe(f"CAMUS 4CH {phase}", geometries)
            camus_brightness.extend(brightness)
    else:
        print(f"(no CAMUS cache at {args.camus_root}; comparison skipped)")

    opened, failed, brightness, shapes = 0, 0, [], set()
    for name, ed_frame, es_frame, shape in usable[:args.read_videos]:
        try:
            frames = echonet.read_frames(os.path.join(args.root, "Videos", name), [ed_frame, es_frame])
        except (OSError, ValueError):
            failed += 1
            continue
        opened += 1
        for frame in frames.values():
            shapes.add(frame.shape)
            brightness.append(float(echonet.to_model_input(frame).mean()))
    print(f"\nvideos opened: {opened} | failed: {failed} | frame shapes read: {sorted(shapes)}")
    if brightness:
        print(f"mean brightness of the model input: EchoNet {np.mean(brightness):.3f} +/- {np.std(brightness):.3f}"
              + (f" | CAMUS {np.mean(camus_brightness):.3f} +/- {np.std(camus_brightness):.3f}"
                 if camus_brightness else ""))


if __name__ == "__main__":
    main()
