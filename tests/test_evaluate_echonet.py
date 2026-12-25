"""
test_evaluate_echonet.py

Tests for evaluate_echonet.py (stage 6). They use the made-up dataset of
test_echonet.py and randomly initialised models, so they need neither
EchoNet-Dynamic nor trained weights.
"""

import csv
import os
import sys

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("cv2")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import evaluate_echonet as E
from test_echonet import write_dataset
from test_robustness import write_run


def ellipse(shape, cx, cy, a, b):
    rows, cols = np.mgrid[0:shape[0], 0:shape[1]]
    return ((((cols - cx) / a) ** 2 + ((rows - cy) / b) ** 2) <= 1).astype(np.uint8)


def test_area_length_volume_matches_an_ellipsoid():
    # For an ellipse with half axes a (across) and b (along), area-length gives
    # 8 (pi a b)^2 / (3 pi 2b) = 4/3 pi a^2 b, the volume of the ellipsoid.
    mask = ellipse((200, 200), 100, 100, 20, 50)
    assert E.area_length_volume(mask) == pytest.approx(4 / 3 * np.pi * 20 ** 2 * 50, rel=0.03)
    assert E.area_length_volume(np.zeros((10, 10), np.uint8)) == 0.0


def test_ejection_fraction_is_zero_for_equal_masks_and_known_for_scaled_ones():
    ed = ellipse((200, 200), 100, 100, 20, 50)
    assert E.ejection_fraction(ed, ed) == pytest.approx(0.0, abs=1e-9)
    es = ellipse((200, 200), 100, 100, 15, 45)
    expected = 100 * (1 - (15 ** 2 * 45) / (20 ** 2 * 50))
    assert E.ejection_fraction(ed, es) == pytest.approx(expected, abs=1.5)


def test_paired_bootstrap_interval_contains_the_mean():
    rng = np.random.default_rng(1)
    a = rng.normal(0.9, 0.02, 200)
    b = a - 0.01 + rng.normal(0, 0.005, 200)
    d, lo, hi = E.paired_bootstrap(a, b, n_boot=2000)
    assert lo < d < hi and lo > 0


def test_test_split_needs_confirmation_and_per_video_files_stay_outside_the_repo(tmp_path):
    with pytest.raises(SystemExit):
        E.main(["--root", str(tmp_path), "--runs-root", str(tmp_path), "--split", "TEST",
                "--per-video-dir", str(tmp_path / "pv"), "--summary", str(tmp_path / "s.csv")])
    with pytest.raises(SystemExit):
        E.main(["--root", str(tmp_path), "--runs-root", str(tmp_path), "--split", "VAL",
                "--per-video-dir", os.path.join(E.ROOT, "results", "x"),
                "--summary", str(tmp_path / "s.csv")])


def test_main_scores_every_run_and_writes_means_only_to_the_summary(tmp_path):
    root = tmp_path / "ds"
    write_dataset(str(root), n_videos=4)
    # write_dataset marks the last video TEST and the rest TRAIN; make two of them VAL.
    path = root / "FileList.csv"
    rows = list(csv.reader(open(path)))
    for row in rows[1:3]:
        row[-1] = "VAL"
    with open(path, "w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    write_run(str(tmp_path / "runs" / "unet_s0"), "unet")
    write_run(str(tmp_path / "runs" / "unet_s1"), "unet", seed=1)
    summary = tmp_path / "out" / "summary.csv"

    E.main(["--root", str(root), "--runs-root", str(tmp_path / "runs"), "--split", "VAL",
            "--per-video-dir", str(tmp_path / "pv"), "--summary", str(summary),
            "--models", "unet", "--device", "cpu"])

    with open(summary) as fh:
        table = list(csv.DictReader(fh))
    assert [(r["seed"], r["n_videos"]) for r in table] == [("0", "2"), ("1", "2")]
    assert "video" not in table[0]                     # no per-video column in the summary
    per_video = sorted(os.listdir(tmp_path / "pv"))
    assert len(per_video) == 2
    with open(tmp_path / "pv" / per_video[0]) as fh:
        assert len(list(csv.DictReader(fh))) == 2
