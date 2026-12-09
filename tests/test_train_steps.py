"""
test_train_steps.py

Tests for training with a fixed number of optimiser steps per epoch, which the
label-fraction experiments use so that every run trains for the same length.
The end-to-end test uses a few small made-up images, so it needs no dataset.
"""

import csv
import json
import os
import sys

import numpy as np
import pytest

pytest.importorskip("torch")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import train


def test_cycle_restarts_the_loader_when_it_runs_out():
    batches = train.cycle([1, 2, 3])
    assert [next(batches) for _ in range(7)] == [1, 2, 3, 1, 2, 3, 1]


def test_cycle_rejects_an_empty_loader():
    with pytest.raises(ValueError):
        next(train.cycle([]))


def write_split(folder, n_patients, rng):
    os.makedirs(folder)
    for patient in range(1, n_patients + 1):
        for view in ("2CH", "4CH"):
            image = rng.random((64, 64), dtype=np.float32)
            mask = rng.integers(0, 4, size=(64, 64)).astype(np.float32)
            np.savez(os.path.join(folder, f"patient{patient:04d}_{view}.npz"),
                     image=image, mask=mask)


def test_fixed_steps_per_epoch_are_used_and_recorded(tmp_path):
    rng = np.random.default_rng(0)
    data_root = tmp_path / "processed"
    write_split(str(data_root / "training"), 4, rng)      # 8 samples
    write_split(str(data_root / "validation"), 2, rng)

    # Half of the patients = 4 samples = 2 batches per pass, but 5 steps per
    # epoch are asked for, so the loader has to be restarted inside an epoch.
    train.main([
        "--model", "unet", "--train-fraction", "0.5", "--epochs", "2",
        "--steps-per-epoch", "5", "--batch-size", "2", "--device", "cpu",
        "--data-root", str(data_root), "--out", str(tmp_path / "runs"), "--name", "tiny",
    ])

    run_dir = tmp_path / "runs" / "tiny"
    config = json.loads((run_dir / "config.json").read_text())
    assert config["n_train_patients"] == 2
    assert config["steps_per_epoch_used"] == 5

    with open(run_dir / "metrics.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert [row["epoch"] for row in rows] == ["1", "2"]


def test_default_is_one_pass_over_the_training_samples(tmp_path):
    rng = np.random.default_rng(1)
    data_root = tmp_path / "processed"
    write_split(str(data_root / "training"), 4, rng)      # 8 samples -> 4 batches of 2
    write_split(str(data_root / "validation"), 2, rng)

    train.main([
        "--model", "unet", "--epochs", "1", "--batch-size", "2", "--device", "cpu",
        "--data-root", str(data_root), "--out", str(tmp_path / "runs"), "--name", "tiny",
    ])
    config = json.loads((tmp_path / "runs" / "tiny" / "config.json").read_text())
    assert config["steps_per_epoch_used"] == 4
