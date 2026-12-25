"""
test_phases.py

Tests for evaluate_phases.py (stage 6: ED and ES Dice on the CAMUS validation
split). They use made-up images and a randomly initialised model, so they need
no dataset and no download.
"""

import csv
import os
import sys

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("scipy")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

import evaluate_phases as E
import evaluate_robustness as R
import train
from test_robustness import fake_image, write_run


def write_validation_with_phases(folder, n_patients=2):
    os.makedirs(folder)
    seed = 0
    for patient in range(1, n_patients + 1):
        for view in ("2CH", "4CH"):
            for suffix in ("", "_ES"):
                image, mask = fake_image(seed)
                np.savez(os.path.join(folder, f"patient{patient:04d}_{view}{suffix}.npz"),
                         image=image, mask=mask)
                seed += 1


def test_phase_and_view_are_read_from_the_file_name():
    assert E.phase_of("patient0001_4CH.npz") == "ED"
    assert E.phase_of("patient0001_4CH_ES.npz") == "ES"
    assert E.view_of("patient0001_4CH.npz") == "4CH"
    assert E.view_of("patient0001_2CH_ES.npz") == "2CH"


class IntensityModel(torch.nn.Module):
    """
    A stand-in for a trained model: dark pixels are called cavity (1), bright
    ones wall (2), the rest background. It gives Dice values that are neither 0
    nor 1 and differ from image to image, which a randomly initialised network
    does not (it predicts one class everywhere, so every Dice is 0).
    """

    def forward(self, x):
        image = x[:, 0]
        logits = torch.zeros(x.shape[0], 4, *image.shape[1:])
        logits[:, 1] = (image < 0.30).float() * (image > 0.0).float()
        logits[:, 2] = (image > 0.40).float()
        logits[:, 0] = 0.5
        return logits


def test_ed_row_equals_the_training_log_definition_and_es_is_separate(tmp_path):
    val_dir = str(tmp_path / "validation")
    write_validation_with_phases(val_dir)
    model, device = IntensityModel(), torch.device("cpu")

    rows = {row["phase"]: row for row in E.evaluate_run(model, R.load_validation(val_dir), device)}
    assert rows["ED"]["n_images"] == 4 and rows["ES"]["n_images"] == 4

    # Why: train.evaluate sees only the ED files (its view filter does not match
    # the "_ES" names), so the ED row here must be the number training logs.
    logged = train.evaluate(model, val_dir, device)
    assert logged["4CH_n"] == 2 and logged["2CH_n"] == 2
    assert 0.05 < logged["mean"] < 0.95
    assert rows["ED"]["mean3"] == pytest.approx(logged["mean"], abs=1e-6)
    assert rows["ED"]["lv"] == pytest.approx((logged["4CH_lv"] + logged["2CH_lv"]) / 2, abs=1e-6)
    # The fake ES images differ from the ED ones, so the two rows must differ.
    assert rows["ES"]["mean3"] != pytest.approx(rows["ED"]["mean3"], abs=1e-6)
    # Spread and worst image of the left ventricle, per phase.
    for phase in ("ED", "ES"):
        assert rows[phase]["lv_sd"] > 0
        assert rows[phase]["lv_min"] < rows[phase]["lv"]


def test_main_writes_one_row_per_run_and_phase(tmp_path):
    data_root = tmp_path / "data"
    write_validation_with_phases(str(data_root / "validation"))
    write_run(str(tmp_path / "runs" / "unet_s0"), "unet")
    write_run(str(tmp_path / "runs" / "unet_s1"), "unet", seed=1)
    out = tmp_path / "out" / "phases.csv"

    E.main(["--runs-root", str(tmp_path / "runs"), "--data-root", str(data_root),
            "--out", str(out), "--models", "unet", "--device", "cpu"])

    with open(out) as fh:
        rows = list(csv.DictReader(fh))
    assert [(r["seed"], r["phase"], r["n_images"]) for r in rows] == [
        ("0", "ED", "4"), ("0", "ES", "4"), ("1", "ED", "4"), ("1", "ES", "4")]
    assert "lv_sd" in rows[0] and "lv_min" in rows[0]
