"""
test_robustness.py

Tests for evaluate_robustness.py (stage 5b). They use made-up images and
randomly initialised models, so they need no dataset and no download.
"""

import csv
import json
import os
import sys

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("scipy")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

import evaluate_robustness as R
import train


def fake_image(seed):
    """A 256 x 256 sector with a dark cavity, a wall and an atrium, plus speckle."""
    rng = np.random.default_rng(seed)
    depth, angle = R.P.depth_and_angle()
    inside = (depth <= 1.0) & (np.abs(angle) <= 32.0) & (depth > 0.01)
    rows, cols = np.mgrid[0:256, 0:256]
    shift = 6 * seed
    cavity = ((rows - 110) / 55.0) ** 2 + ((cols - 128 - shift) / 28.0) ** 2 <= 1.0
    outer = ((rows - 110) / 68.0) ** 2 + ((cols - 128 - shift) / 40.0) ** 2 <= 1.0
    atrium = ((rows - 205) / 22.0) ** 2 + ((cols - 128) / 26.0) ** 2 <= 1.0
    mask = np.zeros((256, 256), dtype=np.float32)
    mask[outer] = 2
    mask[cavity] = 1
    mask[atrium & ~outer] = 3
    mask[~inside] = 0
    image = np.full((256, 256), 0.35, dtype=np.float32)
    image[mask == 2] = 0.45
    image[mask == 1] = 0.22
    image += 0.05 * rng.standard_normal(image.shape).astype(np.float32)
    image = np.clip(image, 0.02, 0.98)
    image[~inside] = 0.0
    return image, mask


def write_validation(folder, n_patients=2):
    os.makedirs(folder)
    seed = 0
    for patient in range(1, n_patients + 1):
        for view in ("2CH", "4CH"):
            image, mask = fake_image(seed)
            np.savez(os.path.join(folder, f"patient{patient:04d}_{view}.npz"), image=image, mask=mask)
            seed += 1


def write_run(folder, model_name, seed=0, fraction=1.0, subset_seed=0, epochs=30):
    os.makedirs(folder)
    torch.manual_seed(seed)
    model = R.build_skeleton(model_name)
    torch.save(model.state_dict(), os.path.join(folder, "last.pt"))
    with open(os.path.join(folder, "config.json"), "w") as fh:
        json.dump({"model": model_name, "seed": seed, "train_fraction": fraction,
                   "subset_seed": subset_seed, "epochs": epochs,
                   "run_name": os.path.basename(folder)}, fh)


def touch_run(folder, **config):
    """A run folder with an empty last.pt: enough for find_runs, which reads only config.json."""
    os.makedirs(folder)
    open(os.path.join(folder, "last.pt"), "wb").close()
    with open(os.path.join(folder, "config.json"), "w") as fh:
        json.dump(config, fh)


def test_find_runs_applies_the_filters(tmp_path):
    touch_run(tmp_path / "a" / "unet_s0", model="unet", seed=0, train_fraction=1.0, epochs=30)
    touch_run(tmp_path / "a" / "unet_s1", model="unet", seed=1, train_fraction=0.1, epochs=30)
    touch_run(tmp_path / "b" / "unet_f25", model="unet", seed=0, train_fraction=0.25, epochs=30)
    touch_run(tmp_path / "b" / "unet_sub1", model="unet", seed=0, train_fraction=0.1,
              subset_seed=1, epochs=30)
    touch_run(tmp_path / "b" / "unet_e40", model="unet", seed=2, train_fraction=1.0, epochs=40)
    touch_run(tmp_path / "b" / "pvt", model="pvt", seed=0, train_fraction=1.0, epochs=30)
    runs = R.find_runs([str(tmp_path)])
    assert [(r["model"], r["fraction"], r["seed"]) for r in runs] == [("unet", 0.1, 1), ("unet", 1.0, 0)]


def test_find_runs_refuses_two_runs_for_the_same_cell(tmp_path):
    touch_run(tmp_path / "a" / "x", model="unet", seed=0, train_fraction=1.0, epochs=30)
    touch_run(tmp_path / "b" / "y", model="unet", seed=0, train_fraction=1.0, epochs=30)
    with pytest.raises(SystemExit):
        R.find_runs([str(tmp_path)])


def test_score_is_nan_when_the_reference_lacks_the_structure():
    target = np.zeros((8, 8), dtype=np.uint8)
    target[:4] = 1
    pred = target.copy()
    pred[6:] = 3                              # predicts an atrium that is not in the reference
    row = R.score(pred, target)
    assert row["lv"] == 1.0
    assert np.isnan(row["myo"]) and np.isnan(row["la"])


def test_summary_pairs_each_seed_with_its_own_unchanged_score():
    rows = []
    for seed, clean, changed in [(0, 0.90, 0.80), (1, 0.80, 0.60)]:
        for view in ("4CH", "2CH"):
            for condition, level, value in [("none", 0, clean), ("gain", 6, changed)]:
                rows.append({"model": "unet", "fraction": 1.0, "seed": seed, "condition": condition,
                             "level": level, "view": view, "lv": value, "myo": value, "la": value})
    summary = {(s["condition"], s["level"]): s for s in R.summarise(rows)}
    assert summary[("none", 0)]["mean"] == pytest.approx(0.85)
    assert summary[("none", 0)]["drop"] == pytest.approx(0.0)
    assert summary[("gain", 6)]["mean"] == pytest.approx(0.70)
    assert summary[("gain", 6)]["drop"] == pytest.approx(0.15)          # mean of 0.10 and 0.20
    assert summary[("gain", 6)]["drop_sd"] == pytest.approx(np.std([0.10, 0.20], ddof=1))
    assert summary[("gain", 6)]["n_seeds"] == 2


def test_every_image_keeps_its_own_seed_and_the_originals_are_untouched(tmp_path):
    write_validation(tmp_path / "validation")
    samples = R.load_validation(str(tmp_path / "validation"))
    before = [(image.copy(), mask.copy()) for _, image, mask in samples]
    data, clip_rows = R.build_conditions(samples, [("shadow", 20), ("imaging_depth", 0.7)])
    for (_, image, mask), (image0, mask0) in zip(samples, before):
        assert np.array_equal(image, image0) and np.array_equal(mask, mask0)
    assert np.array_equal(data[R.CLEAN][0], np.stack([b[0] for b in before]))
    for index, (_, image, mask) in enumerate(samples):
        expected, _ = R.P.apply("shadow", 20, image, mask, seed=index)
        assert np.array_equal(data[("shadow", 20)][0][index], expected)
    # the geometric change moved the mask together with the image
    assert not np.array_equal(data[("imaging_depth", 0.7)][1], data[R.CLEAN][1])
    assert len(clip_rows) == 3 * len(samples)


@pytest.mark.parametrize("model_name", ["unet", "convnext_imagenet", "convnext_dinov3"])
def test_saved_weights_load_strictly_into_the_skeleton(tmp_path, model_name):
    if model_name.startswith("convnext"):
        pytest.importorskip("torchvision")
        pytest.importorskip("timm")
    write_run(tmp_path / "run", model_name)
    run = {"model": model_name, "weights": str(tmp_path / "run" / "last.pt")}
    model = R.load_run(run, torch.device("cpu"))
    assert not model.training
    out = R.predict(model, np.zeros((1, 64, 64), dtype=np.float32), torch.device("cpu"))
    assert out.shape == (1, 64, 64)


def test_end_to_end_matches_train_evaluate_on_unchanged_images(tmp_path):
    write_validation(tmp_path / "data" / "validation")
    for seed in (0, 1):
        write_run(tmp_path / "runs" / f"unet_s{seed}", "unet", seed=seed)
    out = tmp_path / "out"
    summary = R.main(["--runs-root", str(tmp_path / "runs"), "--data-root", str(tmp_path / "data"),
                      "--out", str(out), "--models", "unet", "--fractions", "1.0",
                      "--only", "gain", "sector_width", "--device", "cpu"])

    for name in ("runs_used.csv", "clip_stats.csv", "per_image.csv", "summary.csv"):
        assert (out / name).exists()
    with open(out / "per_image.csv") as fh:
        rows = list(csv.DictReader(fh))
    n_conditions = 1 + 4 + 2                     # none, four gains, two sector widths
    assert len(rows) == 2 * n_conditions * 4     # runs x conditions x images

    # "none" must reproduce the number train.py reports for the same weights
    model = train.build_model("unet", pretrained=False)
    model.load_state_dict(torch.load(tmp_path / "runs" / "unet_s0" / "last.pt", weights_only=True))
    expected = train.evaluate(model, str(tmp_path / "data" / "validation"), torch.device("cpu"))["mean"]
    seed0 = [{"view": r["view"], "lv": float(r["lv"]), "myo": float(r["myo"]), "la": float(r["la"])}
             for r in rows if r["seed"] == "0" and r["condition"] == "none"]
    assert R.mean_dice(seed0)[0] == pytest.approx(expected, abs=2e-4)   # CSV keeps 4 decimals

    cells = {(s["condition"], s["level"]) for s in summary}
    assert ("none", 0) in cells and ("gain", -12) in cells and ("sector_width", 0.7) in cells
    assert all(s["n_seeds"] == 2 for s in summary)
