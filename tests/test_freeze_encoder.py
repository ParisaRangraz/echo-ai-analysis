"""
test_freeze_encoder.py

Tests for training with a frozen encoder (stage 5d): only the decoder learns.
They use a ConvNeXt model with random weights and a few small made-up images,
so they need no dataset and no download.
"""

import json
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import train


def test_frozen_encoder_is_left_out_of_the_optimiser():
    model = train.build_model("convnext_imagenet", pretrained=False)
    train.freeze_encoder(model)
    assert not any(p.requires_grad for p in model.encoder.parameters())

    optimizer = train.build_optimizer(model, lr=1e-3, encoder_lr=1e-4)
    assert len(optimizer.param_groups) == 1                   # decoder only
    encoder_ids = {id(p) for p in model.encoder.parameters()}
    assert not any(id(p) in encoder_ids for p in optimizer.param_groups[0]["params"])


def test_one_step_changes_the_decoder_but_not_the_frozen_encoder():
    torch.manual_seed(0)
    model = train.build_model("convnext_imagenet", pretrained=False)
    train.freeze_encoder(model)
    optimizer = train.build_optimizer(model, lr=1e-3, encoder_lr=1e-4)
    encoder_before = [p.detach().clone() for p in model.encoder.parameters()]
    decoder_before = model.final[0].weight.detach().clone()

    train.set_train_mode(model, encoder_frozen=True)
    loss = model(torch.rand(2, 1, 64, 64)).mean()
    loss.backward()
    optimizer.step()

    for before, after in zip(encoder_before, model.encoder.parameters()):
        assert torch.equal(before, after)
    assert not torch.equal(decoder_before, model.final[0].weight)


def test_frozen_encoder_stays_in_evaluation_mode_during_training():
    model = train.build_model("convnext_imagenet", pretrained=False)
    train.freeze_encoder(model)
    train.set_train_mode(model, encoder_frozen=True)
    assert model.training                                     # decoder trains
    assert not any(m.training for m in model.encoder.modules())

    train.set_train_mode(model, encoder_frozen=False)         # the usual case is unchanged
    assert all(m.training for m in model.encoder.modules())


def test_freeze_encoder_is_refused_for_the_unet():
    with pytest.raises(SystemExit):
        train.main(["--model", "unet", "--freeze-encoder"])


def write_split(folder, n_patients, rng):
    os.makedirs(folder)
    for patient in range(1, n_patients + 1):
        for view in ("2CH", "4CH"):
            image = rng.random((64, 64), dtype=np.float32)
            mask = rng.integers(0, 4, size=(64, 64)).astype(np.float32)
            np.savez(os.path.join(folder, f"patient{patient:04d}_{view}.npz"), image=image, mask=mask)


def test_training_run_with_frozen_encoder_keeps_the_starting_encoder_weights(tmp_path):
    rng = np.random.default_rng(0)
    write_split(tmp_path / "data" / "training", 2, rng)
    write_split(tmp_path / "data" / "validation", 1, rng)

    train.main(["--model", "convnext_imagenet", "--no-pretrained", "--freeze-encoder",
                "--seed", "0", "--epochs", "1", "--steps-per-epoch", "2", "--batch-size", "2",
                "--data-root", str(tmp_path / "data"), "--out", str(tmp_path / "runs"),
                "--name", "frozen", "--device", "cpu"])

    with open(tmp_path / "runs" / "frozen" / "config.json") as fh:
        config = json.load(fh)
    assert config["freeze_encoder"] is True
    assert 0 < config["n_trainable_parameters"] < config["n_parameters"]

    # The same seed builds the same starting weights; after training, the
    # encoder must still have them and the decoder must not.
    train.set_seed(0)
    start = train.build_model("convnext_imagenet", pretrained=False).state_dict()
    end = torch.load(tmp_path / "runs" / "frozen" / "last.pt", weights_only=True)
    encoder_keys = [k for k in start if k.startswith("encoder.")]
    assert encoder_keys and all(torch.equal(start[k], end[k]) for k in encoder_keys)
    assert not torch.equal(start["final.0.weight"], end["final.0.weight"])
