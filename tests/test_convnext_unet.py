"""
test_convnext_unet.py

Structure tests for the ConvNeXt-Tiny segmentation model. They build the model
with random weights, so they need no dataset, no download and no GPU.
"""

import os
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "models"))

from convnext_unet import STAGE_CHANNELS, ConvNeXtUNet, build_encoder


def test_encoder_returns_four_stages_with_expected_shapes():
    encoder = build_encoder("none").eval()
    with torch.no_grad():
        stages = encoder(torch.rand(1, 3, 256, 256))
    assert [tuple(s.shape) for s in stages] == [
        (1, 96, 64, 64), (1, 192, 32, 32), (1, 384, 16, 16), (1, 768, 8, 8),
    ]
    assert tuple(s.shape[1] for s in stages) == STAGE_CHANNELS


def test_output_has_one_score_map_per_class_at_input_size():
    model = ConvNeXtUNet(num_classes=4, weights="none").eval()
    with torch.no_grad():
        out = model(torch.rand(2, 1, 256, 256))
    assert tuple(out.shape) == (2, 4, 256, 256)


def test_model_exposes_encoder_for_the_two_learning_rates():
    # train.py gives model.encoder its own, lower learning rate.
    model = ConvNeXtUNet(weights="none")
    encoder_params = sum(p.numel() for p in model.encoder.parameters())
    total_params = sum(p.numel() for p in model.parameters())
    assert 27_000_000 < encoder_params < 29_000_000
    assert encoder_params < total_params


def test_unknown_weights_are_rejected():
    with pytest.raises(ValueError):
        ConvNeXtUNet(weights="something-else")


def drop_path_rates(module):
    """Stochastic-depth probabilities of the timm DropPath layers inside a module."""
    return [float(m.drop_prob) for m in module.modules() if type(m).__name__ == "DropPath"]


def test_drop_path_rate_reaches_the_dinov3_encoder(monkeypatch):
    # Stage 5e: the DINOv3 (timm) encoder must be able to train with the same
    # stochastic depth as the torchvision encoders. The real builder downloads
    # the pretrained weights; here the download is switched off so the test
    # needs no network, and everything else goes through the real code.
    timm = pytest.importorskip("timm")
    real_create = timm.create_model

    def create_without_download(name, pretrained=True, **kwargs):
        return real_create(name, pretrained=False, **kwargs)

    monkeypatch.setattr(timm, "create_model", create_without_download)

    with_rate = drop_path_rates(build_encoder("dinov3", drop_path_rate=0.1))
    assert with_rate and max(with_rate) == pytest.approx(0.1)

    default = drop_path_rates(build_encoder("dinov3"))
    assert not [rate for rate in default if rate > 0]      # earlier runs: none


def test_drop_path_rate_is_refused_for_other_models():
    # The option only acts on the DINOv3 encoder; with any other model it would
    # be recorded in config.json without having been applied.
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    import train
    with pytest.raises(SystemExit):
        train.main(["--model", "unet", "--drop-path-rate", "0.1"])
