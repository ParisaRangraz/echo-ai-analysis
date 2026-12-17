"""
convnext_unet.py

ConvNeXt-Tiny encoder with the reverse-attention decoder from pvt_rta.py.

The point of this model is a controlled comparison of *pretraining*: the
encoder architecture and the decoder stay the same, and only the weights the
encoder starts from change.

    weights="imagenet"  supervised on ImageNet-1k (torchvision)
    weights="panecho"   PanEcho image encoder: supervised multi-task training
                        on about one million echocardiography videos (Yale)
    weights="dinov3"    DINOv3, self-supervised on LVD-1689M natural images,
                        distilled into ConvNeXt-Tiny (Meta, loaded through timm)
    weights="none"      random initialisation

Licences of the pretrained weights (none of them is stored in this repository;
each is downloaded from its source at run time):
    PanEcho   CC BY-NC-SA 4.0, non-commercial   github.com/CarDS-Yale/PanEcho
    DINOv3    DINOv3 License                    ai.meta.com/resources/models-and-libraries/dinov3-license

Unlike the PVTv2 models in this project, the input is normalised with the
ImageNet mean and standard deviation, because all three sets of pretrained
weights were trained on inputs normalised that way.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from pvt_rta import DecoderBlock

WEIGHT_CHOICES = ("imagenet", "panecho", "dinov3", "none")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Channels of the four ConvNeXt-Tiny stages, at 1/4, 1/8, 1/16 and 1/32 of the
# input resolution.
STAGE_CHANNELS = (96, 192, 384, 768)


class TorchvisionStages(nn.Module):
    """
    Returns the four stage outputs of a torchvision ConvNeXt.

    torchvision stores the network as eight blocks in `features`: a stem or
    downsampling layer at even positions, a stage at odd positions. The stage
    outputs are therefore the outputs of blocks 1, 3, 5 and 7.
    """

    def __init__(self, features):
        super().__init__()
        self.features = features

    def forward(self, x):
        outputs = []
        for index, block in enumerate(self.features):
            x = block(x)
            if index % 2 == 1:
                outputs.append(x)
        return outputs


def build_encoder(weights, drop_path_rate=0.0):
    """Create the ConvNeXt-Tiny encoder with the requested starting weights."""
    if weights not in WEIGHT_CHOICES:
        raise ValueError(f"unknown weights '{weights}'; choose from {WEIGHT_CHOICES}")

    if weights == "none":
        from torchvision.models import convnext_tiny
        return TorchvisionStages(convnext_tiny(weights=None).features)

    if weights == "imagenet":
        from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny
        model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        return TorchvisionStages(model.features)

    if weights == "panecho":
        # The hub entry point returns PanEcho's ImageEncoder, which wraps a
        # torchvision ConvNeXt in `.model`. Only its convolutional part is
        # kept; the pooling and the 768-value output are not needed here.
        # trust_repo=True answers the "do you trust this repository" prompt,
        # which cannot be answered when the script runs unattended.
        image_encoder = torch.hub.load(
            "CarDS-Yale/PanEcho", "PanEcho",
            image_encoder_only=True, trust_repo=True,
        )
        return TorchvisionStages(image_encoder.model.features)

    # weights == "dinov3"
    # drop_path_rate gives the timm encoder the same stochastic depth that
    # torchvision's ConvNeXt-Tiny uses (0.1, rising linearly over the 18
    # blocks). The timm default is 0, so earlier DINOv3 runs trained without
    # it while the ImageNet and PanEcho arms had it (NOTES.md, stage 5b audit).
    import timm
    return timm.create_model(
        "convnext_tiny.dinov3_lvd1689m", pretrained=True, features_only=True,
        drop_path_rate=drop_path_rate,
    )


class ConvNeXtUNet(nn.Module):
    """ConvNeXt-Tiny encoder + reverse-attention decoder (see pvt_rta.py)."""

    def __init__(self, num_classes=4, weights="imagenet", drop_path_rate=0.0):
        super().__init__()
        self.weights = weights
        # drop_path_rate only reaches the DINOv3 (timm) encoder; see build_encoder.
        self.encoder = build_encoder(weights, drop_path_rate)

        # Stored with the model so they move to the GPU with it; not trained.
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

        ch = STAGE_CHANNELS
        self.dec3 = DecoderBlock(ch[3], ch[2], ch[2])
        self.dec2 = DecoderBlock(ch[2], ch[1], ch[1])
        self.dec1 = DecoderBlock(ch[1], ch[0], ch[0])

        self.final = nn.Sequential(
            nn.Conv2d(ch[0], ch[0] // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(ch[0] // 2),
            nn.ReLU(),
            nn.Conv2d(ch[0] // 2, num_classes, kernel_size=1),
        )

    def forward(self, x):
        input_size = x.shape[-2:]

        # Grayscale in [0, 1] -> 3 channels, then ImageNet normalisation.
        x = x.repeat(1, 3, 1, 1)
        x = (x - self.mean) / self.std

        f1, f2, f3, f4 = self.encoder(x)

        d3 = self.dec3(f4, f3)
        d2 = self.dec2(d3, f2)
        d1 = self.dec1(d2, f1)

        out = self.final(d1)
        return F.interpolate(out, size=input_size, mode="bilinear", align_corners=False)
