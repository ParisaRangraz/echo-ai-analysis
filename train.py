"""
train.py

One parameterised training script for every segmentation model in the project.

It replaces the practice of editing a script to switch model, and adds what the
earlier scripts did not have: a random seed, a patient-level training fraction,
GPU support, and a validation score recorded after every epoch.

Defaults reproduce the earlier scripts: 15 epochs, batch size 8, CrossEntropy +
Dice loss, Adam at 1e-3 for the U-Net, and 1e-4 (pretrained encoder) / 1e-3
(decoder) for the PVTv2 models, on ED frames from both views.

Examples
    python train.py --model unet
    python train.py --model pvt_rta --seed 2 --train-fraction 0.25
    python train.py --model convnext_panecho --epochs 30
    python train.py --model unet --train-fraction 0.1 --epochs 30 --steps-per-epoch 100
    python train.py --model unet --eval-only --weights models/unet_ed_both_views.pt

Each run writes to runs/<name>/:
    config.json    every setting, the code version and the selected patients
    metrics.csv    training loss and validation Dice after each epoch
    final.json     validation Dice of the last-epoch and best-epoch weights
    last.pt        weights after the final epoch (what the earlier scripts saved)
    best.pt        weights of the epoch with the highest mean validation Dice

Only the training and validation splits are read. The test split is not
touched by this script.
"""

import argparse
import csv
import json
import os
import random
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
for _sub in ("data", "models", "evaluation"):
    sys.path.insert(0, os.path.join(ROOT, _sub))

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

from dataset import CamusDataset
from losses import CombinedLoss
from metrics import dice_score
from subsets import indices_for_patients, select_patients

MODEL_NAMES = ("unet", "pvt", "pvt_rta", "pvt_rta_transformer",
               "convnext_imagenet", "convnext_panecho", "convnext_dinov3")
CLASS_NAMES = {1: "lv", 2: "myo", 3: "la"}
VIEWS = ("4CH", "2CH")


def build_model(name, pretrained=True, drop_path_rate=0.0):
    """Construct a model by name. Imports are local so unused ones cost nothing."""
    if name == "unet":
        from unet import UNet
        return UNet(num_classes=4)
    if name == "pvt":
        from pvt_unet import PVTUNet
        return PVTUNet(num_classes=4, pretrained=pretrained)
    if name == "pvt_rta":
        from pvt_rta import PVTReverseAttentionUNet
        return PVTReverseAttentionUNet(num_classes=4, pretrained=pretrained)
    if name == "pvt_rta_transformer":
        from pvt_rta_transformer import PVTRTAUNet
        return PVTRTAUNet(num_classes=4, pretrained=pretrained)
    if name.startswith("convnext_"):
        # Same ConvNeXt-Tiny encoder and decoder; only the starting weights differ.
        from convnext_unet import ConvNeXtUNet
        weights = name.split("_", 1)[1] if pretrained else "none"
        return ConvNeXtUNet(num_classes=4, weights=weights, drop_path_rate=drop_path_rate)
    raise ValueError(f"unknown model '{name}'; choose from {MODEL_NAMES}")


def build_optimizer(model, lr, encoder_lr):
    """
    One learning rate for a model trained from scratch; two for a model with a
    pretrained encoder, so the pretrained features are updated gently while the
    randomly initialised decoder learns at the full rate.
    """
    encoder = getattr(model, "encoder", None)
    if encoder is None:
        return optim.Adam(model.parameters(), lr=lr)
    encoder_ids = {id(p) for p in encoder.parameters()}
    decoder_params = [p for p in model.parameters() if id(p) not in encoder_ids]
    # A frozen encoder has no trainable parameters; then only the decoder is optimised.
    encoder_params = [p for p in encoder.parameters() if p.requires_grad]
    if not encoder_params:
        return optim.Adam(decoder_params, lr=lr)
    return optim.Adam([
        {"params": encoder_params, "lr": encoder_lr},
        {"params": decoder_params, "lr": lr},
    ])


def freeze_encoder(model):
    """
    Stop the encoder from learning: its weights keep the values they were
    pretrained with, and only the decoder is trained. Used to compare what the
    pretrained features are worth as they are (stage 5d).
    """
    encoder = getattr(model, "encoder", None)
    if encoder is None:
        raise SystemExit("--freeze-encoder needs a model with a pretrained encoder")
    for parameter in encoder.parameters():
        parameter.requires_grad = False
    encoder.eval()


def set_train_mode(model, encoder_frozen):
    """
    Put the model in training mode at the start of an epoch.

    model.train() alone would also switch stochastic depth back on inside the
    encoder. A frozen encoder must behave the same at every step, and the same
    for all three sets of weights (the DINOv3 encoder has no stochastic depth
    by default, the other two have), so it is kept in evaluation mode.
    """
    model.train()
    if encoder_frozen:
        model.encoder.eval()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cycle(loader):
    """
    Yield batches from a loader without end, starting a new pass (and so a new
    shuffle) each time the loader runs out. Used when an epoch is defined as a
    fixed number of optimiser steps instead of one pass over the data.
    """
    while True:
        yielded = False
        for batch in loader:
            yielded = True
            yield batch
        if not yielded:
            raise ValueError("the training loader produced no batches")


def pick_device(requested):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def code_version():
    """Current git commit, or None when git is unavailable (for example on Kaggle)."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


@torch.no_grad()
def evaluate(model, split_dir, device, batch_size=8):
    """
    Dice per structure on one split, separately for each view.

    Returns a flat dict such as {"4CH_lv": 0.947, "4CH_lv_std": 0.031, ...,
    "mean": 0.90}. "mean" is the average over the three structures and both
    views, and is the number used to choose the best epoch.
    """
    model.eval()
    result = {}
    means = []
    for view in VIEWS:
        dataset = CamusDataset(split_dir, view=view)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        scores = {c: [] for c in CLASS_NAMES}
        for images, masks in loader:
            preds = model(images.to(device)).argmax(dim=1).cpu().numpy()
            targets = masks.squeeze(1).long().numpy()
            for p, t in zip(preds, targets):
                for c in CLASS_NAMES:
                    scores[c].append(dice_score(p, t, c))
        for c, name in CLASS_NAMES.items():
            arr = np.array(scores[c], dtype=float)
            result[f"{view}_{name}"] = float(arr.mean())
            result[f"{view}_{name}_std"] = float(arr.std())
            means.append(arr.mean())
        result[f"{view}_n"] = len(dataset)
    result["mean"] = float(np.mean(means))
    return result


def format_scores(scores):
    parts = []
    for view in VIEWS:
        cells = " ".join(f"{name}={scores[f'{view}_{name}']:.3f}" for name in CLASS_NAMES.values())
        parts.append(f"{view}: {cells}")
    return " | ".join(parts) + f" | mean={scores['mean']:.4f}"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train or evaluate a segmentation model on CAMUS.")
    p.add_argument("--model", choices=MODEL_NAMES, required=True)
    p.add_argument("--train-fraction", type=float, default=1.0,
                   help="share of training patients to use, in (0, 1]")
    p.add_argument("--subset-seed", type=int, default=0,
                   help="fixes which patients a fraction selects; subsets are nested per seed")
    p.add_argument("--seed", type=int, default=0, help="weight initialisation and batch order")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--steps-per-epoch", type=int, default=None,
                   help="optimiser steps counted as one epoch; default is one pass over the "
                        "training samples. Set it to keep the amount of training equal "
                        "across training fractions")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--encoder-lr", type=float, default=1e-4,
                   help="learning rate of a pretrained encoder")
    p.add_argument("--drop-path-rate", type=float, default=0.0,
                   help="stochastic depth for the DINOv3 (timm) encoder; 0.1 matches what the "
                        "torchvision ImageNet and PanEcho encoders already use. Default 0 keeps "
                        "the earlier DINOv3 runs reproducible")
    p.add_argument("--freeze-encoder", action="store_true",
                   help="keep the pretrained encoder fixed and train only the decoder "
                        "(the usual protocol for comparing foundation models)")
    p.add_argument("--no-pretrained", action="store_true",
                   help="start the PVTv2 encoder from random weights")
    p.add_argument("--data-root", default=os.path.join(ROOT, "data", "processed"),
                   help="folder holding the training/ and validation/ caches")
    p.add_argument("--out", default=os.path.join(ROOT, "runs"))
    p.add_argument("--name", default=None, help="run folder name; built from the settings if omitted")
    p.add_argument("--device", default="auto", help="auto, cpu or cuda")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--eval-only", action="store_true",
                   help="evaluate --weights on validation and exit")
    p.add_argument("--weights", default=None, help="state dict to evaluate with --eval-only")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    device = pick_device(args.device)
    train_dir = os.path.join(args.data_root, "training")
    val_dir = os.path.join(args.data_root, "validation")

    if args.eval_only:
        if not args.weights:
            raise SystemExit("--eval-only needs --weights")
        model = build_model(args.model, pretrained=False).to(device)
        model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
        scores = evaluate(model, val_dir, device, args.batch_size)
        print(f"{args.weights}\n{format_scores(scores)}")
        return scores

    # The ImageNet and PanEcho encoders have their stochastic depth built in,
    # so the option would be silently ignored for them. Refuse instead.
    if args.drop_path_rate and args.model != "convnext_dinov3":
        raise SystemExit("--drop-path-rate only applies to --model convnext_dinov3")
    # The U-Net has no separate pretrained encoder to freeze.
    if args.freeze_encoder and args.model == "unet":
        raise SystemExit("--freeze-encoder needs a model with a pretrained encoder")

    set_seed(args.seed)

    full_train = CamusDataset(train_dir)
    patients = select_patients(full_train.file_names, args.train_fraction, args.subset_seed)
    indices = indices_for_patients(full_train.file_names, patients)
    train_set = Subset(full_train, indices)

    generator = torch.Generator()
    generator.manual_seed(args.seed)
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, generator=generator,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )

    model = build_model(args.model, pretrained=not args.no_pretrained,
                        drop_path_rate=args.drop_path_rate).to(device)
    if args.freeze_encoder:
        freeze_encoder(model)
    criterion = CombinedLoss(num_classes=4)
    optimizer = build_optimizer(model, args.lr, args.encoder_lr)

    name = args.name or f"{args.model}_f{args.train_fraction:g}_s{args.seed}"
    run_dir = os.path.join(args.out, name)
    os.makedirs(run_dir, exist_ok=True)

    config = dict(vars(args))
    config.update({
        "run_name": name,
        "device": str(device),
        "code_version": code_version(),
        "torch_version": torch.__version__,
        "n_parameters": sum(p.numel() for p in model.parameters()),
        "n_trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "n_train_patients": len(patients),
        "n_train_samples": len(indices),
        "steps_per_epoch_used": args.steps_per_epoch or len(train_loader),
        "train_patients": patients,
    })
    with open(os.path.join(run_dir, "config.json"), "w") as fh:
        json.dump(config, fh, indent=2)

    print(f"Run {name}: {len(patients)} patients, {len(indices)} samples, "
          f"{config['steps_per_epoch_used']} steps per epoch, "
          f"{config['n_parameters'] / 1e6:.1f} M parameters "
          f"({config['n_trainable_parameters'] / 1e6:.1f} M trainable), device {device}")

    score_keys = [f"{v}_{n}" for v in VIEWS for n in CLASS_NAMES.values()]
    metrics_path = os.path.join(run_dir, "metrics.csv")
    with open(metrics_path, "w", newline="") as fh:
        csv.writer(fh).writerow(["epoch", "train_loss", *score_keys, "mean", "seconds"])

    # One epoch is one pass over the training samples unless --steps-per-epoch
    # fixes it. With a fixed number, a run on 10 % of the patients takes as many
    # optimiser steps as a run on all of them, so the two differ only in how
    # many patients they saw, not in how long they trained.
    steps_per_epoch = args.steps_per_epoch or len(train_loader)
    batches = cycle(train_loader)

    best = {"mean": -1.0, "epoch": 0, "scores": None}
    last_scores = None
    for epoch in range(1, args.epochs + 1):
        started = time.time()
        set_train_mode(model, args.freeze_encoder)
        total_loss = 0.0
        for _ in range(steps_per_epoch):
            images, masks = next(batches)
            images = images.to(device)
            masks = masks.squeeze(1).long().to(device)

            optimizer.zero_grad()
            loss = criterion(model(images), masks)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        train_loss = total_loss / steps_per_epoch
        last_scores = evaluate(model, val_dir, device, args.batch_size)
        seconds = time.time() - started

        with open(metrics_path, "a", newline="") as fh:
            csv.writer(fh).writerow(
                [epoch, f"{train_loss:.6f}", *[f"{last_scores[k]:.4f}" for k in score_keys],
                 f"{last_scores['mean']:.4f}", f"{seconds:.1f}"]
            )
        print(f"Epoch {epoch}/{args.epochs} loss {train_loss:.4f} | {format_scores(last_scores)}")

        torch.save(model.state_dict(), os.path.join(run_dir, "last.pt"))
        if last_scores["mean"] > best["mean"]:
            best = {"mean": last_scores["mean"], "epoch": epoch, "scores": last_scores}
            torch.save(model.state_dict(), os.path.join(run_dir, "best.pt"))

    final = {"run_name": name, "last_epoch": args.epochs, "last": last_scores,
             "best_epoch": best["epoch"], "best": best["scores"]}
    with open(os.path.join(run_dir, "final.json"), "w") as fh:
        json.dump(final, fh, indent=2)
    print(f"Best epoch {best['epoch']} (mean Dice {best['mean']:.4f}); results in {run_dir}")
    return final


if __name__ == "__main__":
    main()
