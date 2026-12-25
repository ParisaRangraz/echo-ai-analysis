# Echo AI Analysis

![tests](https://github.com/ParisaRangraz/echo-ai-analysis/actions/workflows/tests.yml/badge.svg)

Deep learning for echocardiography on public data, in two parts:

1. **Pretrained encoders and external validation.** Does an encoder pretrained
   on echocardiograms segment the heart better than one pretrained on natural
   images, when labels are scarce, when the image is degraded, and in a
   hospital the model has never seen? Five models, trained on CAMUS (ref. 1) and tested
   once on EchoNet-Dynamic (refs. 16, 25), a different hospital.
2. **An end-to-end ejection-fraction pipeline** on CAMUS: denoising,
   segmentation, mask propagation by registration, volumes and EF
   classification, with ONNX export, Docker and CI.

`NOTES.md` records every experiment behind both parts, including the
hypotheses that were rejected and the mistakes found along the way.

> This is a research prototype, not a medical device, and is not for clinical use.

## Key findings

![CAMUS validation vs EchoNet-Dynamic test](figures/camus_vs_echonet.png)

- **On the training hospital the models look alike; on another hospital they
  do not.** On CAMUS validation the five models are within about 0.02 Dice of
  each other. On 1,276 EchoNet-Dynamic test videos the gap reaches 0.34.
- **Echocardiography pretraining (PanEcho) transferred best with few labels.**
  With 40 labelled patients its left-ventricle Dice on EchoNet-Dynamic was
  0.88 (ED) and 0.86 (ES), ahead of the ImageNet-pretrained encoder in each of
  the three training seeds.
- **It also varied least across seeds.** Seed-to-seed differences of a few
  thousandths on CAMUS became as large as 0.22 out of domain for the ImageNet
  encoder and 0.43 for a U-Net without pretraining; PanEcho's three runs stayed
  within 0.012. Three seeds is a small number: this is lower spread in these
  runs, not a proof of stability.
- **A U-Net trained from scratch does not transfer.** Its Dice on the other
  hospital fell by 0.24 to 0.39, and it is also the model most sensitive to
  brightness changes on CAMUS.
- **With all 400 labelled patients, the advantage of echo pretraining on CAMUS
  is within the noise,** but it remained on the external test (+0.020 over
  ImageNet), where a natural-image model, DINOv3, did as well as PanEcho.

# Part 1: Pretrained encoders and external validation

### Question and design

All encoders share one architecture where possible, so that the pretraining is
what differs:

| Model | Encoder | Pretraining | Parameters |
|---|---|---|---|
| U-Net | convolutional | none | 2.0 M |
| PVTv2-RTA | PVTv2-b0 + reverse-attention decoder | ImageNet | 5.0 M |
| ConvNeXt, ImageNet | ConvNeXt-Tiny (ref. 21) | ImageNet (supervised) | 38.3 M |
| ConvNeXt, DINOv3 | ConvNeXt-Tiny | DINOv3 (self-supervised, natural images; ref. 23) | 38.3 M |
| ConvNeXt, PanEcho | ConvNeXt-Tiny | PanEcho (supervised multi-task, about one million echo videos; ref. 22) | 38.3 M |

The three ConvNeXt models share the same decoder; only the encoder weights
differ. Every configuration was trained with three seeds for 30 epochs of 100
steps. A run's score is the mean validation Dice over epochs 26 to 30, and
results are reported as mean +/- SD over seeds. No model or epoch was chosen on
the validation set.

### Fewer labels

![Dice against the number of labelled patients](figures/label_efficiency.png)

Mean Dice over left ventricle, myocardium and left atrium, both views, on the
50 CAMUS validation patients:

| Model | 40 patients | 100 | 200 | 400 |
|---|---|---|---|---|
| U-Net | 0.860 +/- 0.002 | 0.884 +/- 0.002 | 0.895 +/- 0.001 | 0.895 +/- 0.002 |
| PVTv2-RTA | 0.876 +/- 0.003 | 0.896 +/- 0.001 | 0.904 +/- 0.001 | 0.909 +/- 0.002 |
| ConvNeXt, ImageNet | 0.874 +/- 0.003 | 0.896 +/- 0.002 | 0.906 +/- 0.001 | 0.911 +/- 0.001 |
| ConvNeXt, DINOv3 | 0.858 +/- 0.006 | 0.886 +/- 0.002 | 0.903 +/- 0.004 | 0.907 +/- 0.000 |
| ConvNeXt, PanEcho | **0.891 +/- 0.002** | **0.907 +/- 0.000** | **0.911 +/- 0.000** | **0.913 +/- 0.001** |

With 40 patients PanEcho is ahead of ImageNet by 0.018 (95 % interval over
patients 0.013 to 0.023, better in 43 of 50 patients), mostly by lifting the
hardest patients. The advantage is already in the features: with the encoder
frozen and only the decoder trained, PanEcho still leads by 0.020. With 400
patients the difference across patients (+0.002, interval -0.001 to +0.004)
cannot be told from zero.

### Degraded images

![Dice drop under image perturbations](figures/robustness.png)

Thirteen physics-inspired perturbations at 45 settings (gain, time-gain
compensation, dynamic range, noise floor, blur, speckle smoothing, haze,
acoustic shadow, imaging depth, sector width, rotation, pixel resolution) were
applied to the validation images. They are image-domain approximations, not a
calibrated acoustic simulation; similar transforms are reviewed in ref. 24. Pretrained encoders were far less sensitive to
brightness changes than the U-Net; geometric changes hurt every model. On
average PanEcho and ImageNet were equally robust; PanEcho held up better under
acoustic shadow and worse at low pixel resolution.

### External validation on EchoNet-Dynamic

The models were retrained on CAMUS end-diastole (ED) and end-systole (ES)
frames and then scored, without any further tuning, on the EchoNet-Dynamic test
split (Stanford; refs. 16 and 25; 1,277 apical four-chamber videos, 1,276 with
tracings). Transfer from CAMUS to EchoNet-Dynamic has been tested before for a
single model (ref. 26); the question here is how the encoders compare. The
predictions and an acceptance threshold were committed to `NOTES.md` before the
test split was opened; four of the five predictions held, and one (that PanEcho
would not lead with full labels) did not.

Left-ventricle Dice, mean of three seeds (seed range in brackets, Dice averaged
over ED and ES):

| Model | 40 patients: ED / ES | 400 patients: ED / ES |
|---|---|---|
| U-Net | 0.553 / 0.515 (0.26 to 0.69) | 0.706 / 0.660 (0.50 to 0.80) |
| PVTv2-RTA | 0.794 / 0.733 (0.72 to 0.79) | 0.864 / 0.837 (0.83 to 0.88) |
| ConvNeXt, ImageNet | 0.780 / 0.759 (0.64 to 0.86) | 0.876 / 0.851 (0.85 to 0.88) |
| ConvNeXt, DINOv3 | 0.871 / 0.843 (0.84 to 0.87) | **0.902** / 0.871 (0.88 to 0.89) |
| ConvNeXt, PanEcho | **0.882 / 0.862** (0.865 to 0.877) | 0.895 / **0.872** (0.88 to 0.89) |

PanEcho minus ImageNet: +0.103 with 40 patients (per seed +0.24, +0.07,
+0.006) and +0.020 with 400 (per seed +0.032, +0.017, +0.011). Ejection
fraction computed from the two segmented frames was too noisy to be useful
(median absolute error 11 to 17 points for the pretrained ConvNeXt models).

**Limits.** One external dataset, one view. Three seeds per model; the
bootstrap intervals in `NOTES.md` resample videos, not seeds. EchoNet-Dynamic
frames are darker and 112 x 112 pixels, and neither was corrected, by design.
The two datasets trace the ventricle with different conventions, which lowers
every model's Dice by a common, unknown amount. PanEcho was pretrained with
supervision on Yale echocardiograms; the results say nothing about
self-supervised echo models.

**Not done.** Training with the perturbations as augmentation, and a test on
simulated rib reverberation (syntheticCAMUS), were planned and dropped; the
reasons are in `NOTES.md`.

# Part 2: End-to-end ejection-fraction pipeline

Starting from a raw echo sequence, the pipeline segments the heart on the
end-diastole frame, tracks that segmentation through the cardiac cycle with
deformable registration, measures left ventricular volumes, and classifies
ejection fraction as normal or reduced. Three segmentation architectures were
compared end to end: a U-Net, a PVTv2 transformer encoder with an
attention-gated decoder, and the same encoder with a reverse-attention decoder.

## Motivation

This project extends prior work in quantitative ultrasound and RF signal
processing into a documented, reproducible deep-learning pipeline, applying
established methods from the literature to a standard public benchmark.

## Pipeline

```
ED frame (2CH and 4CH)
    -> segmentation model          -> predicted ED mask
    -> frame-to-frame registration -> predicted ES mask
    -> Simpson biplane             -> EDV, ESV
    -> calibration                 -> EF -> Normal / Reduced
```

Each module was first validated in isolation, using ground-truth masks as
input, so its own error could be measured without contamination from the stages
before it. Only then were they connected end to end.

![Pipeline output on one patient](figures/qualitative_example.png)

*The network segments the ED frame; registration carries that mask to ES. The
propagated mask's edges are visibly rougher — every step resamples the previous
estimate, so small errors accumulate.*

## Results

### Held-out test set — the headline numbers

50 patients the pipeline had never seen, evaluated once, after every decision
was frozen. No ground-truth masks anywhere in the path; they are used only for
scoring. Model: PVTv2 + reverse attention. EF offset: measured on training.

| Metric | Value |
|---|---|
| LV Dice, ED mask (4CH) | 0.946 +/- 0.020 |
| LV Dice, propagated ES mask (4CH) | 0.882 +/- 0.051 |
| LV Dice, ED mask (2CH) | 0.935 +/- 0.042 |
| LV Dice, propagated ES mask (2CH) | 0.871 +/- 0.053 |
| EF bias | -4.7 % |
| EF SD of the difference | 6.8 % |
| EF mean absolute error | 6.6 % |
| Normal/Reduced agreement | **40 / 50 (80 %)** |

![Bland-Altman plot of EF on the test set](figures/bland_altman_test.png)

*The scatter is flat rather than sloped, so the error does not depend on the EF
value — it is an offset plus noise, not a systematic distortion at one end of
the range.*

Against validation (0.951 / 0.900 / 0.946 / 0.868; bias -4.1 %, MAE 5.2 %,
44/50), segmentation held up almost unchanged while EF degraded more. That gap
is the optimism that validation numbers carry when every decision was made on
them, and it is reported rather than hidden.

One thing transferred well: the calibration offset was measured on training
patients, and the bias moved only 0.6 points between validation and a completely
new cohort.

### Architecture comparison — end to end, on validation

| Metric | U-Net | PVTv2 | PVTv2 + reverse attention |
|---|---|---|---|
| LV Dice, ED mask (4CH) | 0.946 | **0.951** | 0.951 |
| LV Dice, propagated ES mask (4CH) | 0.903 | **0.908** | 0.900 |
| LV Dice, ED mask (2CH) | 0.943 | **0.947** | 0.946 |
| LV Dice, propagated ES mask (2CH) | **0.878** | 0.870 | 0.868 |
| EF bias | -4.2 % | **-4.0 %** | -4.1 % |
| EF SD of the difference | 6.0 % | **5.6 %** | 5.7 % |
| EF mean absolute error | 5.3 % | **5.2 %** | **5.2 %** |
| Normal/Reduced agreement | 44 / 50 | 44 / 50 | 44 / 50 |

Three architectures spanning 2.0 M to 5.0 M parameters, with real differences in
segmentation quality, give **identical clinical classification** and mean
absolute errors within 0.1 points of each other.

That is the main engineering finding of this pipeline: on CAMUS, segmentation
was not the bottleneck for EF. (Part 1 shows that the choice of encoder matters
much more on images from another hospital.) The EF error's random component had a standard deviation of exactly
6.4 % for all three models on the calibration set — it does not depend on the
segmentation network. The limits are the geometric assumptions in Simpson's
method and the accuracy lost while propagating the mask to ES.

Propagating from a *perfect* ED mask scores 0.916 at ES; propagating from a
model's own mask scores 0.900-0.908. Little is lost, which indicates
segmentation error is carried forward rather than amplified — registration
follows the motion in the image, not the shape of the mask it is moving.

## Dataset

This project uses the **CAMUS** dataset, which is **not** included in this
repository — see `data/README.md` for how to download it. The official
training / validation / testing split files are used as-is (400 / 50 / 50
patients). The CAMUS test split was used once, for the held-out results above;
Part 1 uses training and validation only, and tests on EchoNet-Dynamic instead.

## Preprocessing

- Images vary widely in size (height 292-973 px, width 323-1181 px in the
  training set); all are resized to 256x256 for the networks.
- Masks use nearest-neighbor interpolation, so class labels stay whole numbers;
  images use linear interpolation.
- Pixel intensities are normalized from [0, 255] to [0, 1].
- Results are cached to disk as one `.npz` file per patient per view.
- Registration and volume measurement work on the original, non-resized frames,
  because they need true physical pixel spacing.
- Sequence ordering is read from each patient's `Info_*.cfg` rather than
  assumed: 19 of 800 training sequences run ES to ED, and the ordering can
  differ between the two views of the same patient.

## Module 1: Denoising

A Lee filter (adaptive local-variance smoothing, ref. 2) and a small
convolutional autoencoder trained self-supervised.

| Method | PSNR | SSIM |
|---|---|---|
| Lee filter, window_size=5 | 30.93 dB | 0.876 |
| Lee filter, window_size=11 | 26.95 dB | 0.714 |

A larger window removes more speckle but changes the image more, and SSIM falls
faster than PSNR. Since sharp boundaries matter for segmentation, the smaller
window is the better default.

**Not currently used in the pipeline.** The segmentation models were trained on
raw frames, so feeding them denoised input would change their input
distribution; a fair test would require retraining on denoised data. Left as
future work rather than quietly enabled.

**Limitation.** Real ultrasound has no clean reference image — speckle is part
of the physics, not added noise. PSNR and SSIM here measure *how much each
method changed the image*, not improvement toward a ground truth.

## Module 2: Segmentation

All models were trained on the same data, with the same loss (CrossEntropy +
Dice combined), for the same 15 epochs, on ED frames from both apical views
(800 samples), on CPU.

- **U-Net** (ref. 4) — standard 4-level architecture: double 3x3 convolutions
  with BatchNorm, bilinear upsampling, skip connections. Adam, lr = 1e-3.
- **PVTv2 + attention gates** (refs. 5, 7) — a PVTv2-b0 encoder pretrained on
  ImageNet, with a U-Net-style decoder whose skip connections pass through
  attention gates. Discriminative learning rates: 1e-4 for the pretrained
  encoder, 1e-3 for the randomly initialised decoder.
- **PVTv2 + reverse attention** (ref. 6) — the same, with the attention map
  inverted before it modulates the skip connection. Where an attention gate
  emphasises what the model is already confident about, reverse attention
  emphasises what it is not: the periphery.

### Architecture comparison (4CH validation, 50 patients)

| Model | Params | LV cavity | Myocardium | Left atrium |
|---|---|---|---|---|
| U-Net | 2.0 M | 0.947 | 0.871 | 0.866 |
| PVTv2 + attention gate | 4.5 M | 0.951 | 0.860 | 0.895 |
| PVTv2 + boundary-weighted loss | 4.5 M | 0.948 | 0.862 | 0.901 |
| PVTv2 + reverse attention (conv) | 5.0 M | 0.951 | **0.872** | **0.902** |
| PVTv2 + reverse attention (transformer) | 5.8 M | **0.952** | 0.872 | 0.901 |

![Dice per structure for each architecture](figures/architecture_comparison.png)

*The LV cavity is already near its ceiling and barely moves. Only the myocardium
— the thin ring in the middle — separates the architectures.*

The transformer encoder's clearest gain is the left atrium — in 2CH it raises
Dice from 0.853 to 0.906 and cuts the standard deviation to a third. That
structure lies deepest in the sector, where local texture alone is ambiguous and
global context helps most.

Its one weakness was the myocardium, a thin ring whose Dice depends almost
entirely on boundary precision. A boundary-weighted loss did not fix it
(0.860 → 0.862, inside the noise). Reverse attention did (0.872), overtaking the
U-Net for the first time — and it adds no resolution, which showed the fine
detail had been present all along and simply discarded by the decoder.

Going from 5.0 M to 5.8 M parameters produced no further gain. The
convolutional variant was chosen: equal accuracy, fewer parameters.

**Revisited with three seeds.** The table above is one run per model. Repeated
with three seeds (`NOTES.md`, v2 stage 2), the three PVTv2 decoders were
indistinguishable (mean Dice 0.904, 0.905, 0.904), so the conclusion that
reverse attention improves on the attention gate is not supported. What held up
is that the PVTv2 models are about 0.009 mean Dice above the U-Net, mostly in
myocardium and left atrium, with the caveat that the U-Net had not fully
converged at 15 epochs.

## Module 3: Registration and mask propagation

Direct ED-to-ES registration was considered and rejected: contraction between
those two frames is large and non-rigid, which no affine transform can
represent. Instead, **consecutive frames** are registered with a deformable
B-spline transform (ref. 10), and the ED mask is carried forward step by step.

CAMUS annotates every frame, so propagation is not filling a gap in this
dataset. Instead it *simulates* the clinical situation where only one frame is
annotated — which then allows the propagated masks to be scored against real
annotations at every frame.

### Validation results (50 patients, 974 frames)

| Method | LV Dice at ES |
|---|---|
| Copy the ED mask unchanged | 0.783 +/- 0.082 |
| Frame-to-frame registration | 0.916 +/- 0.032 |

![Dice through the cardiac cycle](figures/propagation_curve.png)

*The two curves are indistinguishable for the first fifth of the cycle: there is
almost no motion yet, so there is nothing for registration to correct. They
separate as contraction proceeds, and the gap is widest at ES, where it matters
for ejection fraction.*

Mean Dice across all frames: 0.945 +/- 0.019. Registration beat the baseline in
50/50 patients and halved the standard deviation.

Direct segmentation of the ES frame was also tested as an alternative. It gave a
slightly better mean Dice (0.912 vs 0.903) but roughly double the spread, with
failures severe enough to produce physiologically implausible EF values.
Propagation was kept: it starts from a good mask and only deforms it, so it
cannot fail as badly.

### Prior work
Mask propagation via registration or motion tracking is an established
technique, not a contribution of this project; recent examples are refs. 11 and
12. This project implements a simpler, classical (SimpleITK) version of the same
idea.

## Module 4: Volume and ejection fraction

Volumes are computed with Simpson's method of disks, the method recommended for
2D echocardiography by the ASE/EACVI guidelines (ref. 13). Two variants were
evaluated on ground-truth masks: mono-plane (4CH only, circular disks) and
biplane (one diameter from each view, elliptical disks — the clinical standard,
and the basis of the CAMUS reference values).

| | Mono-plane | Biplane |
|---|---|---|
| Bias | +4.1 % | +8.1 % |
| SD of the difference | 8.3 % | **3.5 %** |
| Correlation with reference | 0.837 | **0.971** |

Mono-plane has the smaller bias but is far less reliable: on one patient it gave
20.6 % against a reference of 57.0 %. **Biplane was chosen**, because systematic
error can be corrected while random error cannot.

Classification applies the standard clinical threshold from the same guidelines
(EF below 50 % is reduced) to the computed value. It is a fixed rule rather than
a trained classifier: the dataset provides EF values, not Normal/Reduced labels,
so a classifier trained on labels derived from EF would only reproduce the
threshold.

### Calibration

Simpson's method overestimates EF systematically, so a fixed offset was measured
on **training** patients and applied to validation and test. Fitting the
correction on a set and then reporting improvement on that same set would be
circular.

The offset had to be measured twice. The first was derived from ground-truth
masks (+6.33 %), and applying it to pipeline output produced a large negative
bias: predicted masks behave differently, particularly at ES. Re-measured under
real pipeline conditions it was +1.13 %, +1.04 % and +0.95 % for the three
models.

**Limitations.**
- The correction transfers imperfectly between cohorts. It measured about +1 %
  on training, yet the residual bias is about -4 % on both validation and test.
  The offset is consistent across the two unseen cohorts, but it does not
  reproduce the training measurement.
- The bias is nearly cancelled by coincidence rather than design: the volume
  method overestimates EF, while the propagated ES mask stays slightly too large
  and underestimates it. These are independent errors that happen to oppose each
  other.
- The source of the overestimate is not explained. Three hypotheses were tested
  and rejected — a tilted long axis, mono-plane versus biplane, and re-orienting
  the disks along the measured LV axis. The remaining candidates are the
  definition of the LV base in the masks, and the possibility that the reference
  EF was measured with clinical software rather than derived from these masks at
  all.

## Repository layout

```
data/          loading, preprocessing, image processing (denoising, registration)
models/        network architectures and loss functions
evaluation/    metrics and clinical measurements
tests/         unit tests for the core functions
results/       CSV outputs from evaluation runs
figures/       figures used in this README
*.py           top-level scripts: training, evaluation, full pipeline
```

## Running it

```
pip install -r requirements.txt
python data/run_preprocessing.py     # one-time: builds the .npz cache
python train_segmentation.py         # U-Net
python train_pvt.py                  # PVTv2 + attention gates
python train_pvt_rta.py              # PVTv2 + reverse attention
python evaluate_segmentation.py
python calibrate_pipeline_ef.py      # measures the EF offset on training
python run_pipeline.py               # end-to-end
python make_figures.py               # regenerates the figures above
pytest                               # unit tests (no dataset required)
```

Part 1 (pretrained encoders, external validation). Training ran on a GPU
(Kaggle); evaluation runs on a CPU:

```
python data/run_preprocessing_edes.py   # one-time: ED + ES cache in data/processed_edes/
python train.py --model convnext_panecho --train-fraction 0.1 --seed 0 \
    --epochs 30 --steps-per-epoch 100 --data-root data/processed_edes
                                        # models: unet, pvt_rta, convnext_imagenet,
                                        # convnext_dinov3, convnext_panecho
python evaluate_robustness.py           # stage 5b perturbations (ED-only runs)
python evaluate_phases.py --runs-root runs        # ED and ES Dice on CAMUS validation
python check_echonet.py --root /path/to/EchoNet-Dynamic --split TRAIN
python evaluate_echonet.py --root /path/to/EchoNet-Dynamic --runs-root runs \
    --split VAL --per-video-dir /outside/the/repo --summary /outside/the/repo/val.csv
python make_figures_v2.py               # redraws the Part 1 figures from results/
```

`evaluate_echonet.py` opens the test split only with `--confirm-test`, and
refuses to write per-video results inside the repository.

Export, quantization, `infer.py` and Docker are described under Deployment below.

## Deployment

The trained model can be exported to ONNX and run without PyTorch. This is how
a model is usually deployed inside device software, so the repository includes
the whole path and checks each step.

```
python export_onnx.py                  # PyTorch -> ONNX, with a parity check against PyTorch
python quantize_onnx.py                # static INT8 quantization, calibrated on training images
python benchmark_onnx.py --fp32 models/pvt_rta.onnx --int8 models/pvt_rta_int8.onnx \
    --weights models/pvt_rta_both_views.pt --data data/processed/validation \
    --save results/onnx_benchmark.md   # size, CPU latency and Dice for each variant
python infer.py --model models/pvt_rta.onnx \
    --seq-4ch patient0001_4CH_half_sequence.nii.gz --seq-2ch patient0001_2CH_half_sequence.nii.gz \
    --cfg-4ch Info_4CH.cfg --cfg-2ch Info_2CH.cfg      # EF for one patient
```

`infer.py` takes two sequence files and prints EDV, ESV, EF and the
Normal/Reduced class as JSON. It needs only ONNX Runtime (no PyTorch). If the
model finds no left ventricle it exits with an error instead of reporting a
class, and it warns about a negative EF, which indicates a sequence in ES -> ED
order.

Quantization is judged on accuracy, not only speed: `benchmark_onnx.py` reports
Dice against ground truth for every variant, because a faster model that
segments worse is a regression. The EF calibration offset was measured for the
FP32 model, so a quantized model should be re-calibrated before its EF is
trusted (`--ef-offset`).

### Results

Measured on 100 validation images (50 patients x 2 views, ED frames) on a
12-thread Intel CPU, batch size 1, 256x256, median of 50 runs after 10 warm-up
runs. Dice is against the CAMUS ground truth, on the segmentation output only
(not end-to-end EF).

| Variant | Size (MB) | Median ms | p95 ms | LV cavity | Myocardium | Left atrium |
|---|---|---|---|---|---|---|
| PyTorch FP32 | - | 330.0 | 407.4 | 0.949 | 0.874 | 0.906 |
| ONNX Runtime FP32 | 20.23 | 50.2 | 63.8 | 0.949 | 0.874 | 0.906 |
| ONNX Runtime INT8 | 5.83 | 64.6 | 77.2 | 0.948 | 0.872 | 0.903 |

- **ONNX FP32 is identical to PyTorch** (same class on 100.00 % of pixels, same
  Dice) and about 6.6x faster on this CPU.
- **INT8 is 3.5x smaller but slower than FP32 here** (64.6 vs 50.2 ms) and loses
  0.001-0.003 Dice per structure; it predicts the same class as FP32 on 98.92 %
  of pixels. On this CPU, quantization saves storage, not time. The cause was
  not investigated. INT8 speed depends on the CPU's 8-bit integer support, so the
  result may differ elsewhere.
- Because of that, the FP32 ONNX model is the one to use with `infer.py`. The
  quantized model's effect on EF was not measured, and its EF offset would need
  to be re-measured first.

Latencies come from a single benchmark run and will vary somewhat between runs.

### Docker

```
docker build -t echo-ai-analysis .
docker run --rm -v "$PWD/models:/models:ro" -v "/path/to/patient:/input:ro" \
    echo-ai-analysis --model /models/pvt_rta.onnx \
    --seq-4ch /input/patient0001_4CH_half_sequence.nii.gz \
    --seq-2ch /input/patient0001_2CH_half_sequence.nii.gz \
    --cfg-4ch /input/Info_4CH.cfg --cfg-2ch /input/Info_2CH.cfg
```

The image contains only the inference code and ONNX Runtime. The model and the
data are mounted, not baked in: checkpoints are not in the repository, and the
CAMUS terms do not allow redistributing the data.

### Continuous integration

GitHub Actions runs three jobs on every push: the fast unit tests, an ONNX job
(export, parity with PyTorch, quantization and benchmark scripts, on a
random-weight model), and a Docker build with a smoke test. The ONNX job tests
the machinery, not the trained model's accuracy.

> This is a research prototype, not a medical device, and is not for clinical use.

## Planned work

- Part 1: training with the perturbations as augmentation, a learning rate
  tuned for the DINOv3 encoder, and a second external dataset.

- Investigate the source of the EF bias rather than only calibrating it — the
  measured bottleneck, unlike segmentation. The disk-orientation hypothesis has
  been tested and rejected; the definition of the LV base remains open.
- Wire the denoising module into the pipeline, which requires retraining the
  segmentation model on denoised frames for a fair comparison.

## Attribution and reuse

The code in this repository is original. Where a method comes from the
literature it is cited below, and each implementation was written from the
published description rather than copied from an authors' repository — this
applies in particular to the reverse-attention decoder, which follows the
description in RTA-Former (ref. 6) but is not derived from its source code.

The datasets are not redistributed here. CAMUS: see `data/README.md` for how
to obtain it and for its terms. EchoNet-Dynamic (ref. 25) is available from
Stanford AIMI under a research use agreement that prohibits redistribution;
only aggregate results from it are in this repository.

Pretrained weights are downloaded at run time and keep their own licences:
PanEcho (CC BY-NC-SA 4.0, non-commercial), DINOv3 (DINOv3 License), ImageNet
weights from torchvision and timm. No fine-tuned weights are published here.

If this work is useful in your own, please cite it. GitHub's "Cite this
repository" button uses the `CITATION.cff` file at the repository root.

## References

### Dataset
1. Leclerc, S., Smistad, E., Pedrosa, J., Østvik, A. et al. (2019). *Deep Learning for Segmentation using an Open Large-Scale Dataset in 2D Echocardiography.* IEEE Transactions on Medical Imaging, 38(9), 2198-2210.

25. EchoNet-Dynamic dataset, version 1.0. Stanford AIMI. https://doi.org/10.71718/yqp5-y078 — external test set (stage 6); its research use agreement prohibits redistribution, so no data from it is in this repository.

### Denoising
2. Lee, J.-S. (1980). *Digital Image Enhancement and Noise Filtering by Use of Local Statistics.* IEEE Transactions on Pattern Analysis and Machine Intelligence, PAMI-2(2), 165-168.
3. Odena, A., Dumoulin, V. & Olah, C. (2016). *Deconvolution and Checkerboard Artifacts.* Distill. — the resize-convolve fix used in the decoder.

### Segmentation architectures
4. Ronneberger, O., Fischer, P. & Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI.
5. Oktay, O., Schlemper, J., Le Folgoc, L. et al. (2018). *Attention U-Net: Learning Where to Look for the Pancreas.* MIDL.
6. Li, Z., Yi, S., Uneri, A., Niu, S. & Jones, C. (2024). *RTA-Former: Reverse Transformer Attention for Polyp Segmentation.* IEEE EMBC.
7. Wang, W., Xie, E., Li, X. et al. (2022). *PVT v2: Improved Baselines with Pyramid Vision Transformer.* Computational Visual Media, 8, 415-424.
8. Milletari, F., Navab, N. & Ahmadi, S.-A. (2016). *V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation.* 3DV. — the Dice loss.
9. Dice, L. R. (1945). *Measures of the Amount of Ecologic Association Between Species.* Ecology, 26(3), 297-302.

### Registration and mask propagation
10. Rueckert, D., Sonoda, L. I., Hayes, C. et al. (1999). *Nonrigid Registration Using Free-Form Deformations: Application to Breast MR Images.* IEEE TMI, 18(8), 712-721.
11. EchoSAM2 (2026). *Enhancing anatomical consistency in few-shot cardiac ultrasound segmentation via sequence-wise memory and registration.* Frontiers in Medicine.
12. *Point Tracking as a Temporal Cue for Robust Myocardial Segmentation in Echocardiography Videos.* arXiv:2601.09207.

### Clinical measurement
13. Lang, R. M., Badano, L. P., Mor-Avi, V. et al. (2015). *Recommendations for Cardiac Chamber Quantification by Echocardiography in Adults: An Update from the American Society of Echocardiography and the European Association of Cardiovascular Imaging.* J Am Soc Echocardiogr, 28(1), 1-39.
14. Ferraz, S., Coimbra, M., Pedrosa, J. et al. (2022). *Beyond Simpson's Rule: Accounting for Orientation and Ellipticity Assumptions.* Ultrasound in Medicine & Biology, 48(12), 2476-2485.
15. Bland, J. M. & Altman, D. G. (1986). *Statistical Methods for Assessing Agreement Between Two Methods of Clinical Measurement.* The Lancet, 327(8476), 307-310.
16. Ouyang, D., He, B., Ghorbani, A. et al. (2020). *Video-based AI for beat-to-beat assessment of cardiac function.* Nature, 580, 252-256. https://doi.org/10.1038/s41586-020-2145-8

### Pretrained encoders and external validation
21. Liu, Z. et al. (2022). *A ConvNet for the 2020s.* IEEE/CVF CVPR, 11966-11976. https://doi.org/10.1109/CVPR52688.2022.01167
22. Holste, G., Oikonomou, E. K., Tokodi, M. et al. (2025). *Complete AI-Enabled Echocardiography Interpretation With Multitask Deep Learning.* JAMA. https://doi.org/10.1001/jama.2025.8731 — PanEcho; weights CC BY-NC-SA 4.0.
23. Siméoni, O., Vo, H. V., Seitzer, M. et al. (2025). *DINOv3.* arXiv:2508.10104. https://doi.org/10.48550/arXiv.2508.10104
24. Tupper, A. & Gagné, C. (2025). *Revisiting Data Augmentation for Ultrasound Images.* Transactions on Machine Learning Research. arXiv:2501.13193.
26. Kim, S., Jin, P., Chen, C. et al. (2023). *MediViSTA: Medical Video Segmentation via Temporal Fusion SAM Adaptation for Echocardiography.* arXiv:2309.13539.

### Software
17. Lowekamp, B. C., Chen, D. T., Ibáñez, L. & Blezek, D. (2013). *The Design of SimpleITK.* Frontiers in Neuroinformatics, 7:45.
18. Wightman, R. (2019). *PyTorch Image Models (timm).* https://github.com/huggingface/pytorch-image-models
19. Paszke, A., Gross, S., Massa, F. et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep Learning Library.* NeurIPS.
20. van der Walt, S., Schönberger, J. L., Nunez-Iglesias, J. et al. (2014). *scikit-image: image processing in Python.* PeerJ, 2:e453.

## Project log

- [x] Data access and preprocessing pipeline
- [x] Denoising module (classical + learned)
- [x] Segmentation: U-Net, both views, validated
- [x] Segmentation: PVTv2 + attention decoder
- [x] Segmentation: boundary-weighted loss (tested, rejected)
- [x] Segmentation: reverse attention, convolutional and transformer variants
- [x] Registration + mask propagation (validated)
- [x] EF calculation, biplane, with calibration
- [x] End-to-end runs with all three architectures
- [x] Disk orientation along the true LV long axis (tested, rejected)
- [x] Unit tests + CI workflow
- [x] Final test-set evaluation
- [x] Figures
- [ ] Denoising wired into the pipeline
- [x] Deployment: ONNX export, INT8 quantization and benchmark on the trained model
- [x] Deployment: `infer.py` on a real patient, Docker image and the extended CI confirmed working
- [x] Part 1: seeded comparison of five encoders (three seeds each)
- [x] Part 1: label fractions 10 / 25 / 50 / 100 %, per-patient bootstrap
- [x] Part 1: physics-inspired perturbations, frozen-encoder control
- [x] Part 1: external validation on EchoNet-Dynamic, prediction committed before the test
- [ ] Part 1: perturbations as training augmentation

## Author

Parisa Rangraz, Ph.D. — Biomedical Engineer

## License

MIT — see `LICENSE`. You may use, modify and redistribute the code, including
commercially, provided the copyright notice and licence text are retained.

The MIT licence does not require citation, but citation is requested: see
"Attribution and reuse" above and `CITATION.cff`.

The CAMUS and EchoNet-Dynamic datasets are **not** covered by this licence and
are not included in this repository. Each carries its own terms, which prohibit
redistribution; see `data/README.md` and ref. 25. Pretrained weights keep their
own licences (see "Attribution and reuse").
