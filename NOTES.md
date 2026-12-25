# Engineering Notes

A running log of the experiments behind this project: what was tried, what the
result was, and what was concluded — including the attempts that did not work.

README.md reports the final results. This file records how they were reached.

---

## Data

### Verifying the dataset structure instead of assuming it
The loader was written only after inspecting the actual archive contents. This
caught two differences from the initial assumption:
- the distribution is NIfTI (`.nii.gz`), not the raw/mhd format assumed;
- there is no `training/` or `testing/` folder — all 500 patients sit flat under
  `database_nifti/`, and the official split is defined by text files in
  `database_split/` (400 / 50 / 50).

Reading those split files programmatically also corrected an early plan to take
"the first 450 patients" as training: the official split is randomised, not
sequential.

### Correcting a wrong assumption about annotations
The registration module was originally motivated by the claim that only the ED
frame is annotated. Checking `half_sequence_gt` directly disproved this: every
frame carries a full mask (labels 0-3). The module's framing was rewritten to be
accurate — see "Registration" below.

**Still open:** whether the intermediate-frame masks are drawn manually or
produced semi-automatically. This is not yet documented either way, and should be
verified in the official CAMUS documentation before any claim is made about it.

### Image size varies widely
Training set: height 292-973 px, width 323-1181 px. All frames are resized to
256x256 for the networks. Masks use nearest-neighbor interpolation so class
labels stay whole numbers; a check on `np.unique` after resizing confirmed the
labels remained exactly [0, 1, 2, 3].

Registration deliberately works on the original, non-resized frames, because it
needs true physical pixel spacing.

---

## Module 1: Denoising

### Checkerboard artifacts from ConvTranspose2d
The first autoencoder decoder used `ConvTranspose2d(kernel_size=3, stride=2)`.
The loss curve looked fine, but the output showed a faint checkerboard pattern,
clearest near the image edges.

Cause: when kernel size is not evenly divisible by stride, overlapping kernels
cover some output pixels more than others — a known failure mode.

Fix: `Upsample` (nearest) followed by a stride-1 `Conv2d`, which separates
resizing from learning. The artifact disappeared.

**Lesson:** a decreasing loss says nothing about artifacts. Look at the output.

### Trade-off in the classical filter
Lee filter on one frame:

| window_size | PSNR | SSIM |
|---|---|---|
| 5 | 30.93 dB | 0.876 |
| 11 | 26.95 dB | 0.714 |

A larger window removes more speckle but changes the image more, and SSIM (which
is structure-sensitive) falls faster than PSNR. Since sharp boundaries matter for
the segmentation step, the smaller window is the better default.

### An honest limitation
Real ultrasound has no clean reference image — speckle is part of the physics, not
added noise. PSNR/SSIM here are computed between the original and the filtered
image, so they measure *how much the filter changed the image*, not improvement
toward a ground truth. The same caveat applies to the CNN denoiser, which is
trained self-supervised with the input as its own target.

### Not wired into the pipeline
This module was built and validated, but `run_pipeline.py` feeds raw frames
straight to the segmentation network. Inserting denoising would not be a
one-line change: the models were trained on raw images, so denoised input would
no longer match their training distribution, and a fair test would require
retraining on denoised data too. Left as future work rather than quietly
switched on.

---

## Module 2: Segmentation

### The first architecture could not work, and no loss function could fix it

| Attempt | Result | Diagnosis |
|---|---|---|
| 2-level U-Net + CrossEntropy | Predicted almost only background | Class imbalance |
| + Dice loss | All classes appeared, but scattered and noisy | Imbalance fixed; predictions resembled a brightness map |
| + 30 epochs | Improved, then plateaued around Dice loss 0.49 | Not simply undertrained |
| + Combined loss, lr = 1e-4 | Plateaued by epoch 6 | Learning rate too low |
| 4-level U-Net + BatchNorm, combined loss, lr = 1e-3 | Loss 1.70 -> 0.17, clean boundaries | **Receptive field was the real limit** |

The root cause: with two downsampling steps, each output pixel saw roughly a
15-pixel neighbourhood of a 256x256 image. Local brightness is not enough to tell
these structures apart — the LV, RV and atria are all dark regions. The model had
no way to know *where in the heart* a pixel was.

**Lesson:** when a model plateaus, ask whether it has access to the information
the task requires, before tuning the loss or the optimizer.

### A visualization bug that hid the real behaviour
`plt.imshow` rescales colours per image. A prediction containing only classes 0
and 1 rendered class 1 in the colour ground truth used for class 3, making the
output look more wrong than it was. Fixed with `vmin=0, vmax=3` on both panels.

**Lesson:** verify the measuring instrument, not just the model.

### Validation results (4CH-only model, 50 patients, 4CH ED frames)

| Structure | Dice (mean +/- std) |
|---|---|
| LV cavity | 0.937 +/- 0.032 |
| Myocardium | 0.852 +/- 0.063 |
| Left atrium | 0.838 +/- 0.087 |

The myocardium is a thin ring, so boundary errors cost proportionally more Dice
than they do for compact regions. The left atrium has the widest spread, likely
because it sits near the edge of the ultrasound sector where image quality drops
and part of it can fall outside the field of view.

---

## Module 3: Registration and mask propagation

### Why not register ED directly to ES
Rejected before implementation. Contraction between ED and ES is large and
non-rigid: different parts of the wall move by different amounts in different
directions. An affine transform cannot represent that, and even deformable
registration is unreliable over such a large displacement.

Instead, consecutive frames are registered — small, physically plausible motion —
and the mask is carried forward step by step.

### Reframing the module honestly
Since CAMUS annotates every frame, propagation is not filling a gap in this
dataset. What it does is *simulate* the clinical situation where only one frame is
annotated, which then allows the propagated masks to be scored against real
annotations at every frame. That makes the evaluation stronger, not weaker.

### The first test looked like a failure
Registering frame 0 to frame 1 gave LV Dice 0.984, slightly *below* the 0.986
obtained by copying the mask unchanged. Motion between adjacent frames is so small
that there is almost nothing to correct, and registration adds a little error.

The single-pair test was simply the wrong test. Running the full sequence showed
the two curves crossing around frame 4, after which the gap widens steadily.

**Lesson:** test a method where it is supposed to matter.

### Speed: full-resolution registration was too slow
Larger validation images (up to 973x1181) made each registration evaluate the
similarity metric over more than a million pixels per optimizer step. Windows
Efficiency Mode throttling VS Code made it worse.

Fix: random metric sampling at 10% of pixels, with a fixed seed for
reproducibility. Accuracy check on the same patient: ES Dice 0.881 with sampling
vs 0.886 without — negligible.

**Lesson:** after any speed optimization, re-run the original test and show the
accuracy held.

### Validation results (50 patients, 974 frames)

| Method | LV Dice at ES |
|---|---|
| Copy ED mask unchanged | 0.783 +/- 0.082 |
| Frame-to-frame registration | 0.916 +/- 0.032 |

Mean Dice over all frames: 0.945 +/- 0.019. Registration beat the baseline in
50/50 patients, and halved the standard deviation — it is more consistent across
patients, not only more accurate on average.

The baseline matters: without it, 0.916 would be an uninterpretable number.

Accuracy decays gradually toward ES because each step is applied to the previous
estimate, so small errors accumulate (drift), and each resampling of the mask adds
a little quantization error.

**Open question:** the no-registration baseline declines almost perfectly
linearly across frames. Real wall motion is not that uniform, which raises the
question of how the intermediate-frame masks were produced. Not investigated yet.

### Direct ES segmentation, tested as an alternative
If a model can segment the ES frame directly, propagation is unnecessary for EF
(which needs only two frames, not the whole cycle). Tested on the same 50
patients:

| | Propagated | Direct |
|---|---|---|
| ES Dice, 4CH | 0.903 +/- 0.036 | 0.912 +/- **0.067** |
| ES Dice, 2CH | 0.878 +/- 0.068 | 0.891 +/- **0.107** |

Direct segmentation has the slightly better mean and roughly double the spread.
Its failures are severe: one patient scored 0.548 and produced an EF of 76%
against a reference of 53%; another produced 91.6% against 57%, a value that is
barely physiological.

Propagation cannot fail that badly, because it starts from a good ED mask and
only deforms it. **Propagation was kept**, and the same reasoning applies as in
the mono-plane vs biplane comparison: stability beats a marginally better mean.

Propagation is also still required for anything that needs the intermediate
frames, such as a volume-time curve.

---

## Module 4: Volume and ejection fraction

### First result, using ground-truth masks

| Quantity | Value |
|---|---|
| EDV | 111.0 mL |
| ESV | 41.3 mL |
| EF (computed, 4CH only) | 62.8 % |
| EF (CAMUS reference) | 54 % |

Ground-truth masks were used deliberately, to test the volume calculation in
isolation before mixing in segmentation or registration error.

The volumes are physiologically plausible, so the method is not grossly wrong,
but an 8.8-point EF gap needed explaining.

### Hypothesis 1, tested and rejected: a tilted long axis
Simpson's method treats each image row as a disk perpendicular to the LV long
axis. If the LV were tilted, row widths would overestimate the true diameters —
and since diameter is squared, the volume error would grow quickly.

Tested by plotting the LV centre line per row and the row-width profile. The
centre line was nearly vertical and the width profile smooth. **Rejected.**

### Hypothesis 2, tested and rejected: mono-plane vs biplane
The reference EF is identical (54) in both view files for patient0001 even
though the frame counts differ (18 vs 20), confirming it is a biplane
measurement combining 2CH and 4CH.

The mono-plane calculation uses the 4CH width as *both* diameters of each disk
(a circular cross-section). The clinical biplane method uses one diameter from
each view (an elliptical cross-section). The expectation was that this would
close the gap.

Result for the same patient: EDV 90.3 mL, ESV 31.3 mL, EF **65.3 %** — the
volumes dropped as predicted, but EF moved *further* from the reference.

**Why:** EF is a ratio. Any change that scales ED and ES proportionally leaves
it unchanged. Our ESV/EDV ratio is 0.35 against the reference's implied 0.46,
so whatever is wrong affects ES differently from ED. **Rejected as the
explanation for the gap** — though the comparison below shows biplane is still
the better method, for a different reason.

**Lesson:** when the target metric is a ratio, ask whether a candidate fix
affects numerator and denominator differently. If it does not, it cannot move
the metric.

### Comparing the two methods across 50 validation patients

| | Mono-plane | Biplane |
|---|---|---|
| Bias | +4.1 % | +8.1 % |
| SD of difference | 8.3 % | **3.5 %** |
| Mean absolute error | 7.2 % | 8.1 % |
| Correlation with reference | 0.837 | **0.971** |
| Same Normal/Reduced class | 42/50 | 39/50 |

Mono-plane looks better on bias alone, but that is misleading. Its SD is more
than twice as large and its correlation is far weaker — on patient0291 it gave
20.6 % against a reference of 57.0 %, a 36-point error that would read as severe
heart failure rather than normal function. Biplane gave 65.6 % for the same
patient.

**Biplane was chosen.** Systematic error can be corrected; random error cannot.
Its worse class agreement is purely a consequence of the larger bias pushing
borderline patients across the 50 % threshold.

**Lesson:** a single headline metric can rank two methods the wrong way round.
Bias, spread, correlation and the clinically relevant decision each answer a
different question.

### Calibrating the systematic offset
The offset was measured on **training** patients (+6.33 %) and applied as a fixed
constant to validation. Fitting the correction on the validation set and then
reporting improvement on that same set would have been circular.

Validation results, both using ground-truth masks:

| | Before | After |
|---|---|---|
| Bias | +8.1 % | +1.7 % |
| SD of difference | 3.5 % | 3.5 % |
| Mean absolute error | 8.1 % | **3.2 %** |
| Same Normal/Reduced class | 39/50 | **47/50** |

Two details worth noting:

- **SD did not change.** A constant offset shifts the whole distribution; it
  cannot reduce scatter. If SD had improved, something would have been wrong.
- **Residual bias is +1.7, not 0.** The training offset (+6.33) differs from the
  validation bias (+8.1) by about 1.8 points, so the correction does not transfer
  perfectly between patient groups.

**This offset did not transfer to the full pipeline.** It was measured with
ground-truth masks; model-predicted masks behave differently, particularly at
ES, and applying it to pipeline output produced a large *negative* bias instead.
The calibration had to be re-measured under the conditions it would be used in.

**Lesson:** a correction is only valid under the conditions it was fitted in.
Ground-truth masks and predicted masks are different conditions.

### Hypothesis 3, tested and rejected: disks along the wrong axis
Simpson's method stacks disks perpendicular to the LV long axis, but this
implementation stacks them along image rows, which is only correct if the
ventricle happens to be vertical in the image. Ferraz et al. (2022) measured
this assumption directly and report that re-orienting the disks improves both
accuracy and precision, which made it the strongest remaining candidate.

Implemented by detecting the axis and rotating the mask upright, then reusing
the existing row-based calculation — equivalent to tilting the disks, and much
simpler than resampling along an arbitrary direction.

Finding the axis took three attempts, and the first two failed the same way:

1. **Lowest LV row as the base.** When the ventricle is tilted, that row touches
   only one corner of the mitral plane, not its middle. ES tilt came out at
   23.1°, far more than the visible tilt.
2. **Annulus from the LV/atrium boundary, apex as the furthest point from it.**
   The base was now correct, but the apex landed on a corner of the rounded
   dome, and the ED tilt jumped from 4.8° to 19.9°.
3. **A least-squares line through the per-row LV centres.** Correct: ED 14.1°,
   ES 11.1°, with both endpoints on the centre line.

**Lesson:** an extreme point of a wide, rounded shape lands on a corner, not on
the axis. Fitting through the whole shape lets every row vote, so no single
pixel can tilt the result.

With the axis found correctly, the result was still negative:

| | Image-aligned disks | Axis-aligned disks |
|---|---|---|
| EDV | 90.3 mL | 95.6 mL |
| ESV | 31.3 mL | 32.5 mL |
| EF | 65.3 % | 66.0 % |

Reference: 54 %. The rotation moved EF *further* away.

The reason is the lesson from Hypothesis 2, again: rotation scaled both volumes
by similar amounts (EDV +5.9 %, ESV +3.8 %), and EF is a ratio. Nearest-neighbour
rotation also enlarges masks slightly through edge stair-stepping, which is why
both volumes grew rather than shrank.

**Three hypotheses tested, three rejected.** What remains is the definition of
the LV base in the masks, and the possibility that the reference EF was measured
with clinical software rather than derived from these masks at all — in which
case no formula applied to them reproduces it exactly. Calibration was kept as
the practical answer, with the bias reported openly.

---

## A wrong assumption that survived four modules

### The symptom
Running the pipeline end to end produced an EF bias of -9.4 %, and one patient
came out with a *negative* ejection fraction — physically impossible, since it
means the computed ES volume exceeded the ED volume.

### The investigation
Plotting LV volume across the cardiac cycle for that patient showed the curve
rising from 35 mL to 84 mL — for the **ground-truth** masks, not only ours. The
heart appeared to be filling rather than contracting.

The first hypothesis was that the volume formula was wrong. Counting raw LV
pixels per frame ruled that out: the area also grew from frame 0 to the last
frame, with no formula involved.

Checking `Info_4CH.cfg` for that patient gave the answer:

```
ED frame = 19,  ES frame = 1,  NbFrame = 19
```

The sequence ran **ES to ED**, the reverse of what every script assumed.

### Why it went unnoticed for so long
Early on, the ED/ES ordering *was* verified — `half_sequence` frame 0 was
compared with the standalone ED file using `np.array_equal`, and the last frame
with the ES file. Both matched. But that was done for `patient0001` only, and
the result was then treated as a property of the dataset rather than of one
patient. Every module built afterwards inherited the assumption.

An intermediate check made it worse: a script counting the ordering across
splits reported zero reversed sequences, which seemed to settle the question.
It had only been run on validation. Re-running it on training gave:

| Split | ED first | ES first |
|---|---|---|
| training | 781 | **19** |
| validation | 100 | 0 |

19 of 800 training sequences are reversed (2.4 %), and the ordering can differ
between the two views of the *same* patient — patient0006 is reversed in 4CH but
normal in 2CH.

### What it did and did not affect
- **Validation results were not affected**: that split contains no reversed
  sequences, so the segmentation and registration numbers reported above stand.
- **The EF calibration was affected**: it was measured on training patients,
  which do contain reversed sequences, and patient0006 fell within the first 50.

### The fix
Two functions in `loader.py`: one reads the true ED and ES frame numbers from
the cfg file, the other loads a sequence and reverses it when needed, so every
downstream step can safely assume index 0 is ED.

Verified across all 900 sequences: exactly one exception remains
(`patient0185`, 2CH), where the cfg says ED is first but the LV area is larger
in the last frame. Either a labelling inconsistency or an unusual case; noted
and left alone.

### Lessons
- **A check on one sample is not a check on the dataset.** The original
  verification was sound; generalising from it was not.
- **A negative result from a verification script deserves the same scrutiny as
  a positive one.** The "zero reversed sequences" output was believed without
  asking which split it had run on.
- **Metadata that is read should be used.** The cfg file was parsed early on,
  and the ED/ES fields were printed and discussed — and then not used. The
  correct answer was sitting in the data the whole time.
- **Physically impossible outputs are worth chasing.** A negative ejection
  fraction could have been dismissed as a bad segmentation on a hard case. It
  was the visible end of a bug affecting an entire split.

---

## Extending to both views

Segmentation was originally trained on 4CH ED frames only. Biplane EF needs an LV
mask in both views, so the preprocessing cache was rebuilt with the view in the
filename (`patient0001_4CH.npz`, `patient0001_2CH.npz`) and the model retrained
on both views together — 800 training samples instead of 400.

The previous 4CH-only checkpoint was kept rather than overwritten, so the two
could be compared directly on the same 4CH validation data:

| Structure | 4CH-only model | Both-views model |
|---|---|---|
| LV cavity | 0.937 +/- 0.032 | **0.947 +/- 0.027** |
| Myocardium | 0.852 +/- 0.063 | **0.871 +/- 0.041** |
| Left atrium | 0.838 +/- 0.087 | **0.866 +/- 0.080** |

Training on both views improved accuracy on 4CH alone, in every structure, with
lower variance — more data and more view diversity helped, even though the task
itself became harder.

**Comparison note:** these two models must be compared on 4CH data only. The
both-views model is evaluated on 100 sequences rather than 50, so a headline
"combined" number would change both the model and the evaluation set at once.

---

## Trying a transformer: PVTv2 with an attention-gated decoder

### The motivation
The receptive-field failure earlier in the project is a structural property of
CNNs: context is built up layer by layer. Self-attention gives every patch
access to the whole image from the first stage. The left atrium — the weakest
and least stable structure for the U-Net — is exactly the kind of region where
local texture is ambiguous and global position should help.

The encoder is PVTv2 rather than a plain ViT because a U-Net decoder needs
feature maps at several resolutions, which PVTv2's pyramid structure provides
and a plain ViT does not.

### A learning rate that was right for one half of the model
The first training run used a single lr = 1e-4 for the whole network, on the
reasoning that the encoder is pretrained and large updates would wash out its
ImageNet features. Loss fell far too slowly:

| epoch | U-Net | PVT at 1e-4 |
|---|---|---|
| 1 | 1.31 | 1.60 |
| 2 | 0.62 | 1.40 |
| 3 | 0.40 | 1.31 |
| 4 | 0.32 | 1.23 |

The reasoning was only half right. The encoder is pretrained; the decoder and
attention gates are not — they start from random weights and need to learn
quickly. One learning rate cannot serve both.

Fix: discriminative learning rates, 1e-4 for the encoder and 1e-3 for
everything else. Loss then fell normally, reaching 0.089 at epoch 15 against the
U-Net's 0.167.

**Lesson:** when part of a model is pretrained and part is not, they are two
different optimisation problems sharing one loop.

### Validation results

| Structure | View | U-Net | PVTv2 |
|---|---|---|---|
| LV cavity | 4CH | 0.947 | **0.951** |
| Myocardium | 4CH | **0.871 +/- 0.041** | 0.860 +/- 0.054 |
| Left atrium | 4CH | 0.866 +/- 0.080 | **0.895 +/- 0.051** |
| LV cavity | 2CH | 0.943 | **0.948** |
| Myocardium | 2CH | 0.865 | **0.869** |
| Left atrium | 2CH | 0.853 +/- **0.168** | **0.906 +/- 0.062** |

The prediction held. The left atrium in 2CH — the worst and least stable result
for the U-Net — improves most, with its standard deviation cut to a third.

The one regression is the myocardium in 4CH: a thin ring whose Dice depends
almost entirely on boundary precision.

---

## Chasing the myocardium: two hypotheses, one right

The transformer's only regression was the myocardium. Two explanations were
plausible, and they call for opposite fixes.

**Hypothesis A — an attention problem.** Dice and cross-entropy treat every
pixel equally, so most of the training signal comes from easy interior pixels.
Telling the model that boundaries matter more should help.

**Hypothesis B — an information problem.** The PVTv2 encoder reduces resolution
fourfold at its first stage. If the fine boundary detail is already gone, no
amount of emphasis can recover it, and only an architectural change would help.

### Testing A: a boundary-weighted loss
A weight map was built from the ground-truth mask: a morphological gradient
(max-pooling as dilation, minus its negative counterpart as erosion) marks the
edges, then a second pooling spreads the weight into a band around them. Errors
inside that band count three times as much.

The map was inspected visually before any training — weights ranged from 1.0 to
3.0, covering 10.7 % of pixels, and the band traced the mask edges exactly.
Verifying the tool first was worth it: a weight map that highlighted the wrong
pixels would have trained the model to care about the wrong thing, and the loss
curve would not have revealed it.

Result on the target structure: myocardium 0.860 -> **0.862**, a change of 0.002
against a standard deviation of 0.054. In 2CH the left atrium's spread got
*worse* (0.062 -> 0.103).

**Hypothesis A rejected**, and Hypothesis B looked confirmed. That conclusion was
recorded — and it turned out to be wrong.

### Testing B: reverse attention
The architectural fix came from RTA-Former (Li, Yi, Uneri, Niu & Jones, EMBC
2024), which targets exactly this problem in polyp segmentation. Its core idea
is one line: subtract the attention map from 1.

An ordinary attention gate asks "which regions matter?", and the model answers
with the structure's interior, because that is what drives most of the loss.
Inverting the map leaves the regions the model is *least* confident about —
which is where the boundary is. Those features are refined separately and added
back, so the decoder receives both the confident interior and a processed
boundary signal.

Two differences from the paper, stated for honesty: the paper reuses a
transformer stage inside the reverse branch, and adds a learnable feature
fusion. Neither was implemented in the first version.

| Structure (4CH) | U-Net | PVT | PVT + boundary loss | PVT + reverse attention |
|---|---|---|---|---|
| LV cavity | 0.947 | 0.951 | 0.948 | **0.951** |
| Myocardium | 0.871 | 0.860 | 0.862 | **0.872** |
| Left atrium | 0.866 | 0.895 | 0.901 | **0.902** |

**Hypothesis B was also wrong.** Reverse attention adds no resolution
whatsoever, yet it closed the myocardium gap and, for the first time, beat the
U-Net on that structure.

So the information was never missing. The decoder was simply not using it: the
ordinary attention gates were suppressing the periphery, which is precisely the
part the myocardium consists of.

**Lesson:** "the loss did not fix it, so the information must be missing" is a
tempting inference and an invalid one. A third possibility — the information is
present but discarded downstream — was not considered until a paper suggested it.

### Reproducing the paper's ablation
The paper reports that the transformer version of reverse attention gains
roughly twice what a convolutional one does, so the convolutional result alone
would have been ambiguous: a null result could mean "reverse attention does not
help here" or "we tested the weak variant". Both were therefore run.

| Model | Params | LV (4CH) | Myocardium (4CH) | Left atrium (4CH) |
|---|---|---|---|---|
| U-Net | 2.0 M | 0.947 | 0.871 | 0.866 |
| PVT + attention gate | 4.5 M | 0.951 | 0.860 | 0.895 |
| PVT + boundary loss | 4.5 M | 0.948 | 0.862 | 0.901 |
| PVT + reverse attention (conv) | 5.0 M | 0.951 | **0.872** | **0.902** |
| PVT + reverse attention (transformer) | 5.8 M | **0.952** | 0.872 | 0.901 |

The transformer variant gained nothing, and was slightly worse in 2CH
(myocardium 0.868 vs 0.875). This does not reproduce the paper's ablation, and
the differences in setup are worth stating: the reverse branch here uses a
self-attention block written for this project rather than a reused PVT stage,
attention is computed on a reduced 16x16 grid to stay affordable on CPU, the
paper used PVTv2-B5 (~250 M parameters) against B0 here, and the task is
different.

The null result does answer one question cleanly. Parameter counts rise at every
step of the table, so a natural objection is that the myocardium fix came from
capacity rather than mechanism. If that were true, 5.8 M should have beaten
5.0 M. It did not. **The gain came from reverse attention, not from size.**

The convolutional variant was chosen: equal accuracy, fewer parameters, simpler.

---

## End-to-end results: three architectures, one outcome

Every stage run together — model-predicted masks, propagated by registration,
no ground truth anywhere in the path.

| Metric | U-Net | PVT | PVT + RA |
|---|---|---|---|
| LV Dice, ED (4CH) | 0.946 | 0.951 | 0.951 |
| LV Dice, ES (4CH) | 0.903 | **0.908** | 0.900 |
| LV Dice, ED (2CH) | 0.943 | 0.947 | 0.946 |
| LV Dice, ES (2CH) | **0.878** | 0.870 | 0.868 |
| EF bias | -4.2 % | **-4.0 %** | -4.1 % |
| EF SD | 6.0 % | **5.6 %** | 5.7 % |
| EF mean absolute error | 5.3 % | 5.2 % | 5.2 % |
| Normal/Reduced agreement | 44/50 | 44/50 | 44/50 |

Three architectures, spanning 2.0 M to 5.0 M parameters and real differences in
segmentation quality, produce **identical clinical classification** and mean
absolute errors within 0.1 points of each other.

Two details make the reason concrete:

- The EF calibration offset measured on training was +1.13, +1.04 and +0.95 for
  the three models, and the standard deviation of the EF error was **exactly
  6.4 % for all three**. The random part of the EF error does not depend on the
  segmentation model at all.
- Reverse attention was the best model on segmentation, yet slightly *worse* on
  the propagated ES mask (0.900 vs 0.908). A better starting mask does not
  guarantee a better mask after nineteen registration steps.

The bottleneck was never segmentation. It is the geometric assumptions in
Simpson's method, and the accuracy lost while propagating the mask to ES.

**Lesson:** the component that is most interesting to improve is not necessarily
the one limiting the result. Measuring where the error actually comes from
should precede choosing what to optimise.

---

## The test set, used once

Every number above was measured on validation, and every decision — architecture,
loss, learning rates, propagation versus direct segmentation, mono-plane versus
biplane, the calibration method — was made by looking at those numbers. They are
therefore optimistic by an unknown amount. The test set exists to measure that
amount.

It was run once, with the pipeline frozen: PVTv2 + reverse attention, the
training-derived offset, no changes afterwards.

| Metric | Validation | Test |
|---|---|---|
| LV Dice, ED (4CH) | 0.951 +/- 0.022 | 0.946 +/- 0.020 |
| LV Dice, ES (4CH) | 0.900 +/- 0.035 | 0.882 +/- 0.051 |
| LV Dice, ED (2CH) | 0.946 +/- 0.023 | 0.935 +/- 0.042 |
| LV Dice, ES (2CH) | 0.868 +/- 0.067 | 0.871 +/- 0.053 |
| EF bias | -4.1 % | -4.7 % |
| EF SD | 5.7 % | 6.8 % |
| EF mean absolute error | 5.2 % | 6.6 % |
| Normal/Reduced agreement | 44/50 | **40/50** |

Segmentation barely moved. EF degraded more: the mean absolute error rose by 1.4
points and four more patients crossed the classification threshold the wrong way.

That pattern is consistent with where the tuning happened. Architecture choices
were made on segmentation Dice, and those transferred. The EF pipeline has more
free choices downstream — which variant of Simpson's method, how the calibration
offset is measured, propagation versus direct segmentation — and each was picked
by looking at validation EF. The optimism accumulated there.

One thing transferred cleanly: the calibration offset was fitted on training and
moved the bias by only 0.6 points between two entirely different cohorts
(-4.1 % to -4.7 %). Its failure mode is not instability but a persistent offset
from the training measurement, which the README states as a limitation.

**Lesson:** the size of the validation-to-test drop is itself a measurement. It
says how many decisions were made on validation and how much they were worth.

---

## Deployment: ONNX, quantization, Docker, CI

### Why
Until this point the model existed only as a PyTorch `.pt` checkpoint, and every
script that used it needed PyTorch and timm installed. In medical imaging a
model usually runs inside device or clinical software, not inside a Python
research environment. ONNX is a framework-independent format that ONNX Runtime
(and C++/C# runtimes) can execute, so exporting to it removes the PyTorch
dependency from inference.

### What was added
- `export_onnx.py` exports the PVTv2 + reverse-attention model (fixed 256x256
  input, dynamic batch) and immediately compares its output with PyTorch's on
  the same random inputs: largest logit difference and the fraction of pixels
  with an identical predicted class.
- `quantize_onnx.py` does static INT8 quantization (QDQ format, per-channel
  weights) calibrated on a random sample of real preprocessed training images.
- `benchmark_onnx.py` reports file size, CPU latency and per-structure Dice for
  PyTorch, ONNX FP32 and ONNX INT8.
- `infer.py` runs the whole pipeline on one patient from two NIfTI files and
  prints EDV, ESV, EF and the class as JSON.
- `Dockerfile` builds an inference image that contains only the inference code
  and ONNX Runtime; the model and the data are mounted, not baked in.
- CI now has three jobs: the fast unit tests, an ONNX job, and a Docker build.

### Decisions
- **Calibration data.** Static quantization measures activation ranges on a
  calibration set, so the set must look like the real inputs. Random noise gives
  the wrong ranges; it is allowed only as a smoke test (`--synthetic`).
- **Quantization is judged on Dice, not on speed.** A quantized model that is
  faster but segments worse is a regression, so the benchmark reports Dice
  against ground truth for every variant. INT8 is also only faster on CPUs with
  fast 8-bit integer instructions.
- **The EF offset belongs to the model it was measured for.** The +0.95 offset
  was measured for the FP32 PyTorch model. A quantized copy is a different model
  and would need its own offset, which is why `infer.py` takes `--ef-offset`.
- **CI uses random weights.** Checkpoints are not in the repository, so the CI
  job tests that the export computes the same function as PyTorch and that the
  scripts run. It says nothing about the trained model's accuracy.

### Found while writing it
- **A failed segmentation could be reported as "Normal".** If the model finds no
  LV, the EDV is 0, `ejection_fraction` returns NaN, and `classify_ef(NaN)`
  returns "Normal" because `NaN < 50` is False. `infer.py` now raises an error
  instead of printing a class. The same behaviour still exists in
  `evaluation/volume.py` and has not been changed there.
- **A reversed sequence is visible in the output.** If a sequence is fed in
  ES -> ED order, EF comes out negative, as it did in the bug described earlier.
  `infer.py` reads the ED/ES frame numbers from `Info_*.cfg` when given, and adds
  a warning to its output when the EF is negative.
- **`timm` was missing from `requirements.txt`**, although the model files
  import it. A fresh install would have failed.
- **`data/loader.py` contains absolute Windows paths** to the local dataset
  folder. `infer.py` does not depend on them, but they are in a public
  repository and should become a configuration setting.

### Results
Run on the trained PVTv2 + reverse-attention model, on 100 validation images
(50 patients x 2 views, ED frames), 12-thread Intel CPU, batch 1, median of 50
timed runs after 10 warm-up runs.

| Variant | Size (MB) | Median ms | p95 ms | LV cavity | Myocardium | Left atrium |
|---|---|---|---|---|---|---|
| PyTorch FP32 | - | 330.0 | 407.4 | 0.949 | 0.874 | 0.906 |
| ONNX Runtime FP32 | 20.23 | 50.2 | 63.8 | 0.949 | 0.874 | 0.906 |
| ONNX Runtime INT8 | 5.83 | 64.6 | 77.2 | 0.948 | 0.872 | 0.903 |

- ONNX FP32 reproduces PyTorch exactly: the predicted class is identical on
  100.00 % of pixels and the Dice values are the same to three decimals. It is
  about 6.6x faster.
- INT8 shrank the file 3.5x, but it was **slower** than FP32 (64.6 vs 50.2 ms)
  and cost 0.001-0.003 Dice per structure; it agrees with FP32 on 98.92 % of
  pixels. The expectation that quantization speeds up inference did not hold on
  this CPU. The cause was not investigated, so none is claimed.
- Only segmentation Dice was measured. The effect of INT8 on end-to-end EF was
  not, and its EF offset has not been re-measured.

### Status
Done on the real model: ONNX export (confirmed by the PyTorch-vs-ONNX
agreement above), INT8 quantization, and the benchmark. Not yet confirmed:
`infer.py` on a real patient, the Docker build, and the new CI jobs on GitHub.

**Lesson:** a deployment path that only exists on paper is not evidence. The
parity check turns "I exported it" into "the exported model computes the same
function". And an optimisation has to be measured on the hardware it will run
on: the quantized model was smaller and slightly less accurate, and also slower.

---

## Conventions adopted along the way

- **Change one thing at a time.** Every fix above was isolated, so its effect
  could be attributed.
- **Always compare against the simplest possible method.** A metric with no
  baseline is not evidence.
- **Look at the output, not only the metric.** Several problems in this project
  were visible in images before they were visible in numbers.
- **Test the measurement code before trusting it.** The volume formula was tested
  on ground-truth masks; the boundary weight map was inspected before training on
  it; the visualization was found to be wrong before the model was blamed.
- **Fit corrections on training data, report on validation — and fit them under
  the conditions they will be used in.**
- **Prefer stability over a marginally better mean.** Twice — biplane vs
  mono-plane, and propagation vs direct ES segmentation — the option with the
  worse headline number was chosen because its failures were smaller.
- **Prefer the simpler model when results are equal.** The convolutional reverse
  attention matched the transformer variant with fewer parameters.
- **A failed fix narrows the cause; it does not identify it.** Twice the
  conclusion drawn from a null result was too strong and later proved wrong.
- **Check that the end metric is sensitive to the component being improved**
  before spending effort on it.
- **Touch the test set once.** Everything else is validation.
- **Cache expensive steps.** Preprocessing writes one `.npz` per patient per view;
  trained models are saved to disk, so evaluation does not require retraining.
- **Long runs write results to CSV after every patient** and save a model
  checkpoint after every epoch, so hours of computation survive an interruption.

---

## v2: repeating the architecture comparison with seeds (branch `v2-experiments`)

Started 2026-12-07. Everything in this section is on the validation split
(50 patients). The test split has not been read.

### Why

The earlier comparison (U-Net 0.947 vs PVTv2-RTA 0.951 LV Dice, 4CH) came from
one training run per model, with no fixed seed. A difference of 0.004 cannot be
interpreted without knowing how much a single model moves between runs.

### What was added

- `train.py`: one training script for all four models, with `--seed`,
  `--train-fraction` (patient-level, nested subsets), GPU support, and
  validation Dice recorded after every epoch. Defaults match the earlier
  scripts (15 epochs, batch 8, same loss and learning rates).
- `data/subsets.py` and `tests/test_subsets.py`: patient-level subset
  selection and 11 tests for it.

### Check that the new code matches the old

`python train.py --model unet --eval-only --weights models/unet_ed_both_views.pt`
on the existing U-Net weights gave 4CH LV 0.947, myocardium 0.871, LA 0.866,
the same as the README table (2CH: 0.943, 0.865, 0.853; mean 0.8907). The new
evaluation code therefore reproduces the old numbers.

### Stage 2: four models x three seeds (0, 1, 2), 15 epochs, 100 % of patients

Run on Kaggle (Tesla T4), about 3.5 minutes per run. Mean Dice over the three
structures and both views; mean +/- standard deviation over seeds.

| Model | Last epoch | Mean of epochs 11-15 |
|---|---|---|
| U-Net | 0.8994 +/- 0.0039 | 0.8950 +/- 0.0027 |
| PVTv2 (attention gate) | 0.9011 +/- 0.0037 | 0.9040 +/- 0.0014 |
| PVTv2-RTA | 0.9040 +/- 0.0021 | 0.9049 +/- 0.0006 |
| PVTv2-RTA-transformer | 0.9033 +/- 0.0034 | 0.9039 +/- 0.0017 |

LV Dice, 4CH, last epoch: 0.9453 +/- 0.0047, 0.9467 +/- 0.0042,
0.9480 +/- 0.0010, 0.9503 +/- 0.0012.

### What it shows

- **Last-epoch numbers do not separate the models.** The ranges across seeds
  overlap for every pair.
- **Part of the noise is epoch-to-epoch.** Within one run, mean Dice moves by
  about 0.003-0.005 (standard deviation) over the last five epochs, and LA Dice
  by about 0.01. Reporting the last epoch alone is therefore partly luck.
- **Averaged over epochs 11-15, the three PVTv2 models are above the U-Net by
  about 0.009 mean Dice**, and each PVTv2 seed is above each U-Net seed. The
  gain is mostly in myocardium and left atrium, not in the LV cavity. With
  three seeds this is moderate evidence, not proof.
- **The three PVTv2 decoders are indistinguishable** (0.9040, 0.9049, 0.9039).
  The earlier conclusion that reverse attention improves on the attention gate
  was drawn from one run per model and is not supported by three.
- **The U-Net had not converged at 15 epochs.** Its best epoch was 14 or 15 in
  every run; the PVTv2 models peaked between epochs 9 and 14. Some of the gap
  to the U-Net may therefore be a training-length effect.

### Consequences for the README (to apply when v2 is merged)

- Replace single-run validation numbers with mean +/- SD over seeds.
- Withdraw or soften the claim that reverse attention beats the attention gate.
- State the U-Net vs PVTv2 difference as about 0.009 mean Dice, mostly outside
  the LV cavity, with the caveats above.

### Open decisions

- Number of epochs for all later experiments. A 40-epoch run of U-Net and
  PVTv2-RTA (seed 0) is being used to decide.
- Which PVTv2 variant to carry forward. Proposed: PVTv2-RTA, because the ONNX
  and Docker path is built on it and no variant is measurably better.
- How to report a run: last epoch, mean of the last five, or best-on-validation
  (the last is optimistic when reported on the same split).

Raw outputs: `stage2_results.zip` from the Kaggle notebook (config, per-epoch
metrics and final scores for each run; no model weights).

### 40-epoch check (seed 0, validation only)

One run each of U-Net and PVTv2-RTA for 40 epochs, to choose the training
length. Mean Dice (3 structures, both views) averaged over blocks of five
epochs; the SD is across the epochs inside the block. The log line for U-Net
epoch 24 was lost, so that block has four values.

| Epochs | U-Net | SD | PVTv2-RTA | SD | Difference |
|---|---|---|---|---|---|
| 11-15 | 0.8920 | 0.0090 | 0.9041 | 0.0015 | 0.0121 |
| 16-20 | 0.8936 | 0.0110 | 0.9054 | 0.0034 | 0.0119 |
| 21-25 | 0.8980 | 0.0051 | 0.9099 | 0.0013 | 0.0120 |
| 26-30 | 0.8969 | 0.0043 | 0.9095 | 0.0015 | 0.0126 |
| 31-35 | 0.8982 | 0.0031 | 0.9087 | 0.0011 | 0.0105 |
| 36-40 | 0.9007 | 0.0010 | 0.9098 | 0.0014 | 0.0091 |

- Both models flatten at about epoch 21. PVTv2-RTA stays between 0.907 and
  0.912 from epoch 21 to 40 while its training loss falls from 0.07 to 0.04:
  no drop from overfitting. U-Net gains about 0.003 more by epoch 40.
- 15 epochs was too short for both models, not only for U-Net.
- The gap stays between 0.009 and 0.013 in every block, so it is not explained
  by U-Net being under-trained. One seed only.
- Best-on-validation is optimistic: U-Net best epoch 0.9037 against a plateau
  mean of about 0.898.

Rule adopted for later experiments (2026-12-07): 30 epochs for every model;
the reported number of a run is the mean of its last five epochs (26-30), then
mean and SD over three seeds. Best-on-validation is not reported. For the
label-fraction experiments the number of optimiser steps, not epochs, may need
to be held fixed; to be decided at that stage.

Raw outputs: `e40_results.zip`.

### Stage 3: one encoder architecture, three sets of pretrained weights

Code: `models/convnext_unet.py` (commit `c0df1d2`). ConvNeXt-Tiny encoder with
the reverse-attention decoder of PVTv2-RTA; only the encoder's starting weights
change: ImageNet-1k supervised (torchvision), PanEcho (supervised multi-task on
about one million echo videos; weights CC BY-NC-SA 4.0) and DINOv3
(self-supervised on natural images, distilled ConvNeXt-Tiny, loaded through
timm; DINOv3 License). No fine-tuned weights are published. The ConvNeXt
models normalise the input with the ImageNet mean and SD (the values torchvision
and timm report for these weights were read on Kaggle and match the code); the
PVTv2 models do not normalise, which is an open difference between the two
families.

Run on Kaggle as a background version (`echo-stage3`, version 1): 5 models x
seeds 0, 1, 2, 30 epochs, 100 % of the training patients, validation only.
Reported number per run = mean of epochs 26-30; then mean +/- SD over seeds.

| Model | Parameters | Mean Dice | LV 4CH | Myo 4CH | LA 4CH | LV 2CH | Myo 2CH | LA 2CH |
|---|---|---|---|---|---|---|---|---|
| U-Net (from scratch) | 2.0 M | 0.8953 +/- 0.0020 | 0.9455 | 0.8597 | 0.8812 | 0.9418 | 0.8608 | 0.8826 |
| PVTv2-RTA (ImageNet) | 5.0 M | 0.9090 +/- 0.0017 | 0.9503 | 0.8728 | 0.8979 | 0.9469 | 0.8782 | 0.9077 |
| ConvNeXt-T, ImageNet | 38.3 M | 0.9105 +/- 0.0008 | 0.9533 | 0.8814 | 0.8920 | 0.9492 | 0.8831 | 0.9041 |
| ConvNeXt-T, PanEcho | 38.3 M | 0.9127 +/- 0.0006 | 0.9538 | 0.8811 | 0.9014 | 0.9494 | 0.8835 | 0.9070 |
| ConvNeXt-T, DINOv3 | 38.3 M | 0.9067 +/- 0.0001 | 0.9493 | 0.8753 | 0.8903 | 0.9463 | 0.8762 | 0.9028 |

Differences in mean Dice, seed by seed (seeds 0, 1, 2):
- PanEcho - ImageNet: +0.0012, +0.0035, +0.0020 (mean +0.0022)
- DINOv3 - ImageNet: -0.0048, -0.0031, -0.0035 (mean -0.0038)
- ConvNeXt ImageNet - PVTv2-RTA: +0.0019, +0.0029, -0.0001 (mean +0.0016)
- PVTv2-RTA - U-Net: +0.0124, +0.0115, +0.0172 (mean +0.0137)

What this shows, and what it does not:
- With all 400 training patients, the three pretrained ConvNeXt encoders are
  within 0.006 mean Dice of each other. Echo pretraining (PanEcho) is ahead of
  ImageNet in all three seeds, by about 0.002; the gain is almost entirely in
  the left atrium of the 4CH view (0.892 -> 0.901). LV and myocardium are equal.
- DINOv3 is below ImageNet in all three seeds. Its learning rate was not tuned
  and it is loaded through a different library (timm) than the other two
  (torchvision), so this is a result for this setup, not a general statement
  about DINOv3.
- ConvNeXt-Tiny with ImageNet weights is not distinguishable from PVTv2-RTA,
  which has an encoder one eighth the size.
- The SD here is over training seeds only. It does not include the uncertainty
  from having 50 validation patients, so differences of 0.002 should not be
  called significant without a paired per-patient analysis.
- U-Net seed 2 had one bad epoch inside the reporting window (epoch 28: 0.8531,
  neighbours about 0.90), which lowers its number from about 0.903 to 0.8931.
  It is kept, because the reporting rule was fixed before the run.
- Time per epoch on one T4: ConvNeXt 42 s, U-Net 14.5 s, PVTv2-RTA 10.6 s.

Numbers: `results/stage3_summary.csv`, `results/stage3_per_run.csv`.
Raw outputs: `stage3_results.zip`; last-epoch weights are in the output of the
Kaggle notebook version (private).

### Stage 4: fewer labelled patients (10 % so far)

Design. Training fractions 10 / 25 / 50 / 100 % of the 400 training patients
(40 / 100 / 200 / 400), nested patient-level subsets from `data/subsets.py`
with `--subset-seed 0`, the same five models and seeds 0, 1, 2, the same 50
validation patients. Every run trains for the same 3000 optimiser steps
(`--epochs 30 --steps-per-epoch 100`, commit `3ba35d1`), so a run on 40
patients differs from a run on 400 only in how many patients it saw, not in
how long it trained. At 100 % this is identical to stage 3 (800 samples / batch
8 = 100 steps), so those runs are reused. Reporting rule unchanged: mean of the
last five evaluations, then mean +/- SD over seeds.

Result for 10 % (Kaggle `echo-stage4-f10`, version 1), next to 100 %:

| Model | 100 % (400 patients) | 10 % (40 patients) | Drop |
|---|---|---|---|
| U-Net (from scratch) | 0.8953 +/- 0.0020 | 0.8600 +/- 0.0016 | 0.035 |
| PVTv2-RTA (ImageNet) | 0.9090 +/- 0.0017 | 0.8756 +/- 0.0025 | 0.033 |
| ConvNeXt-T, ImageNet | 0.9105 +/- 0.0008 | 0.8738 +/- 0.0028 | 0.037 |
| ConvNeXt-T, PanEcho | 0.9127 +/- 0.0006 | 0.8905 +/- 0.0016 | 0.022 |
| ConvNeXt-T, DINOv3 | 0.9067 +/- 0.0001 | 0.8583 +/- 0.0063 | 0.048 |

Differences at 10 %, seed by seed (seeds 0, 1, 2):
- PanEcho - ImageNet: +0.0160, +0.0151, +0.0187 (mean +0.0166; at 100 % it was +0.0022)
- DINOv3 - ImageNet: -0.0074, -0.0210, -0.0181 (mean -0.0155)
- ConvNeXt ImageNet - PVTv2-RTA: -0.0013, +0.0029, -0.0068 (mean -0.0018)
- PVTv2-RTA - U-Net: +0.0161, +0.0129, +0.0179 (mean +0.0156)

Per structure at 10 % (4CH LV / myo / LA, then 2CH LV / myo / LA):
- U-Net 0.930 / 0.828 / 0.830, 0.920 / 0.823 / 0.829
- PVTv2-RTA 0.935 / 0.838 / 0.851, 0.930 / 0.838 / 0.861
- ConvNeXt ImageNet 0.933 / 0.843 / 0.848, 0.929 / 0.845 / 0.846
- ConvNeXt PanEcho 0.942 / 0.854 / 0.872, 0.938 / 0.860 / 0.877
- ConvNeXt DINOv3 0.925 / 0.822 / 0.830, 0.920 / 0.820 / 0.834

What this shows:
- The advantage of echo pretraining grows when labels are scarce: 0.002 with
  400 patients, 0.017 with 40, in every seed and in all six structure/view
  scores. PanEcho loses 0.022 going from 400 to 40 patients; the other four
  models lose 0.033 to 0.048.
- PanEcho with 40 labelled patients (0.8905) is within 0.005 of the U-Net
  trained from scratch on 400 (0.8953).
- ImageNet ConvNeXt-Tiny and PVTv2-RTA remain indistinguishable.
- DINOv3 in this setup is the weakest pretrained encoder and at 10 % is not
  distinguishable from the U-Net (untuned learning rate, different library;
  same caveat as stage 3).

Limits that must stay attached to these numbers:
- One subset of 40 patients (`--subset-seed 0`). The SD covers training
  randomness only, not which 40 patients were drawn and not the 50 validation
  patients. Repeating with other subset seeds is the missing check.
- Mild overfitting at 10 %: every model peaks early (best epoch 3 to 16) and
  the pretrained ones then lose 0.002 to 0.004 by the end, with training loss
  near 0.015. The fixed rule (last five evaluations) is kept, so the reported
  numbers are slightly below each model's peak; the ranking is the same in the
  block of epochs 6-10 (PanEcho 0.894, PVTv2-RTA 0.879, ImageNet 0.879,
  DINOv3 0.864, U-Net 0.857).
- Validation only. Nothing here has touched a test set.

Numbers: `results/stage4_summary.csv`, `results/stage4_per_run.csv`.
Raw outputs: `stage4_f10_results.zip`.

### Stage 4, complete: 10 / 25 / 50 / 100 % of the training patients

25 % and 50 % were run the same way as 10 % (Kaggle `echo-stage4-f25` and
`echo-stage4-f50`, version 1 each; code `8c92feb`, training code unchanged
since `3ba35d1`; PyTorch 2.11.0+cu130 in every stage-3 and stage-4 run). All
60 runs completed 30 evaluations. The subsets are nested: the 40 patients are
inside the 100, inside the 200, inside the 400.

Mean Dice (3 structures, both views), mean +/- SD over seeds 0, 1, 2:

| Model | 10 % (40) | 25 % (100) | 50 % (200) | 100 % (400) |
|---|---|---|---|---|
| U-Net (from scratch) | 0.8600 +/- 0.0016 | 0.8841 +/- 0.0018 | 0.8947 +/- 0.0010 | 0.8953 +/- 0.0020 |
| PVTv2-RTA (ImageNet) | 0.8756 +/- 0.0025 | 0.8957 +/- 0.0011 | 0.9035 +/- 0.0010 | 0.9090 +/- 0.0017 |
| ConvNeXt-T, ImageNet | 0.8738 +/- 0.0028 | 0.8961 +/- 0.0021 | 0.9059 +/- 0.0009 | 0.9105 +/- 0.0008 |
| ConvNeXt-T, PanEcho | 0.8905 +/- 0.0016 | 0.9065 +/- 0.0002 | 0.9109 +/- 0.0003 | 0.9127 +/- 0.0006 |
| ConvNeXt-T, DINOv3 | 0.8583 +/- 0.0063 | 0.8863 +/- 0.0024 | 0.9032 +/- 0.0042 | 0.9067 +/- 0.0001 |

PanEcho - ImageNet (same architecture), seeds 0, 1, 2 and mean:

| Labels | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|
| 10 % | +0.0160 | +0.0151 | +0.0187 | +0.0166 |
| 25 % | +0.0122 | +0.0083 | +0.0107 | +0.0104 |
| 50 % | +0.0044 | +0.0058 | +0.0049 | +0.0050 |
| 100 % | +0.0012 | +0.0035 | +0.0020 | +0.0022 |

The same difference by structure (4CH LV / myo / LA, 2CH LV / myo / LA):
- 10 %: +0.009 / +0.012 / +0.024, +0.009 / +0.016 / +0.031
- 25 %: +0.006 / +0.007 / +0.020, +0.007 / +0.006 / +0.017
- 50 %: +0.003 / +0.004 / +0.012, +0.003 / +0.001 / +0.007
- 100 %: +0.001 / -0.000 / +0.009, +0.000 / +0.000 / +0.003

Other differences in mean Dice (mean over seeds) at 10 / 25 / 50 / 100 %:
- DINOv3 - ImageNet: -0.0155 / -0.0099 / -0.0027 / -0.0038
  (at 50 % by seed: -0.0084, +0.0010, -0.0006; not consistent there)
- ConvNeXt ImageNet - PVTv2-RTA: -0.0018 / +0.0005 / +0.0024 / +0.0016
- PVTv2-RTA - U-Net: +0.0156 / +0.0115 / +0.0088 / +0.0137
- PanEcho - U-Net: +0.0305 / +0.0224 / +0.0162 / +0.0175

What this shows:
- The advantage of echo pretraining over ImageNet pretraining shrinks
  monotonically as labels are added: 0.017, 0.010, 0.005, 0.002. It has the
  same sign in all 12 seed-level comparisons. It is largest in the left atrium
  at every label level and nearly absent for LV and myocardium at 100 %.
- Label efficiency: PanEcho with 100 patients (0.9065) is above U-Net with 400
  (0.8953) and within 0.003 of PVTv2-RTA with 400 (0.9090). PanEcho with 200
  patients (0.9109) matches ImageNet ConvNeXt with 400 (0.9105).
- U-Net from scratch gains almost nothing from 200 to 400 patients
  (0.8947 -> 0.8953); the pretrained models still gain 0.002 to 0.006.
- ImageNet ConvNeXt-Tiny and PVTv2-RTA are within 0.003 at every level.
- DINOv3 in this setup is below ImageNet at low label counts and roughly equal
  from 50 % up. Same caveat as before: untuned learning rate, different
  library.

Limits (unchanged): one nested family of patient subsets (`--subset-seed 0`);
SD is over training seeds only; validation only; mild overfitting at 10 %.
A repeat of 10 % with subset seeds 1, 2, 3 (Kaggle `echo-stage4-f10-subsets`)
was started on 2026-12-11 to measure the effect of which patients are drawn.

Numbers for all four levels: `results/stage4_summary.csv`,
`results/stage4_per_run.csv` (60 runs).
Raw outputs: `stage4_f25_results.zip`, `stage4_f50_results.zip`.

### Known confound in the DINOv3 arm (found 2026-12-11)

The ImageNet and PanEcho encoders are torchvision ConvNeXt-Tiny, which trains
with stochastic depth (drop probability rising linearly to 0.1 over the 18
blocks; checked with torchvision 0.29.2). The DINOv3 encoder is built through
timm, whose default is no stochastic depth (checked with timm 1.0.31: no
DropPath modules). So in every stage-3 and stage-4 run the DINOv3 arm had less
regularisation than the other two, on top of its untuned learning rate. This
may contribute to its deficit at low label counts; the size of the effect is
not known. The PanEcho-versus-ImageNet comparison is not affected (same
library, same settings).

To do before any statement about DINOv3: rebuild that encoder with
`drop_path_rate=0.1` and repeat at least 10 % and 100 % with seeds 0, 1, 2.
Until then the DINOv3 numbers are reported as "this setup only".

Other things the fine-tuning recipe does not include, by choice, so that only
the pretraining source varies: frozen-encoder evaluation, adapters / LoRA,
data augmentation, learning-rate schedule, weight decay, the temporal part of
PanEcho, and end-systolic frames.

### Stage 4-b: is the 10 % result specific to one draw of 40 patients?

The 10 % experiment was repeated with three other patient subsets
(`--subset-seed 1, 2, 3`, training seed 0; Kaggle `echo-stage4-f10-subsets`,
version 1, code `8c92feb`, 15 runs, all complete). The four subsets are almost
disjoint: any two share 2 to 4 of their 40 patients. Subset 0 below is the
seed-0 run of the original 10 % experiment.

Mean Dice (3 structures, both views), mean of the last five evaluations:

| Subset | U-Net | PVTv2-RTA | ConvNeXt ImageNet | ConvNeXt PanEcho | ConvNeXt DINOv3 |
|---|---|---|---|---|---|
| 0 | 0.8581 | 0.8742 | 0.8729 | 0.8889 | 0.8655 |
| 1 | 0.8513 | 0.8700 | 0.8741 | 0.8911 | 0.8633 |
| 2 | 0.8631 | 0.8773 | 0.8793 | 0.8922 | 0.8587 |
| 3 | 0.8490 | 0.8694 | 0.8747 | 0.8940 | 0.8628 |
| Mean | 0.8554 | 0.8727 | 0.8752 | 0.8916 | 0.8626 |
| SD over subsets | 0.0064 | 0.0037 | 0.0028 | 0.0022 | 0.0029 |

Differences per subset (0, 1, 2, 3), mean, SD:
- PanEcho - ImageNet: +0.0160, +0.0170, +0.0129, +0.0193; mean +0.0163, SD 0.0027
- PanEcho - PVTv2-RTA: +0.0147, +0.0211, +0.0149, +0.0247; mean +0.0188
- PanEcho - U-Net: +0.0308, +0.0398, +0.0291, +0.0450; mean +0.0362
- DINOv3 - ImageNet: -0.0074, -0.0107, -0.0206, -0.0119; mean -0.0127
- ConvNeXt ImageNet - PVTv2-RTA: -0.0013, +0.0040, +0.0019, +0.0053; mean +0.0025
- PVTv2-RTA - U-Net: +0.0161, +0.0187, +0.0142, +0.0204; mean +0.0173

What this shows:
- The PanEcho advantage at 40 patients is not an accident of one draw: it is
  +0.013 to +0.019 in four nearly disjoint subsets, PanEcho is ranked first in
  all four, and the difference is positive in all six structure/view scores in
  every subset.
- Which 40 patients are drawn moves a model's score more than the training
  seed does for the U-Net (SD 0.0064 over subsets vs 0.0016 over seeds) and
  about as much for the others. PanEcho varies least (0.0022).
- ImageNet ConvNeXt-Tiny vs PVTv2-RTA stays within 0.005 either way.

Still not covered: the 50 validation patients are the same in every run, and
only one training seed was used for subsets 1 to 3. DINOv3 numbers carry the
stochastic-depth confound noted above.

Numbers: `results/stage4_f10_subsets_per_run.csv`.
Raw outputs: `stage4_f10_subsets_results.zip`.

## Stage 5b: robustness to image perturbations (2026-12-15)

No training. The saved last-epoch weights of 30 runs (5 models x 100 % and
10 % labels x seeds 0, 1, 2; from `echo-stage3` and `echo-stage4-f10`) were
evaluated on the 100 validation images under 45 perturbations from
`evaluation/perturbations.py` (13 perturbations: intensity, artifact,
geometry) plus the unchanged images. Script: `evaluate_robustness.py`,
commit `82f2dcf`, Kaggle notebook `echo-stage5b`. Summary in
`results/stage5b_summary.csv`. "Drop" = Dice on unchanged images minus Dice
on changed images, computed per seed (paired) and then averaged.

Encoder audit (printed by `--audit-encoders` on Kaggle): ImageNet and
PanEcho encoders both have stochastic depth in 18 layers, 0 to 0.1; the
DINOv3 (timm) encoder has none. This confirms the DINOv3 confound noted
above and shows that the PanEcho vs ImageNet comparison is not affected by it.

Unchanged images, mean Dice (last-epoch weights, so close to but not equal
to the stage 3 / 4 numbers, which are means of epochs 26-30):

| Model | 100 % | 10 % |
|---|---|---|
| U-Net | 0.8995 | 0.8599 |
| PVTv2-RTA | 0.9094 | 0.8758 |
| ConvNeXt-ImageNet | 0.9122 | 0.8731 |
| ConvNeXt-PanEcho | 0.9137 | 0.8907 |
| ConvNeXt-DINOv3 | 0.9083 | 0.8581 |

Mean drop over all 45 conditions: 100 % U-Net 0.041, PVT 0.029,
ImageNet 0.024, PanEcho 0.024, DINOv3 0.026; 10 % U-Net 0.057, PVT 0.033,
ImageNet 0.027, PanEcho 0.025, DINOv3 0.035. On average PanEcho and
ImageNet are equally robust; the differences are in specific conditions.

Observations:
- U-Net (trained from scratch) is far more sensitive to brightness than the
  pretrained models: gain -12 dB drop 0.148 / 0.182 (100 % / 10 %) against
  0.007 to 0.020 for the others; TGC +18 dB 0.135 / 0.162 against 0.006 to
  0.021; dynamic range 30 dB 0.071 / 0.081 against 0.005 to 0.016.
- Geometric changes hurt every model: imaging depth 0.55, in-plane rotation
  +/-15 degrees and sector width 0.70 give drops of 0.04 to 0.30.
- DINOv3 at 10 % is the most sensitive ConvNeXt to rotation (drop 0.118 at
  -15 degrees, PanEcho 0.051). May be linked to its missing stochastic depth;
  stage 5e will tell.

PanEcho minus ImageNet difference in drop, paired over the 50 validation
patients (bootstrap, 2000 resamples, 95 % CI; negative = PanEcho drops less).
For this test the per-image Dice is the mean of the three structures, which
differs slightly from the headline "mean" (mean over structures and views of
per-view means):

| Condition | 100 % | 10 % |
|---|---|---|
| shadow 30 dB | -0.030 [-0.038, -0.022] | -0.030 [-0.039, -0.022] |
| reduced SNR 44 dB | -0.010 [-0.022, +0.002] | -0.045 [-0.069, -0.023] |
| reduced SNR 52 dB | +0.001 [-0.005, +0.007] | -0.019 [-0.035, -0.005] |
| gain -12 dB | +0.002 [-0.001, +0.004] | -0.012 [-0.016, -0.007] |
| TGC +18 dB | -0.000 [-0.003, +0.002] | -0.013 [-0.018, -0.008] |
| pixel resolution 112 | +0.014 [+0.008, +0.021] | +0.017 [+0.008, +0.027] |
| speckle smoothing 1.0 | +0.022 [+0.014, +0.030] | +0.005 [-0.004, +0.015] |
| imaging depth 0.55 | +0.011 [+0.001, +0.020] | +0.001 [-0.011, +0.013] |

Limits of this result:
- These eight conditions were chosen AFTER looking at the full table of
  45 conditions x 2 label fractions (90 comparisons). Some of these intervals
  will exclude zero by chance. The result treated as robust is only what has
  the same sign and excludes zero at both label fractions: PanEcho drops less
  under acoustic shadow, and more under lower pixel resolution. The others are
  hypotheses for stage 5c, not findings.
- Same 50 validation patients as every earlier design choice.
- dB values are nominal, under an assumed 60 dB display range (uncalibrated).
- Possible explanations (pretraining makes models less dependent on absolute
  brightness; PanEcho relies on fine speckle texture that is lost when the
  image is smoothed or downsampled) are not tested here.
## Stage 5e: DINOv3 re-run with stochastic depth (2026-12-17)

Question: the stage 5b audit confirmed that the DINOv3 (timm) encoder had
trained without stochastic depth, while the ImageNet and PanEcho encoders
had it (0 to 0.1 over 18 blocks). Was that why DINOv3 scored lowest?

Change: `--drop-path-rate 0.1` for `convnext_dinov3` (commit `a68fd55`);
everything else identical to stages 3 and 4 (30 epochs x 100 steps, same
learning rates, seeds 0, 1, 2, subset seed 0). Kaggle notebook
`echo-stage5e`, 6 runs. Per-run numbers, with the 6 earlier DINOv3 runs for
comparison, in `results/stage5e_per_run.csv`.

Validation mean Dice (mean of epochs 26-30, then mean +/- SD over 3 seeds):

| Model | 10 % (40 patients) | 100 % (400 patients) |
|---|---|---|
| DINOv3, no stochastic depth (stages 3 / 4) | 0.8583 +/- 0.0063 | 0.9067 +/- 0.0001 |
| DINOv3, stochastic depth 0.1 | 0.8632 +/- 0.0071 | 0.9027 +/- 0.0011 |
| ImageNet (for reference) | 0.8738 +/- 0.0028 | 0.9105 +/- 0.0008 |
| PanEcho (for reference) | 0.8905 +/- 0.0016 | 0.9127 +/- 0.0006 |

With minus without stochastic depth, seed by seed: 10 % +0.0015, +0.0115,
+0.0015 (mean +0.005); 100 % -0.0049, -0.0043, -0.0028 (mean -0.004).

Reading:
- The missing stochastic depth does not explain why DINOv3 is below
  ImageNet. With it, DINOv3 is still below ImageNet at both label levels,
  and the order PanEcho > ImageNet > DINOv3 is unchanged.
- At 10 % the change is positive in all three seeds but two of the three
  differences are about 0.001, inside the seed-to-seed spread (SD 0.006 to
  0.007); it is not counted as an improvement.
- At 100 % it is slightly worse in all three seeds. The new runs are also
  lower at epochs 6-10 (mean 0.8956 against 0.9001) and have a higher
  training loss over epochs 26-30 (0.064 to 0.072 against 0.052 to 0.056),
  which would fit slower convergence within the fixed 3000 steps; this was
  not tested.

Limits: three seeds; same 50 validation patients; the DINOv3 learning rate
is still the shared, untuned 1e-4. The statement supported here is "DINOv3
is lower in this setup, and stochastic depth is not the reason", not
"DINOv3 features are worse for echocardiography". The frozen-encoder run
(stage 5d) addresses the features question more directly.

## Stage 5d: frozen encoder, only the decoder trained (2026-12-18)

Question: how good are the pretrained features as they are, without
fine-tuning? And, after stage 5e: is DINOv3 lower because of its features or
because of how it responds to our fine-tuning recipe?

Change: `--freeze-encoder` (commit `4f96ab5`). The encoder weights are not
updated and the encoder stays in evaluation mode during training, so
stochastic depth is off for all three encoders alike. Only the decoder
(10.5 M of 38.3 M parameters) is trained, with the same recipe as before
(30 epochs x 100 steps, decoder learning rate 1e-3, seeds 0, 1, 2, subset
seed 0). Kaggle notebook `echo-stage5d`, 18 runs. Per-run numbers, with the
18 fine-tuned runs of stages 3 and 4 for comparison, in
`results/stage5d_per_run.csv`.

Validation mean Dice (mean of epochs 26-30, then mean +/- SD over 3 seeds):

| Encoder | 10 % frozen | 10 % fine-tuned | 100 % frozen | 100 % fine-tuned |
|---|---|---|---|---|
| PanEcho | 0.8819 +/- 0.0013 | 0.8905 +/- 0.0016 | 0.9045 +/- 0.0011 | 0.9127 +/- 0.0006 |
| ImageNet | 0.8621 +/- 0.0020 | 0.8738 +/- 0.0028 | 0.8992 +/- 0.0008 | 0.9105 +/- 0.0008 |
| DINOv3 | 0.8577 +/- 0.0033 | 0.8583 +/- 0.0063 | 0.8973 +/- 0.0014 | 0.9067 +/- 0.0001 |

Differences between encoders, seed by seed (frozen), with the fine-tuned
mean difference for comparison:

| Difference | 10 % frozen | 10 % fine-tuned | 100 % frozen | 100 % fine-tuned |
|---|---|---|---|---|
| PanEcho - ImageNet | +0.0208, +0.0164, +0.0224 (mean +0.0199) | +0.0166 | +0.0051, +0.0038, +0.0070 (mean +0.0053) | +0.0022 |
| DINOv3 - ImageNet | -0.0067, -0.0061, -0.0003 (mean -0.0044) | -0.0155 | -0.0033, -0.0030, +0.0006 (mean -0.0019) | -0.0038 |

Frozen minus fine-tuned, mean over seeds: ImageNet -0.0118 (10 %) and
-0.0114 (100 %); PanEcho -0.0085 and -0.0083; DINOv3 -0.0006 and -0.0094.

Reading:
- The PanEcho advantage is in the pretrained features themselves: it is
  present with a frozen encoder in all six seed comparisons, and it is larger
  frozen than fine-tuned at both label levels. Fine-tuning narrows the gap.
- Frozen DINOv3 features are close to ImageNet features (within 0.002 to
  0.004 on average; one of three seeds shows no difference at each label
  level). The large DINOv3 deficit at 10 % in stages 3 / 4 (-0.016) therefore
  comes mostly from fine-tuning, not from the features: at 10 % fine-tuning
  did not improve DINOv3 on average (per seed -0.011, +0.002, +0.007 frozen
  minus fine-tuned), while it improved ImageNet by 0.012 and PanEcho by 0.009.
  Why is not tested; the shared encoder learning rate (1e-4) is the obvious
  candidate.
- Freezing costs ImageNet and PanEcho about 0.01 at both label levels. A
  frozen PanEcho encoder with 40 patients (0.8819) is above a fine-tuned
  ImageNet encoder with 40 patients (0.8738).

Limits: this is "frozen encoder + trainable decoder", not a linear probe;
the 10.5 M-parameter decoder can compensate for part of a difference between
features. Three seeds; same 50 validation patients. PanEcho is supervised
multi-task pretraining on echo labels that include chamber size and function,
so "better features" here is not a statement about self-supervised echo
models.

## Stage 5a (reduced): per-patient comparison on unchanged images (2026-12-18)

No new runs. Uses the per-image Dice on the unchanged validation images that
the stage 5b evaluation already produced (30 runs, last-epoch weights). For
each of the 50 validation patients the Dice is averaged over the three
structures, both views and the three seeds; differences between models are
then paired by patient and their 95 % interval comes from a bootstrap over
patients (10,000 resamples; interval ends are stable to about 0.0002).
Per-patient values in `results/stage5a_per_patient.csv`.

PanEcho minus ImageNet (same architecture):

| Labels | Mean difference | 95 % CI | PanEcho better in |
|---|---|---|---|
| 10 % (40 patients) | +0.0176 | [+0.013, +0.023] | 43 of 50 patients |
| 100 % (400 patients) | +0.0016 | [-0.001, +0.004] | 30 of 50 patients |

- With 10 % of the labels the PanEcho advantage is clear across patients,
  and present in every structure (LV +0.010, myocardium +0.016, left atrium
  +0.028; all intervals exclude zero).
- With all labels the difference between PanEcho and ImageNet cannot be
  distinguished from zero across patients. The earlier statement "+0.0022,
  same sign in all three seeds" (stage 3) shows that the difference is stable
  over training seeds, not that it holds over patients. Only the left atrium
  keeps a small difference (+0.006, CI [+0.002, +0.010]).
- DINOv3 minus ImageNet: -0.015 [-0.021, -0.010] at 10 %; -0.004
  [-0.008, -0.000] at 100 %.

Where the 10 % advantage sits (exploratory; the grouping was chosen after
seeing the data). Patients are ranked by the U-Net's Dice, a model that is
not part of the comparison:

| Group | U-Net Dice | PanEcho - ImageNet |
|---|---|---|
| hardest 10 patients | 0.797 | +0.026 |
| middle 30 | 0.865 | +0.019 |
| easiest 10 | 0.908 | +0.004 |

Spearman correlation between U-Net Dice and the PanEcho gain: -0.37
(p = 0.009). Lowest patient-level Dice: PanEcho 0.804, ImageNet 0.761, U-Net
0.739. SD across patients: PanEcho 0.025, ImageNet 0.035, U-Net 0.042. So at
10 % echo pretraining mainly lifts the hard cases. At 100 % there is no such
pattern (Spearman +0.10, p = 0.50).

Limits: last-epoch weights, not the mean of epochs 26-30; per-image Dice is
the mean of the three structures; the same 50 validation patients as every
other stage, so the interval describes these patients, not another hospital.

## Scope decision (2026-12-18): what was not done, and why

After stages 5a, 5b, 5d and 5e, further experiments on CAMUS alone add
little: every result so far rests on the same 50 validation patients from one
hospital and one scanner model. The remaining effort goes to one external
validation (stage 6, EchoNet-Dynamic) and to the write-up (stage 7).

Not done:
- Training with the stage 5b perturbations as augmentation (planned as 5c).
  Left as possible future work; about 4.5 GPU hours and new training code.
- Paired test on simulated rib reverberation (planned as 5f, syntheticCAMUS,
  Evain et al. 2022). Dropped: about 12 GB of data, no stated licence, the
  virtual patients are derived from CAMUS patients whose ids are unknown (so
  some may be in the training set), and the result would be a side note.
- Image-quality proxies per image (contrast, speckle size, depth gain) in
  stage 5a. Dropped in favour of the per-patient comparison above.
- Synthetic wall dropout and synthetic reverberation (written, tested, then
  taken out of the perturbation list; see stage 5b).
- Tuning the DINOv3 learning rate. Stage 5d suggests fine-tuning, not the
  features, is where DINOv3 falls behind; this was not followed up.

## Stage 6a: retraining on ED + ES frames (2026-12-22)

Why. Stage 6 scores the left ventricle at end-diastole (ED) and end-systole
(ES) on another dataset by segmenting each frame directly. Every model so far
was trained on ED frames only. The original pipeline of this repository does
not segment ES at all: it segments ED and carries that mask to ES by
registration, and its README reports that segmenting ES directly with the
ED-trained U-Net gave a similar mean Dice but about twice the spread, with
failures bad enough to give impossible ejection fractions. Registration is not
practical for 30 models x 1,277 videos and would mix registration error into a
comparison of encoders, so the models were retrained with ES frames included.

What changed. `data/preprocess.py` can write a second cache,
`data/processed_edes/`, built by `data/run_preprocessing_edes.py`: training
1,600 files and validation 200 (400 and 50 patients x 2 views x 2 phases). ED
files keep their old names and are identical to the old cache (900 files
compared, none different); ES files end in `_ES.npz`. `train.py` is unchanged:
it trains on every file, and its per-view validation filter still selects ED
only, so the logged Dice has the same definition as in stages 3 to 5.

"10 %" still means 40 patients, but 160 images instead of 80. The number of
optimiser steps is unchanged (30 epochs x 100 steps). The new 10 % numbers
therefore compare models with each other; they are not the old 10 % numbers at
the same label budget.

Runs. 5 models x 2 label fractions x 3 seeds = 30 runs, code `53353e9`, 7.25
GPU hours. Mean Dice over the three structures and both views on the 50
validation patients, ED frames, mean of epochs 26-30, mean +/- SD over seeds.
Per-run values in `results/stage6_train_per_run.csv`.

| Model | 10 %, ED + ES | 10 %, ED only (stage 4) | 100 %, ED + ES | 100 %, ED only (stage 3) |
|---|---|---|---|---|
| U-Net | 0.8685 +/- 0.0014 | 0.8600 | 0.9014 +/- 0.0015 | 0.8953 |
| PVTv2-RTA | 0.8830 +/- 0.0033 | 0.8756 | 0.9088 +/- 0.0021 | 0.9090 |
| ConvNeXt-T, ImageNet | 0.8810 +/- 0.0012 | 0.8738 | 0.9094 +/- 0.0005 | 0.9105 |
| ConvNeXt-T, PanEcho | 0.8980 +/- 0.0006 | 0.8905 | 0.9129 +/- 0.0005 | 0.9127 |
| ConvNeXt-T, DINOv3 | 0.8729 +/- 0.0036 | 0.8583 | 0.9027 +/- 0.0052 | 0.9067 |

- Adding ES frames did not cost ED accuracy. At 10 % every model improved
  (+0.007 to +0.015; all 15 seed-level differences positive). At 100 % the
  pretrained models are unchanged within about 0.001, except DINOv3 (-0.004,
  seeds +0.001, -0.004, -0.009); the U-Net improved by +0.006.
- The stage 3 and 4 finding repeats on independently retrained models.
  PanEcho minus ImageNet: +0.0171 at 10 % (seeds +0.018, +0.016, +0.017) and
  +0.0035 at 100 % (+0.0035 in each seed). DINOv3 minus ImageNet: -0.008 at
  10 % and -0.007 at 100 %, with seeds from -0.001 to -0.012.

## Stage 6b: ED and ES on the CAMUS validation patients (2026-12-22)

`evaluate_phases.py` scores the 30 last-epoch models on the 200 validation
images, 100 per phase. Its ED mean equals the ED mean in the training log for
every run (largest difference 0.00005), which confirms that the weights
downloaded from Kaggle are the ones the logs describe. Per-run values in
`results/stage6_phases_per_run.csv`.

Left ventricle Dice, mean over seeds. "SD" is over the 100 images of a run,
"lowest" is the worst single image, both averaged over the three seeds.

| Model | Labels | ED | ED SD | ED lowest | ES | ES SD | ES lowest |
|---|---|---|---|---|---|---|---|
| U-Net | 10 % | 0.930 | 0.035 | 0.79 | 0.903 | 0.064 | 0.61 |
| PVTv2-RTA | 10 % | 0.938 | 0.030 | 0.81 | 0.910 | 0.055 | 0.65 |
| ConvNeXt-T, ImageNet | 10 % | 0.933 | 0.027 | 0.84 | 0.908 | 0.060 | 0.58 |
| ConvNeXt-T, PanEcho | 10 % | 0.946 | 0.019 | 0.89 | 0.917 | 0.051 | 0.64 |
| ConvNeXt-T, DINOv3 | 10 % | 0.930 | 0.028 | 0.85 | 0.904 | 0.055 | 0.62 |
| U-Net | 100 % | 0.941 | 0.028 | 0.84 | 0.917 | 0.051 | 0.66 |
| PVTv2-RTA | 100 % | 0.950 | 0.021 | 0.89 | 0.926 | 0.046 | 0.67 |
| ConvNeXt-T, ImageNet | 100 % | 0.951 | 0.021 | 0.87 | 0.927 | 0.049 | 0.64 |
| ConvNeXt-T, PanEcho | 100 % | 0.952 | 0.021 | 0.88 | 0.930 | 0.042 | 0.72 |
| ConvNeXt-T, DINOv3 | 100 % | 0.947 | 0.030 | 0.75 | 0.925 | 0.047 | 0.69 |

- ES is learned: LV Dice at ES is 0.90 to 0.93.
- ES stays less reliable than ED. Its mean is 0.02 to 0.03 lower and its
  spread over images about twice as large (0.040 to 0.077 against 0.019 to
  0.039), in all 30 runs. Training on ES did not remove this.
- No model fails outright: the worst single ES image over all 30 runs scores
  0.51.
- PanEcho minus ImageNet on ES: +0.009 at 10 % (seeds +0.005, +0.012,
  +0.011), +0.004 at 100 % (+0.001, +0.004, +0.007).
- For orientation only: the README gives 0.916 +/- 0.032 for the ES mask
  propagated by registration from a perfect ED mask. The U-Net here reaches
  0.917 +/- 0.051 by segmenting ES directly. The two were not measured on the
  same set of images, so this is not a paired comparison; it agrees with the
  earlier observation that direct ES segmentation matches registration on
  average and is more variable.

Limits. Last-epoch weights, not the mean of epochs 26-30. The same 50
validation patients as every other stage. The SD and the lowest value describe
single images, not patients. Stage 6 measures segmentation at ED and ES; it
does not test the ED + registration pipeline, and an ejection fraction taken
from two directly segmented frames should be expected to be noisier than the
Dice values suggest, because the ES error is the larger one.

## Stage 6d: prediction, written before the EchoNet-Dynamic test split is opened (2026-12-23)

Committed before any model has seen an EchoNet-Dynamic video; the commit date
is the record of that. EchoNet-Dynamic itself (Stanford) is not in PanEcho's
pretraining data: PanEcho was developed on Yale-New Haven Health System
echocardiograms from 2016-2022, with other cohorts used for validation only.

What is measured. Left-ventricle Dice on the 1,277 TEST videos, at the ED and
ES traced frames, for the 30 models of stage 6a (last-epoch weights). A model's
score is the mean over videos; a model type's score is the mean over its three
seeds. No image normalisation, flipping or tuning for EchoNet; no model is
retrained. The TRAIN-split checks (`check_echonet.py`) found the left ventricle
in the same position and orientation as in CAMUS, so no flipping is needed.

Primary number: LV Dice averaged over ED and ES.
Primary comparison: PanEcho minus ImageNet at 10 %, paired by video, 95 %
bootstrap interval over videos. Everything else is secondary.

Predictions.
1. Every model scores lower on EchoNet than on CAMUS validation (CAMUS LV:
   ED 0.93-0.95, ES 0.90-0.93).
2. ES stays below ED for every model.
3. The U-Net loses more than the pretrained models (EchoNet input is about one
   third darker, 0.130 against 0.193; stage 5b showed the U-Net is the
   brightness-sensitive model).
4. At 10 %, PanEcho beats ImageNet (interval above zero).
5. At 100 %, PanEcho and ImageNet are not distinguishable, or ImageNet is
   ahead: EchoNet frames are 112 x 112, and stage 5b showed PanEcho loses more
   at that resolution.

Acceptance threshold. The transfer is called successful if the best 100 %
model reaches LV Dice >= 0.85 at ED and >= 0.80 at ES. Below that, the result
is reported as a failure to transfer; causes are investigated only after the
result is written down, and any re-run is labelled as done after seeing the
test set.

Reported alongside. Number of test videos without two tracings, and with a
frame size other than 112 x 112 (none are excluded). EF as a secondary result:
from predicted and from reference masks with the same single-plane area-length
formula, reported as mean absolute difference and correlation.

## Stage 6e: result on the EchoNet-Dynamic test split (2026-12-25)

Run once, after the prediction (stage 6d, commit `c0d43fd`). 1,277 test
videos, 1,276 evaluated (one has no tracing; none unreadable; all 112 x 112).
LV Dice, mean over three seeds; in brackets the drop from CAMUS validation
(stage 6b). Per-run means in `results/stage6_test_summary.csv`; per-video
values stay outside the repository (data terms). Script: `evaluate_echonet.py`.

| Model | 10 %: ED / ES | 10 %: seed range | 100 %: ED / ES | 100 %: seed range |
|---|---|---|---|---|
| U-Net | 0.553 / 0.515 (-0.38) | 0.26 - 0.69 | 0.706 / 0.660 (-0.24) | 0.50 - 0.80 |
| PVTv2-RTA | 0.794 / 0.733 (-0.15) | 0.72 - 0.79 | 0.864 / 0.837 (-0.09) | 0.83 - 0.88 |
| ConvNeXt-T, ImageNet | 0.780 / 0.759 (-0.15) | 0.64 - 0.86 | 0.876 / 0.851 (-0.08) | 0.85 - 0.88 |
| ConvNeXt-T, PanEcho | 0.882 / 0.862 (-0.06) | 0.865 - 0.877 | 0.895 / 0.872 (-0.06) | 0.879 - 0.889 |
| ConvNeXt-T, DINOv3 | 0.871 / 0.843 (-0.06) | 0.84 - 0.87 | 0.902 / 0.871 (-0.05) | 0.880 - 0.893 |

(Seed range: per-seed LV Dice averaged over ED and ES.)

Against the prediction:
- Acceptance threshold met: the best 100 % model (DINOv3) reaches 0.902 at ED
  and 0.871 at ES.
- 1 (all lower than on CAMUS): confirmed, drops of 0.05 to 0.38.
- 2 (ES below ED): confirmed for every model type.
- 3 (U-Net loses most): confirmed, by a wide margin.
- 4 (PanEcho > ImageNet at 10 %): confirmed. +0.103, 95 % interval over
  videos [+0.099, +0.106]; per seed +0.24, +0.07, +0.006.
- 5 (PanEcho not ahead of ImageNet at 100 %): not confirmed. PanEcho is ahead,
  +0.020 [+0.017, +0.023]; per seed +0.032, +0.017, +0.011.

What this adds to the CAMUS results:
- On a second hospital the choice of encoder matters far more than on CAMUS:
  differences between models reach 0.35, against 0.01 to 0.02 on CAMUS
  validation.
- Seed-to-seed spread, about 0.002 on CAMUS, becomes large out of domain for
  the U-Net (0.26 to 0.69 at 10 %), ImageNet (0.64 to 0.86 at 10 %) and
  PVTv2-RTA, but stays small for PanEcho (0.012 at 10 %). Models that look
  equivalent on the source hospital can differ widely on another, and
  echocardiography pretraining reduced that risk here.
- DINOv3, the lowest pretrained model on CAMUS, is level with PanEcho on
  EchoNet at 100 %.
- EF (secondary), single-plane area-length on predicted vs reference masks:
  median absolute difference about 11 to 17 points for the pretrained ConvNeXt
  models, much worse for the U-Net. EF from two directly segmented frames is
  not reliable here, as stage 6b anticipated.

Limits. The bootstrap interval resamples videos, not training seeds; with
three seeds the size of the 10 % difference depends strongly on one ImageNet
seed that failed on EchoNet. EchoNet input is darker and 112 x 112; neither was
corrected, by design. Tracing conventions differ between datasets, which lowers
every model's Dice by an unknown common amount. One external dataset, apical
four-chamber only.
