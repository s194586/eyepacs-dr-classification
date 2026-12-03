# Autoencoder V2: masked-context retinal reconstruction

Implemented 2026-11-23 on `feature/autoencoder-anomaly-detection`. This is a focused
research baseline inspired by Lesion2Void, not a reproduction or a validated lesion
detector. No full training or final test evaluation has been run.

## Research question and literature decisions

Does learning to reconstruct hidden healthy retinal regions improve healthy-versus-DR
ranking compared with the completed conventional autoencoder experiment?

- **Huang, Huang, Luo and Tang, Lesion2Void (ISBI 2022)**,
  [paper DOI](https://doi.org/10.1109/ISBI52829.2022.9761593),
  [official IEEE presentation abstract](https://resourcecenter.ieee.org/conferences/isbi-2022/spsisbi22vid0288).
  The accessible IEEE abstract describes erasing patches from normal fundus images,
  learning their reconstruction, and scoring errors in erased patches at inference.
  V2 adapts those three ideas. The abstract motivates normal-neighborhood
  predictability; it does not guarantee the assumption for every lesion or artifact.
  The published evaluation described there uses EyeQ. Our use of EyePACS, architecture,
  mask sizes, coverage, mask channel, loss, grouped inference and score aggregations
  are our own choices. No verified official Lesion2Void code was found in this review.
- **Liu et al., Unsupervised Retinal Lesion Detection by Learning to Restore
  Corrupted Fundus Images (ISBI 2022)**,
  [paper DOI](https://doi.org/10.1109/ISBI52829.2022.9761586).
  The supplied research brief identifies healthy-image restoration, synthetic
  corruption and a memory module as relevant concepts. Publisher access was blocked
  in this environment; exact corruption generation, memory and suppression settings
  could not be independently verified against the primary full text. No verified
  official implementation was found. We defer synthetic abnormalities, including
  Perlin-like corruption, and memory augmentation rather than describe an inferred
  implementation as a reproduction. They would change the training problem and add
  a synthetic-to-real generalization question. No synthetic-lesion mode is included.
- **Zhang et al., Anomaly Detection via Gating Highway Connection for Retinal
  Fundus Images (Pattern Recognition 148, 2024)**,
  [publisher methodology/abstract](https://doi.org/10.1016/j.patcog.2023.110167),
  [official repository](https://github.com/WentianZhang-ML/GatingAno),
  [reviewed model implementation](https://github.com/WentianZhang-ML/GatingAno/blob/main/models.py).
  The paper discusses gradually closing highway connections, auxiliary HOG prediction
  and adversarial learning. Its `Up.forward` implements alpha-dependent feature
  mixing and concatenation. V2 takes the caution about uncontrolled copying; it
  implements no highway connections, HOG task, discriminator or adversarial loss.
- **Li et al., Self-supervised anomaly detection, staging and segmentation for
  retinal images (Medical Image Analysis 87, 2023)**,
  [publisher abstract](https://doi.org/10.1016/j.media.2023.102805),
  [PubMed](https://pubmed.ncbi.nlm.nih.gov/37104995/).
  SSL-AnoVAE supplies background on transformation-based semantic learning. Its VAE,
  staging and segmentation extensions are outside this baseline.

The IEEE full papers were not available for a full-text reproduction audit. Claims
above are limited to accessible primary abstracts/code or explicitly attributed to
the supplied brief. No published hyperparameters or performance are claimed for V2.

## Architecture

Default: **446,499 trainable parameters**, base channels 32. Batch dimension omitted:

| Stage | 512 input | 256 input |
| --- | --- | --- |
| Constant-filled RGB + binary hidden indicator | 4 x 512 x 512 | 4 x 256 x 256 |
| Encoder 1 | 32 x 256 x 256 | 32 x 128 x 128 |
| Encoder 2 | 64 x 128 x 128 | 64 x 64 x 64 |
| Encoder 3 / latent | 128 x 64 x 64 | 128 x 32 x 32 |
| Decoder 1 | 64 x 128 x 128 | 64 x 64 x 64 |
| Decoder 2 | 32 x 256 x 256 | 32 x 128 x 128 |
| Decoder 3 | 32 x 512 x 512 | 32 x 256 x 256 |
| RGB head + sigmoid | 3 x 512 x 512 | 3 x 256 x 256 |

Each encoder stage has a 3x3 stride-2 convolution, GroupNorm, SiLU, then a 3x3
stride-1 convolution, GroupNorm and SiLU. Each decoder stage uses bilinear 2x
upsampling followed by two 3x3 convolutions with GroupNorm and SiLU. The output
head is a 3x3 convolution and sigmoid. Existing V1 block classes are reused without
editing them. There are no encoder-decoder skip connections or extra input features.

The 64x64 latent has 524,288 scalars versus 786,432 original RGB scalars at 512.
It is expressive: it should not be interpreted as a strong healthy-manifold
constraint. The shorter downsampling path preserves spatial information to address
V1's loss of anatomy, while the missing-pixel information barrier prevents identity
copying at scored locations. Copying visible anatomy is possible; hidden RGB values
are unavailable to every learned layer. Large lesions can still be inferred from
visible portions or context. We retain this single architecture as an explicit
tradeoff and leave smaller latents for a controlled future ablation.

## Data and objective

- Reuse `crop_resize`: crop black borders, resize to 512 (or 256), RGB float [0,1].
  No ImageNet normalization, pretrained weights or image augmentation is added.
- Reuse the existing patient split with seed 42 and ratios 0.70/0.15/0.15. Explicit
  split CSVs are also accepted after validation. Patient IDs are rederived from
  image IDs, so supplied patient metadata cannot conceal overlap. Split manifests
  include metadata for all partitions, but test image files are never loaded.
- Gradient updates accept **train / level 0 only**. Checkpoint selection accepts
  **val / level 0 only**. V2 dataset adapters reject test rows entirely.
- The approximate retinal FOV is the largest foreground component above 0.02,
  with holes filled to avoid dropping dark vessels and enclosed lesions. Empty
  fields fail explicitly. This binary geometric prior is not a lesion annotation;
  its image-derived boundary can be imperfect.
- Randomly select nonempty retinal grid cells until approximately 25% of retinal
  area is hidden. Patch size is 32 by default, optionally 16. Masks are clipped
  to the FOV; rounding is at most one patch of retinal area in ordinary fields.
  Boundary cells remain eligible. Actual hidden fractions are logged.
- Hidden RGB is replaced with **zero**, and the fourth channel is 1 where hidden.
  No target-derived RGB mean, auxiliary encoder features or unmasked shortcut is
  supplied. The target is retained only for loss and residual computation.
- Masks depend on seed, image name and epoch using a stable hash and local Torch
  generator. Training changes masks each epoch; validation fixes epoch=0. No
  worker RNG or sample order enters the masks. Nonpersistent workers receive the
  current epoch on each iterator creation, including after resume.

Primary loss: for each image, average RGB absolute error over hidden retinal
pixels, then average equally across images. Background and visible RGB do not
contribute. Optional `--visible-weight` defaults to 0 and accepts at most 0.1:
the visible retinal mean is multiplied by the requested weight and a detached
balancing coefficient `min(1, hidden_loss / max(visible_loss, 1e-12))`. Its numeric
contribution cannot exceed 10% of the primary loss. Healthy validation always
measures the primary masked L1 alone, regardless of this optional setting.

Increasing training mask fraction removes more contextual information and may make
the task harder; reducing it can favor local interpolation. Larger patches require
more context but can increase smoothing. These are hypotheses, not measured effects.
The baseline inference schedule hides approximately 25% per pattern; changing
training fraction away from 0.25 introduces a documented train/inference mismatch.

## Masked inference and scoring

Inference never uses an intact image as the learned model input. Assign grid cells
to four seeded, balanced groups and hide each group in turn. Four forward patterns
cover the whole retinal field once. Additional cycles shift the grid, randomize
group assignments and add repeated measurements. Cells are processed together;
there is no one-forward-pass-per-patch loop. The final visible/hidden layout can
vary slightly between images because FOV geometry differs.

`--pattern-batch-size` controls simultaneous patterns and multiplies the image
batch size. Mean absolute RGB residuals and predicted RGB are accumulated **only
where a pixel was hidden in that forward pass** and divided by per-pixel coverage.
Pixels with no measurement are NaN. Complete-coverage mode rejects missing retinal
measurements. The lower-level API permits explicitly requested partial coverage,
retaining NaNs and excluding unmeasured locations from scores. CLI evaluations
require complete cycles and full retinal coverage.

The four fixed-direction image scores are:

1. `mean`: mean of the coverage-averaged residual over measured retinal pixels.
2. `top5pct`: mean of the highest ceil(5% x measured-pixel-count) residuals.
3. `patch_max`: maximum spatial patch-average residual.
4. `patch_topk`: mean of the largest k spatial patch averages (k=5 by default).

Score patches default to 32x32. Patch averages use measured pixels only; a patch
must have at least 50% measured retinal area. Thus tiny boundary fragments do not
dominate the maximum. Mean/top5% still include every measured retinal pixel.
Every score uses higher = more anomalous; directions are never reversed after
looking at labels. If no adequately covered patch exists, scoring fails explicitly.

Quick evaluation defaults to 4 patterns and 128 validation images. Comprehensive
evaluation defaults to 16 patterns and all validation images. Override the sample
limit explicitly for a bounded comprehensive smoke check. Training diagnostic
inference runs at epoch 1, every `--eval-every` epochs (default 5), and the requested
last epoch; default diagnostic count is 128. Healthy validation runs each epoch
using one deterministic random mask per image, on all healthy validation samples
unless explicitly bounded. Its mask loss is different from full-coverage diagnostic
mean residual; both are named separately.

Reports include ROC-AUC, **average precision** (not trapezoidal PR area), prevalence,
healthy/DR-positive full-coverage masked L1, severity count/mean/median/std/quantiles,
per-image coverage, ROC/PR plots and severity/binary distributions. Severity sampling
approximately preserves proportions while retaining each observed level when the
limit permits; small subsets can have very different prevalence and AP. Every report
names its scope and sample count. No threshold is fitted and no test metric is read.

Example panels show original, first masked input, first prediction, a mosaic made
only from hidden-region predictions, aggregated residuals and the first hidden mask.
All examples use the same explicit heatmap range (default 0 to 0.15 RGB L1); larger
errors saturate. Grey residual pixels are unmeasured/background. The PNG and NPZ
files preserve traceable IDs, scores and coverage. The existing distribution plot
helpers use method-wise z-scores for display; raw scores remain in `scores.csv`.

## Training state and output protection

AdamW, CUDA AMP, deterministic seeds, early stopping, CSV and TensorBoard are
supported. `best_model.pt` is chosen exclusively by healthy validation masked L1.
`last_checkpoint.pt` reuses V1 checkpoint utilities to capture model, optimizer,
scaler, best/counter state, history, global RNGs and shuffle-generator state.

Resume restores saved settings automatically. Explicit changes to training-affecting
settings, label content or patient split are rejected. Only `--epochs` (total count)
and the original resume destination can differ. Resume is from the original
`last_checkpoint.pt`, at the last completed epoch; an incomplete epoch is replayed,
not resumed from its middle. An initial epoch-0 checkpoint also protects an
interruption before epoch 1 completes. Changing CUDA device count is rejected by
the reused RNG restoration utility. Identical hardware/software is required for
the strongest reproducibility; cross-platform bitwise equivalence is not claimed.

All output destinations must resolve beneath `results/autoencoder_v2/`. New training
or evaluation refuses any nonempty destination. Explicit resume advances the same
active run, atomically replacing its last/best checkpoints and extending history.
Diagnostics use distinct epoch snapshot directories. Existing V1 result roots,
source files, README edits and tests are preserved. The research log is append-only.

## Verified smoke checks

- Automated suite: **49 tests passed**, including 21 V2 tests after final review.
  Tests cover both resolutions and stage shapes, hidden-RGB invariance and zero
  hidden-input gradients, loss/backpropagation, FOV boundaries and dark holes,
  deterministic masks with 0/2 workers, full/partial coverage, visible-error exclusion,
  known score arithmetic, output protection, patient leakage and CPU resume equality.
- The end-to-end synthetic fixture deliberately omits test images and diseased train
  images. Training, resumption and validation export succeed. Two uninterrupted CPU
  epochs and one epoch plus resume produce exactly equal model weights, loader RNG
  state and final primary train/validation losses.
- Real EyePACS CUDA smoke: **one epoch on 4 healthy train images**, 4 healthy
  validation images and 8 diagnostic validation images; 512x512, batch 4, default
  32 channels/32-pixel patches, seed 42, AMP, zero workers. One optimizer step only.
  Peak CUDA allocation **1.481 GiB**, reservation **1.746 GiB** on RTX 5070 12 GB.
- Separate bounded comprehensive validation: 8/5268 validation images, 16 patterns,
  2 patterns per inference batch, image batch 1. All retinal pixels measured exactly
  four times. Peak allocation **0.322 GiB**, reservation **0.443 GiB**. Saved examples
  include levels 0-4; one six-panel image was visually inspected. The untrained
  reconstructions and saturated residuals are expected after a single update.
- A safe initial training batch is **4 at 512 with AMP**; this was measured. Larger
  batches were not benchmarked. These figures are Torch process allocation/reservation,
  not total desktop GPU usage, and can vary with software and batch settings.
- Smoke artifacts: `results/autoencoder_v2/cuda_smoke_512_20261123/`, including
  `validation_comprehensive_smoke/`. Tiny-subset ranking metrics are plumbing
  diagnostics, not estimates of DR detection performance.

## Exact PowerShell commands

Run from the repository root. Choose a new pilot directory if the example exists.
These commands are provided for later execution; the pilot below has not been run.

```powershell
# Run this block from the repository root.

# Short, explicitly bounded pilot; all images remain patient-separated.
.\.venv\Scripts\python.exe scripts/train_inpainting_autoencoder.py `
  --output-dir results/autoencoder_v2/pilot_512_seed42_01 `
  --image-size 512 --patch-size 32 --mask-fraction 0.25 `
  --batch-size 4 --epochs 3 --device cuda --amp --num-workers 2 `
  --max-train-samples 256 --max-healthy-val-samples 64 `
  --max-validation-samples 128 --eval-every 1

# In a second PowerShell terminal; default TensorBoard address is localhost:6006.
.\.venv\Scripts\tensorboard.exe `
  --logdir results/autoencoder_v2/pilot_512_seed42_01/tensorboard

# Continue the SAME bounded pilot to a total of five epochs; settings restore automatically.
.\.venv\Scripts\python.exe scripts/train_inpainting_autoencoder.py `
  --resume results/autoencoder_v2/pilot_512_seed42_01/last_checkpoint.pt --epochs 5

# Quick validation: 128 images, four masks, full retinal coverage within those images.
.\.venv\Scripts\python.exe scripts/evaluate_inpainting_autoencoder.py `
  --checkpoint results/autoencoder_v2/pilot_512_seed42_01/best_model.pt `
  --preset quick --device cuda --pattern-batch-size 2 --batch-size 1

# Comprehensive VALIDATION, when ready: all validation images, 16 masks.
.\.venv\Scripts\python.exe scripts/evaluate_inpainting_autoencoder.py `
  --checkpoint results/autoencoder_v2/pilot_512_seed42_01/best_model.pt `
  --preset comprehensive --device cuda --pattern-batch-size 2 --batch-size 1

# Automated tests.
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Remaining risks and future controlled comparisons

Reconstruction can still emphasize normal vessels, optic discs, illumination,
blur, dust, camera edges and acquisition artifacts. A level-0 label is not a guarantee
of an artifact-free or pathology-free retina. FOV thresholding can miss dark open
boundary regions. Resizing to 512 can still erase small lesions. Large/structured
lesions may remain predictable from visible context; adjacent hidden patches can
reduce useful context. Pixel L1 can produce conditional medians and blur. The large
latent may reconstruct abnormal patterns without a useful anomaly ranking. Fixed
patch positions or finite pattern counts can influence localized scores.

No lesion masks are used: residual maps are exploratory evidence, and lesion
localization/segmentation accuracy is not established. No clinical claims follow
from image-level scores. Full-coverage inference costs 4 or 16 forward image-passes
per evaluated image even though batching reduces wall time. Healthy validation
loss may improve without improving DR ranking; it remains the predefined checkpoint
criterion. Repeated validation comparisons can overfit development decisions.

V2 changes **resolution, bottleneck design and training objective together**.
Comparing it with V1 cannot isolate the cause of any performance change. A small
future ablation should fix patients, seeds, preprocessing and score definitions:

1. At 256, compare visible-input reconstruction and masked training using the same
   three-stage backbone; evaluate both with the same masked inference schedule.
2. Hold masked training and backbone fixed and compare 256 with 512.
3. At one resolution/objective, compare three versus four downsampling stages.
4. Only after these comparisons, consider 16 versus 32 pixel patches or an
   optional synthetic-corruption objective as separate experiments.

Predeclare the primary ranking score (a reasonable starting point is `top5pct`),
retain all four reported diagnostics and avoid picking whichever score happens to
win a small subset. For a later paper-quality comparison, add patient-clustered
uncertainty estimates and compare matched validation patients. None of these
ablations or final test evaluation is implemented or run automatically.

## Implementation files

- `src/inpainting_autoencoder_model.py`: separate three-stage CNN.
- `src/inpainting_dataset.py`: FOV geometry, mask generators, healthy data adapter.
- `src/inpainting_anomaly.py`: hidden-only losses, batched inference, coverage/scores.
- `src/inpainting_experiment.py`: output guards, split provenance, subsets/reports.
- `src/inpainting_visualization.py`: fixed-scale sample panels.
- `scripts/train_inpainting_autoencoder.py`: resumable training entry point.
- `scripts/evaluate_inpainting_autoencoder.py`: validation-only evaluation entry point.
- `tests/test_inpainting_autoencoder.py`: substantive synthetic/integration checks.
- `docs/autoencoder_v2.md`: protocol and commands; research log extended separately.

No dependencies were installed, no datasets or weights downloaded, no branches
switched, and no commits or pushes performed.
