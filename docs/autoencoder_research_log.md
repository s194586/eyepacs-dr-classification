# Autoencoder anomaly-detection research log

This log records completed baselines, including results that did not support the
research hypothesis. Validation and test results are kept distinct. Existing result
directories and checkpoints are treated as immutable experiment records.

## `pilot_256_3ep_01`

- Configuration: 256x256 `crop_resize` inputs; masked global-mean L1 anomaly score.
- Best epoch: 3, selected by healthy validation reconstruction loss.
- Healthy validation masked L1: 0.015787.
- Validation ROC-AUC: 0.480591.
- Validation average precision: 0.256186.
- Validation F1-selected threshold: 0.006289.
- Validation sensitivity/specificity: 1.000000 / 0.000259.
- Validation balanced accuracy: 0.500129.

An explicit final test evaluation was performed for this pilot using the validation
threshold. Test ROC-AUC was 0.480922, average precision was 0.255289, sensitivity was
1.000000, specificity was 0.000516, and balanced accuracy was 0.500258 (TN=2, FP=3873,
FN=0, TP=1395). This test result must not be reused for model, score, or threshold
selection.

## `ae256_long_seed42`

- Configuration: 256x256 `crop_resize`; base channels 32; latent channels 256; seed 42;
  mild denoising noise standard deviation 0.01.
- Training completed epochs 1 through 9 before interruption.
- Best frozen checkpoint: epoch 8, selected by healthy validation loss.
- Epoch-8 healthy validation masked L1: 0.013626.
- Epoch-8 DR-positive validation masked L1: 0.013445.
- Epoch-8 validation ROC-AUC: 0.480747.
- Epoch-8 validation average precision: 0.263496.
- No test evaluation was performed for this run.

The DR-positive mean reconstruction error was slightly lower than the healthy mean,
and the fixed higher-is-more-anomalous ROC-AUC remained below 0.5. This is evidence that
the global retinal mean was not a useful anomaly ranking score for this checkpoint; it
does not justify reversing the score direction after observing validation labels.

## Follow-up: localized residual scoring

The next controlled experiment freezes
`results/autoencoder/crop_resize/ae256_long_seed42/best_model.pt` and compares the global
mean with top-pixel and patch-based aggregations on validation data only. All scoring
methods must share the same reconstructions and masks. The test split remains untouched
until a method is chosen and a separate final evaluation is explicitly authorized.

Residual and patch heatmaps are exploratory localization aids. Without lesion-level
annotations, a high-residual region must not be described as a localized diabetic-
retinopathy lesion.

## Literature context

The comparison is motivated by recent work showing that retinal and medical anomaly
detection can benefit from information beyond a single global pixel average:

- [Luo et al. (2024)](https://doi.org/10.1007/s13246-023-01381-x) proposed an
  unsupervised retinal autoencoder with multi-resolution inputs and outputs and studied
  reconstruction error with self-supervised learning.
- [Lu et al. (2024), PatchCL-AE](https://doi.org/10.1016/j.compmedimag.2024.102366)
  used patch-wise contrastive training and a local semantic-discrepancy score on medical
  images, including retinal OCT. That method changes training and uses feature-space
  semantics; it is not equivalent to this experiment's frozen-model patch-average
  pixel residuals.
- [Qiu et al. (2024), AugPaste](https://doi.org/10.1016/j.bspc.2024.106489) used one
  annotated DR image to synthesize lesion-containing fundus images for classifier
  training. It is a one-shot anomaly-detection approach, not a healthy-only
  reconstruction-score aggregation method.

These studies provide context for testing localized evidence and for treating normal
fundus structures as possible residual confounders. They do not establish that Top 1%,
Top 5%, or either patch aggregation implemented here will improve EyePACS performance.

## Completed localized residual comparison

The complete validation-only comparison in
`results/autoencoder_scoring/ae256_long_seed42/` scored 5268 validation images. The best
fixed-direction result was the maximum 32x32 patch-average residual: ROC-AUC 0.495684
and average precision 0.268154, against DR prevalence 0.266325. Global masked L1 had
ROC-AUC 0.480747 and average precision 0.263496. No residual aggregation demonstrated
useful DR discrimination, and no test data was used.

## Frozen-encoder feature-distribution follow-up

The next experiment asks whether the failed reconstruction objective nevertheless
learned useful representations of healthy anatomy. The epoch-8 autoencoder remains
frozen. Global pooled encoder features are modeled with standardized Ledoit-Wolf
Mahalanobis distance; local intermediate embeddings are compared with a healthy-train
memory bank using chunked kNN. References come only from healthy training patients,
evaluation is validation-only, and test images remain untouched.

Methodological inspiration comes from the local healthy-region banks studied for
[retinal OCT anomaly detection](https://pmc.ncbi.nlm.nih.gov/articles/PMC11173078/),
the nominal patch-feature memory bank in
[PatchCore](https://arxiv.org/abs/2106.08265), and the observation that intrinsic
features can matter in reconstruction-based fundus anomaly detection from the
[gating-highway work](https://doi.org/10.1016/j.patcog.2023.110167). The implementation
does not reproduce those architectures: it uses EyePACS color photographs and the
existing autoencoder encoder, performs no feature adaptation, and uses deterministic
uniform memory sampling rather than PatchCore's coreset selection.


## 2026-11-23: Autoencoder V2 masked-context baseline implemented

The next experiment tests whether learning to reconstruct hidden healthy retinal
regions improves healthy-versus-DR anomaly ranking. This is inspired primarily by
[Lesion2Void's official IEEE abstract](https://resourcecenter.ieee.org/conferences/isbi-2022/spsisbi22vid0288),
not an exact reproduction. Literature access limits and the distinction between
published ideas and implementation decisions are recorded in
[the V2 protocol](autoencoder_v2.md).

The separate model takes zero-filled RGB plus a hidden-region indicator at 512x512
(or 256x256), uses three stride-2 encoder stages (32/64/128), and has no skip
connections. At 512 its latent is 128x64x64; it has 446,499 parameters. This spatial
latent is intentionally expressive; removing hidden RGB before the encoder is the
information barrier, not a guarantee that abnormal images cannot be reconstructed.
Training uses level-0 training patients only and hidden-region L1, with 32-pixel
patches and approximately 25% retinal coverage by default. Optional visible-region
loss defaults to zero and is capped at 10% of the hidden loss. No synthetic lesion
system, memory module, HOG objective or adversarial loss is included.

Inference uses four grouped masks for full retinal coverage, or additional shifted
cycles (16 patterns for the comprehensive preset). Residuals are accumulated only
where RGB was actually hidden, with per-pixel coverage and NaNs for unmeasured
locations. Mean, top-5%-pixel, maximum patch-average and top-k patch-average scores
all retain the higher-is-more-anomalous direction. Checkpoint selection remains
healthy validation masked L1; validation ranking diagnostics do not select weights.

The implementation passed 49 automated tests (21 V2), including exact CPU equality
of resumed and uninterrupted training weights, deterministic worker-independent
masks, hidden-input isolation, score arithmetic, complete coverage and patient/test
boundaries. The synthetic integration fixture has no test or diseased-training
image files, so accidental loading of those images would fail.

A bounded real EyePACS CUDA smoke check ran one epoch with four healthy training
images (one optimizer update), four healthy validation images and eight diagnostic
validation images. At 512x512, AMP and batch size 4, peak Torch CUDA allocation was
1.481 GiB and reservation was 1.746 GiB on the RTX 5070. A separate eight-image,
16-pattern validation smoke evaluation measured every retinal pixel four times,
using 0.322 GiB allocated / 0.443 GiB reserved at inference image batch 1 and pattern
batch 2. Example figures cover levels 0-4; residual maps use a shared 0-0.15 range.
The reconstructions after one update are not evidence of learned healthy anatomy.
Subset ranking metrics are pipeline checks and do not establish DR performance.

New artifacts are exclusively under
`results/autoencoder_v2/cuda_smoke_512_20261123/` and its validation subdirectory.
The preservation audit under `results/autoencoder_v2/implementation_audit_20261123/`
records hashes of 125 pre-existing source/result files and the original research-log
prefix. Previous V1 experiments and their recorded findings remain untouched.
No full training or final test evaluation was run.

V2 changes resolution, bottleneck and objective simultaneously: a V2-versus-V1
comparison cannot attribute an improvement to an individual change. Future focused
ablations should hold the backbone/resolution fixed while changing the objective,
then vary resolution and downsampling separately. Residual heatmaps remain exploratory;
without lesion-level annotations they do not establish lesion localization.
