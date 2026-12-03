# Healthy-only retinal restoration capacity comparison

## Controlled protocol

Each configuration trains on the same 2,000 DR0 training eyes for ten complete epochs and is evaluated on the same 256 DR0 validation eyes, one per patient. The cohorts come from the archived patient-level split and share no patients. Selection seeds are 42 for training and 42500 for validation. The run records the original-image, mask, identity, order and corruption fingerprints. The published schedule contains the exact eye order and change count for every batch in all ten epochs.

| Model | Base channels | Coarse skip strength | Trainable parameters |
| --- | ---: | ---: | ---: |
| A | 16 | 0 | 885,507 |
| B | 32 | 0 | 3,535,875 |
| C | 64 | 0 | 14,131,203 |
| D | 64 | 0.25 | 14,131,203 |

All four use the original 512 × 512 RGB crop-resize pipeline, the same Perlin generator and matched profile, the default FOV-mean MSE + SSIM loss, Adam with learning rate `1e-4`, and batch size four with BF16 autocast. Every model produces a full-size RGB image from RGB input. The seed-42 Perlin schedule changes each epoch and uses the existing 20% clean-draw probability. One immutable schedule serves every model. C and D start with identical parameter tensors. D adds `0.25 × encoder_features` at one-eighth and one-quarter resolution, the existing coarse-skip setting. The study runs 5,000 optimizer updates per model and retains every completed epoch checkpoint.

Training uses the contiguous tensor layout. A batch-four preflight measured it faster than channels-last at all three widths on this host. The runner checks available CUDA memory and completes two disposable optimizer updates per configuration before starting the comparison. The preflight models are then discarded and the four study models are initialized from seed 42.

## Evaluation and artifacts

- Evaluate the initial weights and epochs 1, 3, 5 and 10. Each evaluation measures all 256 eyes as clean RGB, matched Perlin, fundus texture mixing, dark spots, irregular hemorrhage-like regions and bright exudate-like regions. Perlin uses validation seed 42001. The held-out families use seed 42002 and the same generator profile. Fundus donors come from the 2,000 selected training eyes.
- Report per-eye RGB MAE and SSIM inside the retinal field, input and restored MAE inside the exact synthetic support, and restored MAE in the unaffected field. The unchanged input is the paired anomaly-removal baseline. All metrics are in `[0,1]` RGB units. The strong-edge ratio compares restored to reference luminance-gradient magnitude at the top decile of positive reference gradients in unaffected windows. Gradient cosine measures whether those edges also align. An unaffected SSIM window lies entirely inside the unmodified retinal area.
- Report per-eye synthetic pixel ROC-AUC and average precision with the RGB mean absolute input-to-reconstruction residual. Compute thresholds at distinct scores and average per-eye metrics within each profile. Preserve the number of eyes with both mask classes and the affected pixel count. The held-out families are procedural image perturbations with exact support masks.
- Measure vessel and optic-disc MAE, SSIM, gradient ratio and gradient cosine within fixed boxes on eight reviewed validation originals. These are region-level fidelity measurements. The boxes were selected before viewing reconstructions. Unaffected pixels or windows within each box are used for synthetic profiles. Keep whole-field results on all 256 eyes.
- Save lossless 512-pixel RGB reproductions, exact synthetic masks and float maps for four fixed example eyes. Matched panels compare the RGB output, input residual, error against the healthy target, gradient image, and the same optic-disc and vessel crops. Display bounds are `0–0.20` for RGB residuals and `0–0.075` for gradient magnitude across models, epochs and examples.
- Use the epoch-10 results for A/B/C capacity comparisons and the C/D skip comparison. The runner reports mean paired differences and 95% percentile intervals from 2,000 resamples of the independent validation patients. Each patient contributes one eye to each profile.

## Epoch-10 results

The run completed 20,000 updates in 45 min 39 s wall time. The 2,000 training eyes represent 1,890 patients, and the shared schedule contains 3,960 clean draws out of 20,000 eye presentations per model. All four models evaluated all 256 validation eyes at each of the five milestones in all six profiles. One fundus-texture draw had an empty modification mask, leaving 255 eyes for that profile's anomaly-region and localization scores. Preflight CUDA memory was 10.78 GiB free of 11.94 GiB total. The largest training reservation was 6.16 GiB.

### Clean reconstruction and matched Perlin

The shared input anomaly-region MAE was 0.07528 on Perlin. Unaffected input MAE was zero because the generator changes exactly the masked pixels. The restoration columns are means across the 256 eyes.

| Model | Clean MAE | Clean SSIM | Clean strong-edge ratio | Perlin anomaly MAE after | Perlin unaffected MAE after | Perlin pixel ROC-AUC | Perlin pixel AP | Perlin eyes improved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0.03688 | 0.88452 | 0.279 | 0.05251 | 0.03548 | 0.7607 | 0.1005 | 218/256 |
| B | 0.04271 | 0.89372 | 0.460 | 0.06010 | 0.04203 | 0.7464 | 0.1047 | 189/256 |
| C | 0.04172 | 0.88259 | 0.309 | 0.06410 | 0.04073 | 0.7661 | 0.0880 | 183/256 |
| D | 0.04196 | 0.93670 | 0.814 | 0.07172 | 0.04052 | 0.6396 | 0.0763 | 165/256 |

### Held-out families

| Family | Input anomaly MAE | Restored MAE A | B | C | D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fundus texture | 0.08548 | 0.05381 | 0.06124 | 0.06413 | 0.07824 |
| Dark spots | 0.08484 | 0.03657 | 0.05277 | 0.03943 | 0.06943 |
| Hemorrhage-like | 0.05374 | 0.04354 | 0.04719 | 0.04246 | 0.05438 |
| Exudate-like | 0.18073 | 0.06216 | 0.06984 | 0.11123 | 0.09685 |

| Family | A ROC-AUC / AP | B ROC-AUC / AP | C ROC-AUC / AP | D ROC-AUC / AP |
| --- | ---: | ---: | ---: | ---: |
| Fundus texture | 0.753 / 0.116 | 0.738 / 0.124 | 0.755 / 0.099 | 0.644 / 0.074 |
| Dark spots | 0.817 / 0.104 | 0.705 / 0.064 | 0.849 / 0.114 | 0.543 / 0.017 |
| Hemorrhage-like | 0.659 / 0.016 | 0.681 / 0.025 | 0.733 / 0.023 | 0.520 / 0.010 |
| Exudate-like | 0.925 / 0.398 | 0.879 / 0.386 | 0.871 / 0.162 | 0.863 / 0.418 |

### Reviewed healthy anatomy and compute

The following clean-input ROI metrics are means over the eight reviewed eyes. Ratios approaching one preserve edge magnitude, and the CSV also records gradient alignment.

| Model | Optic-disc SSIM | Optic-disc edge ratio | Vessel SSIM | Vessel edge ratio | Training time | Evaluation time | Peak training allocated / reserved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0.778 | 0.195 | 0.876 | 0.075 | 3m 45s | 55s | 1.59 / 1.70 GiB |
| B | 0.797 | 0.310 | 0.888 | 0.282 | 6m 10s | 1m 21s | 2.80 / 3.33 GiB |
| C | 0.782 | 0.231 | 0.876 | 0.083 | 13m 23s | 2m 24s | 5.29 / 6.16 GiB |
| D | 0.916 | 0.753 | 0.937 | 0.740 | 13m 29s | 2m 24s | 5.29 / 6.16 GiB |

**A/B/C capacity.** B increased whole-field clean edge retention by 0.1815 over A (paired 95% interval 0.1715 to 0.1917) and preserved more vessel signal in the reviewed boxes. A had the lowest Perlin error after restoration and the lowest mean anomaly error on fundus texture, dark spots and exudate-like perturbations. B's Perlin AP exceeded A's by 0.0042 (95% interval −0.0060 to 0.0143). C reduced neither Perlin anomaly error nor clean SSIM relative to B at the same update count, while using about 2.2 times B's training time. C led dark-spot localization and had the lowest hemorrhage-like error. Capacity gains varied by endpoint.

**C/D coarse skips.** D increased clean edge retention by 0.5053 (0.4841 to 0.5262) and clean SSIM by 0.0541 (0.0510 to 0.0571). It preserved fine vessels and optic-disc margins in the matched panels. Perlin anomaly-region MAE increased by 0.00762 (0.00418 to 0.01075) and Perlin pixel ROC-AUC fell by 0.1265 (−0.1503 to −0.1013). Dark-spot and hemorrhage-like localization also declined. Exudate-like AP improved from 0.162 to 0.418. The C/D comparison exposes a trade-off between keeping reference anatomy and passing synthetic anomalies through the decoder.

## Full-training recommendation

Use **B, width 32 with no skips**, as the lead configuration for a future full healthy-only run. It retained more vessel structure than A or C and lowered anomaly-region MAE in all five synthetic profiles. The paired difference in matched Perlin AP between A and B was small and uncertain. Keep A as the stronger anomaly-removal control. D provides the clearest example of anatomy preservation and leaves more Perlin, dark-spot and hemorrhage-like error against the healthy target than C. B still loses fine vessel detail. Track clean SSIM, reviewed anatomy and held-out synthetic localization during scale-up.

[All milestone metrics](../results/retinal_restoration/healthy_capacity_2000x256_512/comparison/metrics_by_profile.csv) · [Per-eye metrics](../results/retinal_restoration/healthy_capacity_2000x256_512/comparison/per_eye.csv) · [Reviewed anatomy metrics](../results/retinal_restoration/healthy_capacity_2000x256_512/comparison/anatomy_by_profile.csv) · [Paired epoch-10 differences](../results/retinal_restoration/healthy_capacity_2000x256_512/comparison/paired_epoch10.csv) · [Epoch timings and memory](../results/retinal_restoration/healthy_capacity_2000x256_512/comparison/epoch_timings.csv)

·

The case panels and their exact paths are recorded in the controlled presentation asset manifest.

Verification covered all 30,720 eye-profile rows, 1,920 ROI rows, 480 RGB and native-map groups, and 120 matched panels. All ten epoch schedule hashes matched across A/B/C/D. C and D had identical initialization hashes. The focused regression suite passed eight tests. Reference tests checked the cached corruption against the original dataset and the pixel rankings against scikit-learn with tied residual scores.

## Reproduce in PowerShell

```powershell
# Run this block from the repository root.
$Python = '.\.venv\Scripts\python.exe'
$Study = '.\scripts\run_retinal_restoration_comparison.py'
& $Python -B $Study --run-name healthy_capacity_2000x256_512_repeat --data-threads 8
```

To continue an interrupted run from its last completed epoch, use the same run name and add `--resume`. The runner rechecks the frozen manifest and schedule and retains completed checkpoints and evaluation folders.

Deferred full-training configuration for B, using the original healthy and synthetic checkpoint-selection objectives.

```powershell
$Train = '.\scripts\train_retinal_restoration.py'
& $Python -B $Train --scope full --model restoration --device cuda --amp `
  --base-channels 32 --skip-strength 0 --batch-size 4 --workers 2 --seed 42 --lr 0.0001 `
  --corruption perlin --clean-probability 0.20 --epochs 40 --patience 8 `
  --run-name restoration_perlin_noskip_w32_b4_seed42
```
