# Retinal restoration at 500 optimizer steps

## Finding

Both losses lowered anomaly-region error on the two fixed training eyes. Mean anomaly-region error also fell on those eyes with freshly seeded corruptions. On 24 different DR0 patients, all four no-skip configurations increased mean anomaly-region MAE and RMSE relative to the corrupted input. The reconstructions also lost most of the gradient magnitude at strong unaffected edges. The experiment establishes fixed-batch fitting and leaves generalizable removal with anatomy preservation unverified.

## Implementation audit

- **Data and normalization.** The original JPEG loader converts OpenCV BGR to RGB, crops the black border and area-resizes to 512 × 512. The dataset divides the resulting uint8 channels by 255 and leaves them in `[0,1]`. The production model received exactly the observed three-channel tensor at its first convolution. The restorer uses GroupNorm and ReLU, four max-pool stages, bilinear decoding, and a 3×3 RGB head with sigmoid. At width 16 its bottleneck is 128 × 32 × 32. The default decoder has no bypass from encoder features or input pixels. [Preprocessing](../src/preprocessing.py) · [Dataset](../src/retinal_restoration_data.py) · [Model](../src/retinal_restoration_model.py)
- **Corruption support.** The generator applies uint8 RGB changes inside a three-pixel inset of the hole-filled retinal field. The exact mask is `any(corrupted != clean)` after clipping and quantization. Every diagnostic pair passed exact-mask, FOV-containment, RGB-range and DR0 split checks. The two fixed masks covered 2,388 and 2,293 pixels, or 1.24% and 1.01% of their fields. Unaffected input MAE and RMSE were exactly zero across all pairs. [Corruption generator](../src/retinal_restoration_corruption.py) · [Pair manifest and hashes](../results/retinal_restoration/removal_fixed500_verified_512/pairs.csv)
- **SSIM.** The production loss computes RGB local statistics in FP32 outside BF16 autocast using a zero-padded 11 × 11 Gaussian with σ 1.5 and data range 1. On the audit fixture, its CUDA discrepancy map agreed with an independent FP64 2-D implementation within `5.58e-5` in maximum absolute error. Self-comparison yielded exactly zero discrepancy and the perturbed fixture produced finite nonzero gradients. CUDNN TF32 was permitted in the environment. For anatomy evaluation, SSIM counts only windows wholly inside the unaffected FOV. [Numerical audit](../results/retinal_restoration/removal_fixed500_verified_512/numerical_audit.json)
- **Loss and gradients.** The default averages `RGB MSE + (1 − SSIM)` over the FOV per eye. The optional objective averages the two separately normalized affected and unaffected means with equal weights if both are present. At initialization, the mean absolute gradient at affected output pixels rose from `7.32e-6` to `2.97e-4` with region weighting, about 41×. Both objectives produced finite nonzero gradients in the first encoder block, the bottleneck, the last decoder block and the RGB head. Windows centered inside the anomaly also sent SSIM gradients to 5,852 unaffected pixels across the fixed pair. This follows from SSIM's spatial window and matters when interpreting the region-weighted loss. [Production update](../scripts/train_retinal_restoration.py) · [Numerical audit](../results/retinal_restoration/removal_fixed500_verified_512/numerical_audit.json)

## Protocol

The primary run reused the same two original DR0 training eyes and Perlin pairs as the previous smoke test. Each objective started from identical weights with a fresh Adam optimizer at `1e-3` and completed 500 updates using one immutable batch at 512 pixels and CUDA BF16 autocast. The script checked the input hashes and the final step counter for every trainable parameter. The exploratory width-32 run repeated the protocol on exactly the same pairs. Both used the original model and training update.

The validation roster contains one DR0 eye from each of 24 patients disjoint from training. The selection seed was 42500 and the matched Perlin corruption seed was 42001. The same clean targets, corrupted inputs and exact masks were used across objectives and widths. The two training eyes also had a fresh corruption at seed 42501. Clean validation and re-corrupted training were measured at steps 0 and 500. Fixed training and matched validation were measured at steps 0, 50, 100, 250 and 500. All error values below are means of per-eye metrics in `[0,1]` RGB units.

## Step-500 results

### Fixed training pairs

| Base channels | Training loss | Anomaly MAE before → after | Anomaly RMSE before → after | Unaffected MAE / RMSE after | Unaffected SSIM | Strong-edge ratio |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 16 | MSE + SSIM | 0.06760 → 0.01116 | 0.07479 → 0.01393 | 0.01376 / 0.02026 | 0.9083 | 0.327 |
| 16 | Region-weighted | 0.06760 → 0.00812 | 0.07479 → 0.01048 | 0.01596 / 0.02493 | 0.9040 | 0.265 |
| 32 | MSE + SSIM | 0.06760 → 0.01716 | 0.07479 → 0.02235 | 0.01973 / 0.03048 | 0.9015 | 0.259 |
| 32 | Region-weighted | 0.06760 → 0.00840 | 0.07479 → 0.01081 | 0.01476 / 0.02174 | 0.9078 | 0.310 |

At width 16, the two objectives lowered fixed-pair anomaly MAE by 83.5% and 88.0%, respectively, as a reduction of the mean. On the same eyes with fresh corruptions, mean MAE moved from 0.03691 to 0.01509 and 0.01128. The panels show that both models can erase synthetic contrast while also smoothing over surrounding vessels.

### Separate DR0 validation pairs

| Base channels | Training loss | Anomaly MAE before → after | Anomaly RMSE before → after | Unaffected MAE / RMSE after | Unaffected SSIM | Strong-edge ratio | Eyes with lower anomaly MAE |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | MSE + SSIM | 0.07882 → 0.13903 | 0.09008 → 0.15617 | 0.13075 / 0.15241 | 0.7940 | 0.252 | 6/24 |
| 16 | Region-weighted | 0.07882 → 0.13022 | 0.09008 → 0.14683 | 0.12590 / 0.14804 | 0.7966 | 0.200 | 7/24 |
| 32 | MSE + SSIM | 0.07882 → 0.14180 | 0.09008 → 0.15896 | 0.13798 / 0.15879 | 0.7838 | 0.181 | 5/24 |
| 32 | Region-weighted | 0.07882 → 0.13419 | 0.09008 → 0.15386 | 0.13122 / 0.15648 | 0.7870 | 0.327 | 5/24 |

Unaffected MAE and RMSE started at zero for the corrupted input. The strong-edge ratio divides restored by clean luminance-gradient magnitude at the strongest 10% of reference edges in unaffected windows. A ratio of 1 preserves the reference magnitude. The paired gradient cosine and the detailed panels also assess whether edges align. At width 16, mean strong-edge cosine was 0.315 for the default and 0.305 for the weighted model. On clean validation inputs, width-16 MAE was 0.13055 and 0.12569, close to the corresponding corrupted-input reconstructions. Poor fidelity therefore persists even when the synthetic anomaly is absent. The sample tests two-eye fitting and independent synthetic reconstruction. It does not estimate the performance of a model trained on the full DR0 population.

[Width-16 numerical results](../results/retinal_restoration/removal_fixed500_verified_512/metrics_by_step.csv) · [Width-32 numerical results](../results/retinal_restoration/removal_fixed500_width32_512/metrics_by_step.csv) ·  ·  ·

The case panels and their exact paths are recorded in the controlled presentation asset manifest.

## Trainable parameters and CUDA sizing

| Base channels | WDMT RGB | WDMT RGB + HOG | Restoration RGB, no skip or fixed coarse skips |
| ---: | ---: | ---: | ---: |
| 16 | 1,080,963 | 1,080,980 | 885,507 |
| 32 | 4,318,467 | 4,318,500 | 3,535,875 |
| 64 | 17,263,107 | 17,263,172 | 14,131,203 |

The grid measured RGB restoration with the default loss and WDMT RGB + HOG with `α=0.95`. Each case used two warm-up Adam updates followed by three timed updates on device-resident 512 RGB tensors. The device was an RTX 5070 with 11.94 GiB reported by CUDA. BF16 autocast was enabled and the PyTorch allocator was capped at 9.5 GiB. Table entries show the largest measured candidate. The failing batches hit the selected allocator cap. The measured rate excludes JPEG decode, CPU corruption, loader time and validation.

| Architecture | Base channels | Largest measured batch | Peak allocated / reserved | Eyes/s | Next attempted batch over cap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Restoration | 16 | 16 | 6.33 / 6.70 GiB | 98.9 | 24 |
| Restoration | 32 | 12 | 8.31 / 9.48 GiB | 57.6 | 16 |
| Restoration | 64 | 6 | 7.83 / 9.01 GiB | 26.6 | 8 |
| WDMT + HOG | 16 | 32 | 6.53 / 7.99 GiB | 110.3 | — |
| WDMT + HOG | 32 | 16 | 6.32 / 7.91 GiB | 57.5 | 24 |
| WDMT + HOG | 64 | 8 | 6.46 / 7.94 GiB | 25.9 | 12 |

Defer the full run. Use width 16, no skips, the default MSE + SSIM loss, batch 4 and BF16 as the reference configuration for a small healthy-only comparison. Batch 4 reserved 1.69 GiB and measured 105.3 eyes/s. Width 16 preserved more structure than width 32 with the default loss on the fixed and patient-disjoint cohorts. A matched comparison with the existing 0.25 coarse skips on varied DR0 training inputs would test whether the decoder can retain more anatomy. The full-run template below retains the planned `1e-4` learning rate, 20% clean draws and healthy/synthetic checkpoint selection. The learning rate and training duration still require population-scale evaluation. [CUDA grid](../results/retinal_restoration/removal_cuda_grid_verified_512/cuda_grid.csv)

## Reproduce in PowerShell

The commands create exclusive result directories. Change the run names on another repeat.

```powershell
# Run this block from the repository root.
$Python = '.\.venv\Scripts\python.exe'
$Diag = '.\scripts\diagnose_retinal_restoration.py'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
& $Python -B -m unittest discover -s tests -p 'test_retinal_restoration.py' -v
& $Python -B $Diag --mode overfit --base-channels 16 --run-name removal_fixed500_v16_repeat
& $Python -B $Diag --mode overfit --base-channels 32 --run-name removal_fixed500_v32_repeat
& $Python -B $Diag --mode cuda-grid --grid-objective default --run-name removal_cuda_grid_repeat
```

Deferred full-run template for the width-16 reference, pending a healthy-only fidelity check.

```powershell
$Train = '.\scripts\train_retinal_restoration.py'
& $Python -B $Train --scope full --model restoration --device cuda --amp `
  --base-channels 16 --batch-size 4 --workers 2 --seed 42 --lr 0.0001 `
  --corruption perlin --clean-probability 0.20 --epochs 40 --patience 8 `
  --run-name restoration_perlin_noskip_w16_b4_seed42
```

Eight focused regression tests and the diagnostic's exact and flat reconstruction controls passed. Both completed studies contain all five snapshots per objective for the two fixed training examples and two patient-disjoint examples. The initial setup attempts stopped before any optimizer update and remain in `removal_fixed500_512` and `removal_cuda_grid_512`. The completed runs linked above contain the measurements. Stage-two execution consisted of fixed-batch diagnostics and short CUDA checks on DR0 images.
