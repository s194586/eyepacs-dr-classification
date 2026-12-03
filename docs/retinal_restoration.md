# Retinal Restoration Autoencoder

## Published methods

| Method | Architecture, training, and inference verified from the sources |
| --- | --- |
| WDMT-Net, MICCAI 2022 | A four-down/four-up grayscale U-Net with double 3×3 convolution, batch normalization and ReLU, max pooling, and bilinear upsampling. The author model uses encoder widths 64/128/256/512/512 and decoder output widths 256/128/64/64. Each stage concatenates `αE + (1−α)D` with `detach(D)`. At `α=0` the signal comes entirely from the decoder. A 1×1 output convolution predicts grayscale intensity and optionally a HOG visualization channel. Healthy training minimizes the sum of reconstruction and HOG MSE, sampling one HOG cell size (4, 8 or 16) per target. IDRiD and ADAM inputs are resized to 768 square and split into nine 256-pixel patches. The paper specifies a decrease of 0.05 per epoch, Adam at `1e-4` with weight decay `5e-5`, batch 32, and absolute gray residuals for localization. The release distributes the decrease over batches, uses AMSGrad, and tracks the best AUC on its evaluation set. [Paper, §§2–3](https://pamixsun.github.io/papers/zhang2022multitask.pdf), [model](https://github.com/WentianZhang-ML/WDMT-Net/blob/main/models.py), [training](https://github.com/WentianZhang-ML/WDMT-Net/blob/main/main.py), [HOG preparation](https://github.com/WentianZhang-ML/WDMT-Net/blob/main/data_find.py) |
| GatingAno, Pattern Recognition 2024 | The journal abstract describes adaptive gating highway connections, HOG and adversarial training on IDRiD and ADAM. The release uses the WDMT layer widths and blend geometry, one gate per decoder stage, and a spectral-normalized patch discriminator shared by grayscale and HOG predictions. The gates start at one and decay by 0.05/0.04/0.03/`deta` per epoch in deepest-to-shallowest order, split across batches. The CLI defaults `deta` to 0.02. Training adds binary cross-entropy adversarial terms weighted at 0.05 per head to grayscale and HOG MSE. Pixel evaluation uses intensity L1. Image evaluation compares bottleneck features of the input and its reconstruction and measures the spread of the patch distances. These details come from the release. Access to the full journal text was limited. [Publisher abstract](https://doi.org/10.1016/j.patcog.2023.110167), [model](https://github.com/WentianZhang-ML/GatingAno/blob/main/models.py), [training](https://github.com/WentianZhang-ML/GatingAno/blob/main/train_func.py), [entry point](https://github.com/WentianZhang-ML/GatingAno/blob/main/main.py), [evaluation](https://github.com/WentianZhang-ML/GatingAno/blob/main/evaluate.py) |
| DRAEM, ICCV 2021 | A three-channel encoder–decoder restores a clean target from a simulated input with MSE plus patch SSIM. The released branch uses four pools, encoder widths 128/256/512/1024/1024, batch-normalized 3×3 convolutions, bilinear upsampling and no encoder-to-decoder skips. Its linear 3×3 head returns three channels. A second U-Net-like branch receives the six-channel input and restoration pair, and its focal loss also trains the reconstruction branch. The second branch supplies the published anomaly map. The paper uses Perlin support and augmented external DTD textures on MVTec AD. The released loader uses OpenCV color order, a fixed 0.5 Perlin threshold, rotational augmentation and a clean branch. [Paper, §3](https://arxiv.org/html/2108.07610), [model](https://github.com/VitjanZ/DRAEM/blob/main/model_unet.py), [loader](https://github.com/VitjanZ/DRAEM/blob/main/data_loader.py), [training](https://github.com/VitjanZ/DRAEM/blob/main/train_DRAEM.py) |
| Liu et al., ISBI 2022 | The authors' abstract describes an autoencoder with a memory module restoring healthy fundus images corrupted with Perlin-based simulations and a false-positive suppression algorithm for poorly reconstructed regions. The full methods and official code could not be verified. Layer layout, losses, suppression rules and metrics are unspecified here. [Publication](https://doi.org/10.1109/ISBI52829.2022.9761586), [authors' abstract as indexed](https://test-api.eurekamag.com/research/096/059/096059667.php) |
| ReSynthDetect, BMVC 2023 | Stage one trains a clean fundus autoencoder with L2. Stage two freezes its encoder, discards its decoder, and concatenates reconstruction features into a skip-connected U-shaped localizer trained on synthetic masks with focal loss. The generator augments healthy source fundus crops, thresholds Perlin noise, and blends crops into another healthy eye with distance-transform weights. The localizer provides pixel scores and the highest ten pixels are averaged for eye scoring. The paper uses CLAHE and reports EyeQ image-level and IDRiD pixel-level results. A public author implementation could not be verified. [Paper, §§3–4](https://papers.bmvc2023.org/0099.pdf), [BMVC entry](https://proceedings.bmvc2023.org/99/) |
| Lesion2Void, ISBI 2022 | The authors describe random multi-patch erasure on healthy fundus images, convolutional restoration of complete images, and inference scoring from errors on erased patches on EyeQ. The accessible author abstract does not specify the layer layout, mask-channel interface or loss. Full methods and official code could not be verified. [Publication](https://doi.org/10.1109/ISBI52829.2022.9761593), [IEEE conference abstract](https://resourcecenter.ieee.org/conferences/isbi-2022/spsisbi22vid0288) |

WDMT-Net's own ablation found that ordinary U-Net skips improved reconstruction loss while hurting its anomaly ranking. Its decayed-skip ablation improved ranking on the paper's two benchmarks. DRAEM shows why corruption can teach restoration, but its published detection results include the learned localizer. ReSynthDetect provides evidence for blending normal fundus texture in its own localization setup. These experiments motivate measuring restoration and localization separately on EyePACS. [WDMT-Net, Table 1](https://pamixsun.github.io/papers/zhang2022multitask.pdf), [DRAEM, §§3–4](https://arxiv.org/html/2108.07610), [ReSynthDetect, §4.3](https://papers.bmvc2023.org/0099.pdf)

## Proposed EyePACS baselines

Use the archived V2 split manifest, verified against the original patient-level, severity-stratified seed-42 split. Counts are 18,070 DR0 train eyes, 3,865 DR0 validation eyes, and 5,268 total validation eyes. Use original EyePACS training JPEGs, existing `crop_resize` to 512 × 512, and RGB in `[0,1]`. Real DR-positive images enter only the explicit final validation command. Texture donors come from the DR0 training roster. Raw preprocessing keeps the existing black-border crop without photometric correction. FOV is the largest foreground component above an RGB maximum of 0.02 with holes filled. An eye with an empty FOV stays in the cohort, uses full-frame fidelity measurement and receives a neutral zero residual score.

Both models take three RGB channels and return a same-resolution RGB image in `[0,1]`. Four pools take the default encoder widths 16/32/64/128/128 through spatial sizes 512/256/128/64/32. Each encoder block uses two 3×3 convolutions. The decoder uses bilinear interpolation to the recorded sizes and two 3×3 convolutions per stage, with output widths 64/32/16/16 and a sigmoid RGB head. The base width is configurable. The synthetic mask is available to the loss and metrics only.

**A. WDMT-Net RGB adaptation.** Use batch normalization, ReLU, a 1×1 RGB head, and the paper's `concat(αE + (1−α)D, detach(D))` at all four scales. Train on clean-to-clean RGB using full-frame MSE, Adam/AMSGrad, `1e-4` learning rate and `5e-5` weight decay. For one-based epoch `e`, use `α = max(0, 1−0.05(e−1))`. Checkpoint selection starts at epoch 21, when `α=0`. Inference uses `α=0`. The optional HOG head adds unit-weight MSE against a single unsigned nine-bin HOG visualization of clean luminance, with a deterministic per-eye, per-epoch choice of cell size 4/8/16. The visualization rasterization is local to this experiment. RGB sigmoid, whole-frame inputs, width, epoch-wise schedule, constant learning rate, and selection protocol are EyePACS adaptation choices.

**B. DRAEM-inspired restoration only.** Use group normalization, ReLU, a 3×3 RGB head, and a no-skip decoder. Train on `corrupted → original` with Adam at `1e-4`. Use Perlin corruption for the first comparison and include 20% clean draws. An optional controlled variant adds `βE` to the decoder features at 1/8 and 1/4 resolution only, with `β=0.25` in the comparison command. The full-resolution decoder runs at inference on the observed RGB image. The encoder and decoder train together.

For B, form `P = mean_RGB((reconstruction − original)²)` and `S = 1 − mean_RGB(SSIM(reconstruction, original))`. Compute SSIM in FP32 with an 11×11 Gaussian (σ 1.5), zero padding, input range 1, and constants `0.01²` and `0.03²`. The default loss is `mean_FOV(P + S)` per eye, averaged over the batch. The optional region-balanced loss averages `mean_anomaly(P + S)` and `mean_unaffected_FOV(P + S)` with equal weights over available regions, then averages eyes. On clean draws, the unaffected term supplies the entire signal. SSIM region membership is defined by the window center.

## Synthetic generator

- Use seeded local crops with thresholded gradient Perlin noise. The general baseline blends procedural texture and randomized RGB shifts in the masked crop.
- For fundus texture mixing, augment a fully retinal healthy donor crop with color, contrast and orientation changes, then blend it into a Perlin-shaped target area. Use normalized distance-to-boundary with randomized opacity.
- Include exploratory dark spots, lobed irregular reddish-brown regions, and clustered bright yellow-white regions. The names describe synthetic appearance. These examples have no clinical lesion validation.
- Vary crop placement, count, size, roughness, contrast, texture and opacity. Form support on a three-pixel inset of the clean FOV, with placement limited to that footprint. Compose only on that support. Return the original RGB, modified RGB, and the exact set of pixels with a changed RGB value, after clipping and 8-bit quantization. Clean examples have a zero mask.
- Train corruption is keyed by training seed, eye ID and epoch. Validation uses a constant epoch and dedicated seeds. The generalization profile mixes all five families with smaller, lower-opacity changes and different spatial frequencies. Report both profiles, including per-family results.

## Selection, evaluation, and visuals

1. Verify the manifest and inspect synthetic examples at native 512 resolution. Check RGB equality outside the exact mask, mask containment, clean draws, edge behavior, and determinism on both profiles.
2. Run focused tests and a short fixed-minibatch CUDA overfit for each baseline. Save initial/final losses, peak allocated and reserved memory, an RGB checkpoint, and representative artifacts from the fixed healthy validation sample.
3. For later training, use both clean DR0 validation and seeded synthetic DR0 validation for selection. Minimize `0.5 × clean FOV MSE + 0.5 × synthetic region-balanced MSE`. Use the same synthetic profile and seed across the primary A and B comparisons. Generalization results stay outside selection.
4. Evaluate the selected checkpoint on clean, matched synthetic and shifted synthetic DR0 validation. Report FOV MAE, MSE, PSNR and SSIM on clean inputs. Report the corrupt-to-clean and restoration-to-clean anomaly MAE, their fractional reduction, and unaffected FOV MAE and SSIM. Report image-macro pixel ROC-AUC and AP for input-to-reconstruction absolute residual and SSIM discrepancy inside FOV. Count images with both mask classes and report results by family.
5. Predefined real-image primary score is the mean of the highest `ceil(0.01 × FOV_pixels)` channel-mean absolute residuals, using the largest near-black-thresholded, hole-filled FOV from the observed image. The primary endpoint is DR0 vs DR1–4, reporting ROC-AUC and Average Precision. The exploratory endpoint is DR0 vs DR2–4, excluding DR1. Also report DR0 vs each individual positive grade. Other aggregations are exploratory, including global mean, top 5%, maximum and top three mean over 16×16 and 32×32 patches, and analogous SSIM-discrepancy scores. Patch cells need at least 25% FOV coverage.
6. Pair archived V1 top 5% pixel L1, V2 `top5pct`, and historical random-bank PatchCore top 5% validation scores by eye, patient and DR grade. Use the same resampled patients and all of their eligible eyes for each paired delta. Report 2,000-draw percentile 95% intervals on ROC-AUC and AP differences and the number of valid draws. Use the predefined new score throughout.

Visual panels show original RGB, observed/corrupted RGB, reconstructed RGB, exact mask, FOV, channel-mean absolute residual, and SSIM discrepancy. Use fixed display scales across examples. Save lossless full-resolution RGB and mask PNGs and the unscaled float residual maps. Include clean examples and each synthetic family, with independently seeded matched and shifted samples. Real examples use DR grade labels and no synthetic overlay.

## RTX 5070 12 GB

Start at width 16, batch size 2 and BF16 autocast. Full-resolution feature activations, the double-width WDMT decoder inputs, and B's FP32 SSIM statistics are the main memory costs. A single `[2,16,512,512]` BF16 feature tensor is 16 MiB before saved intermediates, gradients, optimizer state or convolution workspace. Width 64 and the published WDMT batch size of 32 are different workloads. Record peak allocated and reserved CUDA memory for each smoke run and leave headroom for the Windows desktop and CUDA workspace. Batch size 1 is available for memory-constrained runs.

## Stage-one verification

The runs used PyTorch 2.11.0+cu128 on an RTX 5070, BF16 autocast, base width 16 and batch 2. Each used two original DR0 training eyes, two DR0 validation eyes and 16 optimizer steps on a fixed minibatch at smoke learning rate `1e-3`. WDMT compressed the skip schedule into the first five steps. B used two Perlin-corrupted inputs. The initial and final losses use evaluation mode and `α=0` in both measurements.

| Model | Parameters | Initial → final fixed-minibatch loss | Peak allocated | Peak reserved |
| --- | ---: | ---: | ---: | ---: |
| WDMT RGB with HOG | 1,080,980 | 0.15858 → 0.10811 | 0.430 GiB | 0.506 GiB |
| Restoration, no skips | 885,507 | 0.45264 → 0.16872 | 0.804 GiB | 0.857 GiB |

The loss fell for both models. Mean per-eye fractional removal on the two matched synthetic validation eyes was −1.175 for WDMT and −0.231 for B. Restorations still blurred anatomy, and error in the changed regions exceeded the input corruption error on average. These runs verify optimization and artifact generation. They provide no evidence of useful anomaly removal on unseen eyes at this step count.

Eight focused tests passed. Fourteen saved panels were checked for native 512-pixel RGB, finite native maps, exact support and FOV containment. Reloading the restoration checkpoint with two Windows data loader workers reproduced all 14 score rows exactly. The three archived reference tables joined the full validation roster of 5,268 eyes from 2,634 patients. Stage-one runs used only DR0 images.

[WDMT smoke summary](../results/retinal_restoration/wdmt_hog_cuda_smoke_512/summary.json) · [Restoration smoke summary](../results/retinal_restoration/restoration_cuda_smoke_512/summary.json) · [Restoration synthetic metrics](../results/retinal_restoration/restoration_cuda_smoke_512/synthetic_metrics.json) ·

The case panels and their exact paths are recorded in the controlled presentation asset manifest.

## PowerShell commands

Run from the `eyepacs-dr-classification` repository. Run names are exclusive output directories beneath `results/retinal_restoration`.

```powershell
# Run this block from the repository root.
$Python = '.\.venv\Scripts\python.exe'
$Train = '.\scripts\train_retinal_restoration.py'
$Evaluate = '.\scripts\evaluate_retinal_restoration.py'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
& $Python -B -m unittest discover -s tests -p 'test_retinal_restoration.py' -v

$Smoke = @('--scope','smoke','--device','cuda','--amp','--base-channels','16','--batch-size','2','--smoke-steps','16','--corruption','perlin')
& $Python -B $Train @Smoke --model wdmt --hog --run-name wdmt_hog_cuda_smoke_512_repeat
& $Python -B $Train @Smoke --model restoration --run-name restoration_cuda_smoke_512_repeat

$Full = @('--scope','full','--device','cuda','--amp','--base-channels','16','--batch-size','2','--workers','2','--epochs','40','--patience','8','--seed','42','--corruption','perlin')
& $Python -B $Train @Full --model wdmt --hog --run-name wdmt_rgb_hog_512_seed42
& $Python -B $Train @Full --model restoration --run-name restoration_perlin_noskip_512_seed42
```

Use separate run names for the optional HOG-off, fixed coarse-skip and region-balanced training comparisons.

```powershell
& $Python -B $Train @Full --model wdmt --run-name wdmt_rgb_512_seed42
& $Python -B $Train @Full --model restoration --skip-strength 0.25 --run-name restoration_perlin_coarseskip_512_seed42
& $Python -B $Train @Full --model restoration --region-balanced --run-name restoration_perlin_balanced_512_seed42
```

`--corruption mixed` selects among all five families on modified training draws. `--corruption fundus_texture` isolates the healthy-donor mix. To change corruption families in a command, replace `perlin` in the `$Full` argument array.

The following evaluation commands use the selected B checkpoint. The same commands accept the selected WDMT checkpoint with a distinct run name. `--save-all` exports a native example bundle for every evaluated eye and uses several GiB of disk space.

```powershell
$Checkpoint = 'results/retinal_restoration/restoration_perlin_noskip_512_seed42/best_model.pt'
$EvalCommon = @('--checkpoint',$Checkpoint,'--device','cuda','--amp','--batch-size','2','--workers','2')
& $Python -B $Evaluate @EvalCommon --scope synthetic --run-name restoration_noskip_synthetic_512_seed42
& $Python -B $Evaluate @EvalCommon --scope real --compare-history --bootstrap-draws 2000 --run-name restoration_noskip_drval_512_seed42
```
