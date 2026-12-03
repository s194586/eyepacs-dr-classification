# EyePACS V1–V4 research summary

The research compared healthy-only anomaly ranking with supervised five-grade diabetic retinopathy (DR) classification. The five-grade experiments used fixed patient-level partitions. The inner development cohort had 3,690 eyes. The previously explored original validation cohort had 5,268 eyes from 2,634 patients, with 1,403 DR-positive eyes. The locked V4 readouts were fit on the original 24,588 training eyes. Binary ROC-AUC and average precision (AP) generally compare DR0 with DR1–4. Five-grade macro F1, balanced accuracy and quadratic weighted kappa describe grading.

[Representative aggregate results](eyepacs_research_results.csv) · [Reproduction and input scope](eyepacs_reproduction.md)

## V1 · Healthy-only reconstruction

The 256×256 no-skip autoencoder had 1,775,619 parameters and used healthy RGB reconstruction. The nine-epoch run selected epoch 8 by healthy validation reconstruction loss. Its masked mean residual achieved **0.4807 ROC-AUC and 0.2635 AP**. The highest AUC among the saved residual aggregations was **0.4957** for 32×32 patch max. Frozen V1 local features raised ranking to **0.5382 AUC and 0.2928 AP** with a healthy nearest-neighbor reference. Anatomical reconstruction alone gave little evidence for separating DR. A separate three-epoch pilot had a historical test evaluation, documented in the research log. [V1 research log](autoencoder_research_log.md)

## V2 · Inpainting

The 512×512 inpainting autoencoder received masked RGB and a hidden-region indicator. It had 446,499 parameters and optimized hidden-pixel L1 on healthy eyes. The selected epoch-29 checkpoint gave **0.4703 AUC and 0.2582 AP** for mean error and **0.4945 AUC and 0.2649 AP** for patch maximum in the full four-pattern validation. Border, mask phase, stride alignment and frozen-feature experiments probed the weak residual ranking. [V2 method](autoencoder_v2.md) · [Frozen diagnostics](frozen_v2_followup.md)

## Pretrained features · Healthy-reference kNN

The PatchCore-inspired line scored patch embeddings against a bank sampled from healthy training eyes. The spatial anomaly maps show feature distance. The protocol does not decode an image. Frozen WideResNet-50-2 with a 4,096-vector random bank and retrospective top-5% aggregation reached **0.6358 AUC and 0.3863 AP** on original validation. Coreset selection gave **0.6349 and 0.3854**. ConvNeXt-Large stages 2+3 reached **0.6287 and 0.3858**. On a matched 128-eye validation pilot, DINOv2 block 6 reached **0.6715 and 0.4464** versus WRN **0.6962 and 0.4631**. The DINOv3 candidate was gated at the time. The team’s supervised DINOv3 linear probe is a separate experiment.

Retrospective quality strata differed in size, prevalence and grade composition. EyeQ manual ratings were absent for 3,420 original validation eyes. The archive separates grouping the same scores by quality from changing the healthy reference bank while holding the evaluation cohort fixed. [Pretrained implementation](pretrained_patch_anomaly.md) · [Full validation comparison](pretrained_patch_anomaly_full_validation.md)

## V3 · Restoration and frozen feature discrepancy

The width-32, no-skip restoration model had 3,535,875 parameters and learned to restore synthetically corrupted healthy RGB at 512×512. The frozen analysis reused the actual RGB restoration for each residual. Its top-1% RGB L1 score reached **0.5152 AUC and 0.2885 AP**. The bottleneck features used training-only healthy normalization. Euclidean discrepancy reached **0.6113 AUC and 0.3665 AP**. Cosine discrepancy reached **0.6614 AUC and 0.4592 AP**, an increase of **0.1461 AUC** over RGB with paired patient-bootstrap 95% CI **[0.1201, 0.1726]**. Green RGB and high-pass controls gave smaller or negative gains. Case panels describe illumination, vessels and artifacts as well as disease signs. The synthetic and real comparisons were exploratory. [Restoration](retinal_restoration.md) · [Capacity and skip controls](retinal_restoration_healthy_comparison.md) · [Corruption diagnostics](retinal_restoration_diagnostic.md)

## V4 · Locked supervised readouts

The V3 encoder fed field-of-view-aware average and top-1% pooling from blocks 3 and 5. A 768→512→256 projection produced unit-normalized embeddings. A is the frozen V3 baseline with training-only fitted readouts. C used supervised contrastive learning (SupCon), temperature 0.10. D used cross-entropy. The final protocol shared 512×512 RGB, 40 views per patient-balanced batch, photometric-only augmentation and the original 10,000-update schedule. The primary endpoint was original 256D linear-probe macro F1. The inner development comparison selected C1200 and D6000, with D1200 retained for the matched budget. C10000 was an exploratory continuation. The centered 768D probe used the original training mean.

| Final model | Original 256D macro F1 | Original 256D AUC / AP | Centered 768D macro F1 |
|---|---:|---:|---:|
| A, frozen V3 | 0.2860 | 0.7294 / 0.5280 | 0.2889 |
| C1200, SupCon | 0.3307 | 0.7591 / 0.6028 | 0.3548 |
| D1200, matched cross-entropy | 0.3394 | 0.7602 / 0.5935 | 0.3430 |
| D6000, development-selected cross-entropy | 0.3892 | 0.7715 / 0.6353 | 0.3716 |
| C10000, exploratory SupCon | 0.3113 | 0.7643 / 0.6212 | 0.3970 |

D6000 led the locked primary endpoint (patient-bootstrap 95% CI **[0.3617, 0.4164]**). At 1,200 matched updates, C's centroid AUC gain over D on inner development was **+0.0263 [0.0116, 0.0411]**. On original validation that matched contrast was **−0.0126 [−0.0233, −0.0016]**. The D6000–C1200 comparison uses independently selected update budgets. The historical feasibility study also documents the weaker triplet, CLAHE and geometry controls. [Aggregate table](eyepacs_research_results.csv)

## Projection compression and the DR0/DR1 limit

Longer SupCon training reduced loss, while validation projected C effective rank fell from **5.21 to 3.58** from C1200 to C10000. The centered pooled rank rose from **23.00 to 28.37**. In the 3,690-eye inner development cohort the centered probe macro F1 improved **0.3634 to 0.3880** across those stops. On original validation it improved **0.3548 to 0.3970**, paired difference **+0.0422 [0.0218, 0.0634]**. This supports a readout-dependent compression effect and leaves the original primary result intact. Rare grades had high repeated patient sampling exposure, and DR0/DR1 remained weakly separated. Locked DR0/DR1 AUC ranged **0.5985–0.6195** across the evaluated probes. D6000 original 256D had DR1 precision **0.0938** and recall **0.4823** in the five-grade task.

Original validation was repeatedly explored. Inner development was patient-disjoint for supervised optimizer updates, and some development eyes may have participated in the healthy-only V3 pretraining. The research used one main training seed, and patient bootstrap intervals condition on the trained checkpoints. Centered 768D, the C10000 continuation, historical quality filtering and the small pretrained pilots have their own analysis scopes. The package preserves the historical V1 pilot test access in its provenance. [Reproduction and data-scope details](eyepacs_reproduction.md)
