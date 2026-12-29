# Single-eye representations for diabetic retinopathy

**Can supervision improve detection of grade 2 or worse while holding the encoder, image stream and budget fixed?** On repeatedly consulted EyePACS development selection, joint supervision improved direct ROC-AUC over binary supervision by **0.01875** (paired 95% interval **0.0039 to 0.0330**). Its advantage over the five-class reference remains uncertain. These results establish neither independent test performance nor clinical validity.

[Reproduce the figures or run the models](reproduce.md) · [Full selection table](table.md) · [Paired contrasts](../../results/representation_learning/paired_intervals.csv) · [Previous V1–V4 work](../eyepacs_anomaly_research_summary.md)

## Study design

Each prediction uses one eye. **Any DR** means grades 1–4 versus 0. **Early DR** restricts the denominator to grades 0 and 1 and predicts grade 1. **Referable DR** is the study's grade-based proxy, grades 2–4 versus 0–1. **Advanced DR** means grades 3–4. Grading uses argmax over five grades or four groups (0/1, 2, 3, 4). Macro F1 and quadratic weighted kappa describe grading. Binary F1, precision, recall and specificity describe DR2+ at 0.50 unless stated otherwise.

| Development role | Patients | Eyes | DR0 | DR1 | DR2 | DR3 | DR4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fit | 4,959 | 9,918 | 7,075 | 781 | 1,588 | 270 | 204 |
| Selection | 1,045 | 2,090 | 1,544 | 141 | 309 | 53 | 43 |

The two eyes of each patient stay together. The original selection split used 10% of an earlier optimizer pool, stratified by worst-eye grade (seed 62046). V11 inherited this assignment, removed an additional stratified patient subset from fitting (seed 611042) and applied duplicate quarantine. Reproduction requires the resulting ordered manifests. Splitting the full dataset with the same seeds would change the cohort. The team's cleaned cohorts and earlier historical evaluations have different sampling histories.

### Architecture and estimation

```mermaid
flowchart LR
    A["RGB eye"] --> B["Crop and resize to 512 × 512"]
    B --> C["ImageNet normalization → encoder"]
    B --> D["Largest bright field → fill holes"]
    C --> E["Masked mean pooling"]
    D --> E
    E --> F["512 → LayerNorm → GELU → 256 → L2"]
    F --> G["Linear head × 8"]
    E --> H["Frozen features → fit center → L2"]
    H --> I["Linear probe"]
```

The crop uses gray intensity above 10 and a 2% margin. The field uses max RGB above 5.1 and four-connectivity. Adaptive average pooling retains feature cells with at least half field coverage, falling back to the full map if no cells qualify. EfficientNet-B0 yields 1,280 features and ConvNeXt-Tiny 768.

```mermaid
flowchart LR
    A["V17-AUG · grades 0–4"] --> B["Softmax sum over 2–4"]
    C["V18 · groups 0/1, 2, 3, 4"] --> D["Softmax sum over last three"]
    E["V19-A · DR2+"] --> F["Sigmoid"]
    G["V19-B · DR1+, DR2+, DR3+"] --> H["Middle sigmoid"]
    I["Matched probe · four groups"] --> D
```

All principal runs fine-tuned ImageNet features for 3,400 updates of 20 eyes, one per patient per update. Grade-specific shuffled pools cycled with seed + 3. Counts per grade were 6/4/5/3/2 except V17-BAL (4 each). BF16 forwards used groups of five, with FP32 loss. Fused AdamW used encoder/head rates 0.00015/0.0004, weight decay 0.0001, clipping at norm 8 and 120 warmup updates. Cosine decay toward 15% used a 10,000-update horizon. Only the terminal weights count.

V11.1 and V15 used per-image brightness gains of 0.94–1.06. V17 onward used horizontal flips, affine proposals (±10°, ±4% normalized offsets, scale 0.95–1.05) retaining at least 98% of the field, brightness/contrast changes and channel gains. [Transform](../../src/representation_learning/augmentation.py) · [Recipe](../../configs/representation_learning/recipe.json)

## What the comparisons established

**Representation loss, V11.1.** On a separate, previously observed 4,400-eye cohort, historical calibrated neural readouts averaged 0.8481 any-DR AUC for five-grade cross-entropy (CE) and 0.8558 for CE plus supervised contrastive loss (weight 0.15, temperature 0.1, all 20 embeddings). The paired mean change was +0.0077 [0.0018, 0.0139]. Early AUC changed from 0.6755 to 0.6775, Δ +0.0020 [−0.0144, 0.0178]. The archived aggregate comparison is historical context only.

**Backbone, V15.** Both studies used seeds 11042, 11099 and 11137. On development selection the V15 native descriptor probe used balanced five-grade logistic regression plus a separate standardized DR0/1 classifier. Mean early AUC was 0.6658 for B0 and 0.6938 for Tiny. Tiny minus B0 ranged from −0.0011 to +0.0433 by seed, with mean +0.0281 [−0.0107, +0.0683]. Tiny used 28,345,957 parameters and 23.27 GMAC per eye versus 4,797,057 and 2.01 GMAC for B0. [Per-seed results](../../results/representation_learning/backbones.csv)

**Augmentation and class merging.** All rows below share seed 11042 and 2,090 selection eyes. The matched four-group probe centers on the fitting mean, L2 normalizes and fits balanced multinomial logistic regression (C = 1, 500 iterations maximum). It bypasses the neural projection and adds 5,124 coefficients and intercepts plus the center to B0's 4,007,548 encoder parameters.

| Training | Direct parameters | Direct AUC | Probe AUC | Probe macro F1 | Probe specificity at ≥95% recall |
|---|---:|---:|---:|---:|---:|
| V15 B0 · CE | 4,797,057 | .9127 | .9317 | .5735 | .6125 |
| V17-AUG · stronger augmentation | 4,797,057 | .9260 | .9465 | .5840 | .6908 |
| V17-BAL · equal quotas | 4,797,057 | .9196 | .9398 | .5777 | .6469 |
| V18 · merged CE | 4,796,800 | .9270 | .9336 | .5986 | .6065 |
| V19-A · binary | 4,796,029 | .9191 | .9379 | .5933 | .6243 |
| V19-B · multi-task | 4,796,543 | .9379 | .9478 | .5823 | .6599 |

AUG improved probe AUC over V15 by 0.0148 [0.0040, 0.0263]. Equal sampling produced no clear further gain. Merging grades during training gave the highest observed four-group macro F1, with uncertain improvement over AUG (+0.0146 [−0.0294, 0.0584]) and lower probe AUC (−0.0129 [−0.0219, −0.0046]).

**Supervision, V19.** The binary arms use unweighted BCE with logits averaged over eyes and tasks. Both initialize DR2+ from row 2 of the same seeded five-row head. V19-B also uses rows 1 and 3. The primary contrast is direct V19-B minus V19-A. Against the matched V17-AUG five-class control, V19-B gained 0.01187 direct AUC [−0.0008, 0.0256] and 0.00135 probe AUC [−0.0067, 0.0093]. Retain AUG as the reference.

![Paired differences in referable DR ROC-AUC](differences.svg)

The final comparison used 2,000 paired multinomial resamples of 1,045 patients (RNG 18121). Each sampled patient contributes both eyes. We used the 2.5th and 97.5th percentiles of within-draw differences. The high-recall analysis selected the highest score reaching 95% sensitivity separately within each draw, moving ties together. All point estimates at that rule capture 385/405 positive eyes. These operating points use selection labels. Secondary comparisons have no multiplicity correction.

![ROC and precision–recall curves for direct and probe readouts](ranking.svg)

Curves use 51 rounded aggregate coordinates per series. ROC-AUC and average precision (AP) use the original continuous scores. Dotted lines show chance ROC and positive prevalence.

![Binary confusion matrices for the principal arms](confusion.svg)

At 0.50, direct V19-B reduced false positives by 42 versus AUG but missed nine more positives. All nine additional net misses were DR2. Of 101 misses, 98 were DR2. Independent sigmoid scores broke severity ordering on 277 eyes. The DR3+ output detected only 32/96 advanced eyes. Binary success can obscure grading errors. [Grade-specific failures](../../results/representation_learning/by_grade.csv) · [Probe grading matrices](../../results/representation_learning/probe_grade_matrices.csv) · [Auxiliary tasks](../../results/representation_learning/multitask.csv)

**Compute and limitations.** V19-A selection AUC peaked at update 1,000 among four checks and then declined. V19-B plateaued after 1,800. Training-time checks and terminal FP32 inference can differ slightly. RTX 5070 training took 1,660 s for AUG and 478/474 s for A/B. V19 used a shared decoded input cache (298 s separately), confounding speed comparisons. Median single-eye GPU network/JPEG-to-output times were 6.95/96.76 ms for AUG and 6.20/95.60 ms for B. [Training checks](../../results/representation_learning/training_checks.csv) · [Efficiency](../../results/representation_learning/efficiency.csv)

The intervals condition on fixed networks and probes. They omit seed uncertainty, selection reuse and domain shift. The grade quotas give 50% DR2+ during fitting versus 19.38% on selection. A 0.50 decision is descriptive. Independent validation and replication would be needed before generalizing.

### References

- Tan & Le, [EfficientNet](https://proceedings.mlr.press/v97/tan19a.html), ICML 2019.
- Khosla et al., [Supervised Contrastive Learning](https://arxiv.org/abs/2004.11362), NeurIPS 2020.
- Liu et al., [A ConvNet for the 2020s](https://arxiv.org/abs/2201.03545), CVPR 2022.
- [EyePACS diabetic retinopathy detection competition](https://www.kaggle.com/competitions/diabetic-retinopathy-detection).
