# Reproducing the representation study

Start at the repository root. [Study design and evidence](README.md) · [Results](table.md) · [Model digests](../../configs/representation_learning/checksums.json)

## Public review

Use an isolated environment. The [research requirements](../../configs/representation_learning/requirements.txt) target CPython 3.11 x64 on Windows with CUDA 12.8 wheels. They pin scikit-learn 1.9.0 for the final probes. The main project has its own environment. CPU inference works without a GPU. For other platforms install matching torch 2.11.0 and torchvision 0.26.0 wheels for your platform and use the remaining requirements. Numerical parity on other builds is unverified.

```powershell
py -3.11 -m venv .venv
$p = ".\.venv\Scripts\python.exe"
& $p -m pip install -r configs/representation_learning/requirements.txt
& $p -m pip check
& $p -m unittest discover -s tests/representation_learning -v
& $p -m scripts.representation_learning.report
& $p -m scripts.representation_learning.run --help
```

Open `generated/representation_learning/table.md` and the three SVGs. They regenerate from [aggregate metrics](../../results/representation_learning/metrics.csv), [curve coordinates](../../results/representation_learning/curves.csv) and [paired intervals](../../results/representation_learning/paired_intervals.csv). In the curve file, x is false positive rate for TPR and recall for precision. The interval file uses right minus left. Aggregate evidence cannot reconstruct eye-level scores, thresholds or resamples.

## Controlled access

For supervisor review, first use the public figures and offline tests. If permissions for the dataset, initialization and trained derivatives permit access, the custodian can provision a university-managed workspace for named reviewers with time-limited, logged, read-only access. Stage only the approved V17-AUG and V19-B model and probe pairs. Keep original training contracts with machine metadata inside the controlled environment. Review exports separately. A private backup grants no redistribution rights. No public checkpoint download, roster or image access is provided.

Use local, trusted files. Keep them and all outputs outside the checkout. The six registered B0 models use SHA-256 before deserialization, restricted tensor loading, strict state keys and probe shape/class checks. A newly generated model or probe requires its trusted digest via `--sha` or `--probe-sha`. Verify digests independently of the files. A matching digest does not establish authorization.

## Single and batch prediction

Set `DR_ASSETS` to an authorized directory containing a subdirectory per model, each with `selected.pt` and optionally `probe.npz`. Set `DR_SAMPLE` and `DR_SECOND` to authorized JPEG paths. The executable never downloads weights or enumerates image directories.

```powershell
$run = "scripts.representation_learning.run"
$b = Join-Path $env:DR_ASSETS "V19-B"
$a = Join-Path $env:DR_ASSETS "V17-AUG"
Get-FileHash "$b/selected.pt","$b/probe.npz" -Algorithm SHA256
& $p -m $run predict --model V19-B --weights "$b/selected.pt" --probe "$b/probe.npz" $env:DR_SAMPLE
& $p -m $run predict --model V17-AUG --weights "$a/selected.pt" --probe "$a/probe.npz" $env:DR_SAMPLE $env:DR_SECOND
```

Each JSON line corresponds to one input in order. Keep this output private. Direct vectors are grades 0–4 for five-class models, [0/1, 2, 3, 4] for V18, [2+] for V19-A and independent [1+, 2+, 3+] for V19-B. The matched probe returns [0/1, 2, 3, 4]. Its DR2+ score sums the last three entries. Omitting the probe runs the neural path alone. The optional `--device cuda` selects FP32 GPU inference.

## Authorized development data

Set `DR_ROSTERS` to a directory with only authorized `fit.csv` and `selection.csv` manifests. Each needs image (numeric patient prefix plus underscore and left or right, without extension), patient_id (string matching the prefix), level (integer 0–4) and split (train). Set `DR_IMAGES` to the root containing the corresponding original JPEGs named by image plus `.jpeg`. Supply two different eyes per patient, disjoint patient sets, five grades in each role, and enough distinct fitting patients for the quotas. Keep row order. No mixed split or held-out files are needed.

For historical replay add `--historical` to require both original file hashes before processing. Without it, using a separately approved development cohort measures a different population. For locally trained weights, record the digest printed on completion and pass it with every subsequent call.

```powershell
$data = @("--rosters", $env:DR_ROSTERS, "--images", $env:DR_IMAGES)
& $p -m $run evaluate @data --model V19-B --weights "$b/selected.pt" --probe "$b/probe.npz" --against V17-AUG --against-weights "$a/selected.pt" --against-probe "$a/probe.npz"
```

This reports selection metrics, true-row confusion matrices and paired DR2+ intervals (current minus reference). For the primary contrast substitute V19-A as the reference and use its own assets. Omit both probes for direct-only evaluation. Use `--against-sha` and `--against-probe-sha` for newly generated reference files.

### Fitting recipes for future authorized use

These commands perform fitting. They are separate from verification. Set `DR_OUTPUT` to a controlled existing directory with unused output names and `DR_INIT` to the authorized torchvision ImageNet state dictionary for the selected encoder. Initialization digests are in the [recipe](../../configs/representation_learning/recipe.json). No optimizer resume, historical calibration or reserve evaluation is included.

```powershell
& $p -m $run fit-probe @data --model V19-B --weights "$b/selected.pt" --output "$env:DR_OUTPUT/new-probe.npz"
& $p -m $run train @data --model V19-B --seed 11042 --initialization $env:DR_INIT --output "$env:DR_OUTPUT/new-model.pt"
```

The fit command centers and fits only on fitting eyes. Use `--five` for the V15 native five-grade probe and the separate standardized DR0/1 classifier (C = 0.1). The default four-group protocol matches the final table. Choose V11.1-CE, V11.1-SupCon, V15 or V15-Tiny at any of the three documented seeds. V17-AUG, V17-BAL, V18, V19-A and V19-B use 11042. Training requires CUDA BF16, streams JPEGs and writes only the terminal state. Historical caching, diagnostic checks and timing infrastructure are omitted. Bitwise retraining is unverified.

## Integration evidence

- Strict loading of six B0 checkpoints and matching probes passed in an isolated 3.11 environment. Three synthetic JPEGs gave zero maximum CPU difference for matched preprocessing, descriptors, projections, logits and both DR2+ probabilities against the archived implementation.
- Standalone single-image commands matched the archived CLI for AUG and B. Floating-point kernels can vary with batch shape and device. On the synthetic batch the largest observed GPU versus CPU differences for those two models were 1.31 × 10⁻⁵ direct and 7.46 × 10⁻⁷ probe (upper bounds rounded up).
- Recomputing from authorized saved selection scores verified 12 rows and 210 paired binary intervals at absolute tolerance 10⁻¹² before publication rounding. This checks analysis code independently of full-image replay. The remaining grading intervals are archived aggregates.
- Six new offline tests and seven existing synthetic team tests passed. No new training or protected-data evaluation was performed. V11.1's historical postprocessing and cohort are outside this reproduction path.
