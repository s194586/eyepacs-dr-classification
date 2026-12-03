# Reproduce the EyePACS V1–V4 research record

## Environment and dependencies

Work in a separate checkout and environment. The team `requirements.txt` is the base. The integration checks used Python 3.11.9, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, NumPy 2.4.6, scikit-learn 1.8.0 and filelock 3.29.0. The archive used scikit-learn 1.9.0 and filelock 3.29.1 for the later research. Match the archived environment and precision when reproducing exact historical numerical values. OpenCV, Matplotlib, Pillow and PyYAML are supplied by the team requirements. Frozen DINO uses Transformers and Safetensors, and exact DINOv2 replay requires the archived release, checkpoint revision and checksum. Requested gated weights require their own authorization.

From the repository root, an isolated Windows environment can use the team requirements and official PyTorch CUDA wheel index.

~~~powershell
py -3.11 -m venv .venv
$Python = Join-Path (Get-Location) '.venv\Scripts\python.exe'
& $Python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements.txt
& $Python -m pip check
& $Python -B -c "import torch, torchvision, numpy, sklearn, filelock, cv2, yaml, matplotlib; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
~~~

The locked UMAP plots used the following archived versions. This optional set can be installed in the isolated research environment. Keep the team requirement file and shared experiment environments intact.

~~~powershell
& $Python -m pip install umap-learn==0.5.12 pynndescent==0.8.0 numba==0.68.1 llvmlite==0.50.0
~~~

## Read-only checks with no dataset

The aggregate table is a precision-preserving selection from the verified consolidated research results. Weighted F1 on the locked all-eye rows is derived from the corresponding saved confusion counts. Other grading fields are blank where the anomaly-ranking protocol does not define them. Display the table and validate the CLI interfaces from the repository root.

~~~powershell
Import-Csv -LiteralPath 'docs\eyepacs_research_results.csv' | Format-Table model, roc_auc, average_precision, macro_f1, status
& $Python -B 'scripts\evaluate_frozen_v3.py' --help
& $Python -B 'scripts\render_restoration_validation.py' --help
& $Python -B 'scripts\run_retinal_restoration_comparison.py' --help
& $Python -B 'scripts\train_retinal_metric_final_locked.py' --help
& $Python -B 'scripts\evaluate_retinal_metric_final_locked.py' --help
& $Python -B -m unittest discover -s tests -p test_frozen_v3.py -v
& $Python -B -m unittest discover -s tests -p test_retinal_metric_final_locked.py -v
~~~

The full test suite also has checks that open archived checkpoints, real rosters and caches, and fixtures that invoke optimization. Keep these out of a source-only verification session. Historical commands in the detailed method notes describe their original experiment and require the appropriate archive and access scope. Historical relative links into `results/` refer to the private archive.

## Archived identities and fingerprints

| Input | Run identity | SHA-256 or protocol digest |
|---|---|---|
| V1 best, epoch 8 | `autoencoder/crop_resize/ae256_long_seed42/best_model.pt` | `8715cd318709e220d7422f67ccd03f2817a34c11885294c9651d9ae5515291e1` |
| V2 best, epoch 29 | `autoencoder_v2/full_512_seed42_01/best_model.pt` | `c8aa9595a1b59fa0caef3c7fb3ad3da21e066e5af6277df542e2adecd36d26fc` |
| V3 snapshot / frozen A source, epoch 28 | `retinal_restoration/restoration_perlin_noskip_w32_full_seed42/best_model_snapshot_20261130_231506.pt` | `5ba2f521aef65b83062f0e0f1385d1dd16ec3a52add843d75e086ca79eccb9f0` |
| Original labels source, recorded historical receipt | EyePACS original roster | `1dd6600d01dd0ff1e42ce840ffa501ae32b346745ff4c4f9296e62a2e9632f88` |
| Seed-42 patient partition | Original training / validation / held-out split | `b8d0d51b142696e2a802e7e01eb05970264504068037a5eb5c5a8f706f01f802` |
| V4 model and training settings file | `configs/retinal_metric_v3.json` | `7e30527fa551ddcb08a9da5ebe7c41c11304e403f84f20db5e5c0cc9537b1843` |
| V4 Long schedule file | `configs/retinal_metric_long.json` | `a30c2cc478a1cbe78b0b507b43f493d348cdee54bf8363f683cbd1fbf0c65dff` |
| V4 locked validation protocol | `v4_locked_20261202_124543_196`, 2,000 patient bootstrap draws | `19d8e6396b1fa92535e4396da85dba0b88d91339feff87d92d4f43a3c8d9e312` |

The V4 trained state files in `v4_locked_20261202_124543_196/arms/{C,D}/checkpoints/update_*/` have separate receipt hashes.

| Checkpoint | State SHA-256 |
|---|---|
| C1200 | `509d28e119f667354726cc66f0097d7e2a3c3836409a320a6978ed03ce074631` |
| D1200 | `e2c52ea9a3185697d66b78f7ac472fe596a867002f1a7e8a256d290ae8194bfc` |
| D6000 | `c6c8eada999b7bf1a1a09220e3982fff1fe58ba5732d049f4894e701bd4445d7` |
| C10000, exploratory | `88a1f6184ee9e4a2c790a083d985ed4f2a9d1ffaad54dd3e79b6ef98df6a954b` |

## Verify saved outcomes with the authorized archive

For authorized local access, supply `$ArchivedRepo` as the private, verified repository snapshot. These commands read the saved configuration, checkpoint hash and aggregate summary. They do not start a model or read image or prediction rows.

~~~powershell
$ArchivedRepo = (Resolve-Path -LiteralPath (Read-Host 'Path to the verified archived repository')).Path
Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $ArchivedRepo 'configs\retinal_metric_long.json')
Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $ArchivedRepo 'results\retinal_restoration\restoration_perlin_noskip_w32_full_seed42\best_model_snapshot_20261130_231506.pt')
$Locked = 'results\retinal_metric_locked\v4_locked_20261202_124543_196'
$Primary = Join-Path $ArchivedRepo (Join-Path $Locked 'validation\summary\primary_protocol_metrics.csv')
Import-Csv -LiteralPath $Primary |
  Where-Object { $_.cohort -eq 'all' -and $_.head -eq 'probe' -and $_.endpoint -eq 'dr0_vs_dr1_to_4' } |
  Format-Table arm, macro_f1, roc_auc, ap, balanced_accuracy, qwk
~~~

For exact archive-backed reproduction, match the V1/V2 frozen checkpoints, original V3 snapshot and V4 cache, readout and checkpoint receipts. The saved V4 Long recipe fixes the warm-up, 40-view batches and full schedule horizon before selecting C1200, D1200, D6000 and exploratory C10000. The final stages are `prepare → train → fit → score → summarize`. Training and readout fitting use the original training roster. Original validation scoring is a separate locked stage. A replay of `summarize` consumes saved validation predictions, embeddings and private fitted objects. Run it only in a fresh authorized private reconstruction of the named run with no existing `validation/summary`, since the command creates new tables, bootstrap intervals and figures. The saved summary above is sufficient for checking the previously reported results.

## Private cases and data scope

- The historical restoration-capacity diagnostic takes its ROI file through `--roi-config`. Its default is `configs/retinal_restoration_healthy_rois.json`. Supply the verified controlled copy from the archive and keep that file local. Resume checks bind its digest.
- The frozen V3 evaluator takes the curated original-validation case names from `--panel-protocol` using the private frozen investigation's saved `protocol.json` and its `real_panel_eyes` field. Supply the same selection to preflight and validation for a matched future replay. Without that option the real-case panels are omitted and the numerical methods remain available.
- `render_restoration_validation.py` accepts `--crop-manifest` pointing to the private archived `comparison_panels/manifest.json`, whose run name must match the saved validation bundle. This restores reviewed crop coordinates. The renderer otherwise uses automatic crops. Case panels, ROI inputs and any new case exports stay local.
- Keep the original seed-42 rosters and their hashes. A newer team cleaning manifest has a different scope. The project keeps full label/split/quality manifests with mixed scope controlled. Work on those original manifests, the historical V1 test or any independent held-out set requires its own access decision.
- Distinguish the fixed inner development evaluation, previously explored original validation and archived V1 test aggregate. Report which data fit the normalizers and classifiers. Report the retrospective EyeQ grouping as observational. Public or classroom use of retinal figures requires the applicable permission. [Kaggle competition rules](https://www.kaggle.com/competitions/diabetic-retinopathy-detection/rules)
