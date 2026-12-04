# ICMCIS 2027 — post-training paper audit

Additive extension for `siljakluge/intrusion-multiplicity-benchmark`. It never trains a model or changes an input run. All outputs live under a separate report directory. It supports the **new** benchmark's official-split NSL-KDD and UNSW-NB15 runs, not the historical `nslkdd_multiplicity_seed*` format.

## What the scripts do

| Stage | Outputs | Device |
|---|---|---|
| `core` | Six validation tolerances; accuracy, macro-F1, balanced accuracy and FPR-constrained attack-recall selection; predictive ambiguity, class-specific unanimous error rates, attack categories, voting policies, calibration, exact logit-margin inference, matched-review-budget comparison; cross-origin persistence | CPU or CUDA; CUDA recommended when available |
| `raw` | Raw-file SHA256, source identity and label linkage, exact parsed-feature row hash duplicate screening within/across splits, conflicting labels, error rates on training-feature matches vs unmatched test rows | CPU |
| `shap` | Six correctness groups, common cross-origin persistent misses/false alarms and separate uniform sample; shared background per origin; attack-logit and logit-margin DeepSHAP, additivity audit, L1-normalized variance, sign instability, top-20 agreement, rank associations and partial rank association controlling for margin | CUDA recommended; CPU supported |
| `aggregate` | Origin-level and cross-origin CSVs; exact ordered identity checks | CPU |
| `all` | All stages, with core and raw for all origins before persistent SHAP sampling | CUDA recommended |

## 1. Copy the extension to the repository

Extract the archive into the repository root, not into a new nested project. It contains only `scripts/paper_audit.py`, `scripts/run_paper_audit.sh`, `scripts/package_paper_reports.py`, `tests/test_paper_audit.py` and this README (`PAPER_AUDIT_README.md`). It does not replace repository files. Review changes with `git status --short`.

On the KI.Server, enter the existing training environment (use the same Python executable that created the runs). For a `.venv`:

```bash
cd /path/to/intrusion-multiplicity-benchmark
source .venv/bin/activate
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import torch, shap, pandas, numpy, scipy, sklearn; from idsmultiplicity.training import load_model; print(torch.__version__, shap.__version__); print("CUDA:", torch.cuda.is_available())'
nvidia-smi
find runs -name metrics.csv | sort
python -m pytest -q tests/test_paper_audit.py  # optional; pytest required only for this check
```

If CUDA is not available, do not reinstall PyTorch blindly. Use the same environment used for the completed GPU training, or run the core stage on CPU. No additional dependencies beyond the repository's existing dependencies are required for analysis. CUDA is not needed for raw overlap checks or aggregation.

Required per-origin input artifacts: `metrics.csv` (63 models), `predictions/*.npz`, `models/*.pt`, `prepared_data.npz`, `metadata_{train,val,test}.csv`, `feature_names.csv`, `config.resolved.json`, `split_manifest.json`; `environment.json` is recorded if present. Raw source files are required only for the raw stage. The script validates label ordering, prediction accuracy and checkpoint re-inference parity. It does not use a joblib preprocessor or modify trained artifacts.

## 2. Run a small pilot before the full sweep

From the repository root, on the KI.Server:

```bash
python -u scripts/paper_audit.py \
  --run-root runs/unsw_nb15_gpu \
  --out-dir reports/paper_audit_smoke/unsw_nb15 \
  --origins 1 --stage all --device cuda --threads 4 \
  --shap-per-group 8 --persistent-per-group 8 --uniform-samples 8 --background 16
```

The pilot is only a software check. Its one-origin persistence and reduced SHAP sample must not be used as paper results. If the primary set is a singleton, SHAP multiplicity is undefined and the stage is skipped. Use a separate output directory for the full run.

## 3. Full analyses

Run in `tmux` so the shell survives a disconnected laptop. Use only a GPU you are permitted to use; don't stop other users' jobs. Start with UNSW if the new NSL-KDD training is still running.

```bash
mkdir -p logs
tmux new -s icmcis_audit
```

Inside the session, with the environment activated:

```bash
set -o pipefail
bash scripts/run_paper_audit.sh unsw all 2>&1 | tee logs/paper_audit_unsw.log
# Once the new NSL-KDD runs exist:
bash scripts/run_paper_audit.sh nsl all 2>&1 | tee logs/paper_audit_nsl.log
```

Or, if both datasets are ready:

```bash
bash scripts/run_paper_audit.sh both all 2>&1 | tee logs/paper_audit_both.log
```

Detach with `Ctrl+B`, then `D`. Reattach with `tmux attach -t icmcis_audit`. Use `nvidia-smi` to monitor the GPU and `tail -f logs/paper_audit_unsw.log` to follow the log (`Ctrl+C` exits tail only). If a dataset exists in both standard and GPU directories, the wrapper refuses to guess. Specify the exact matching run:

```bash
UNSW_ROOT=runs/unsw_nb15_gpu NSL_ROOT=runs/nsl_kdd_gpu \
  bash scripts/run_paper_audit.sh both all
```

The default NSL-KDD config may instead write `runs/nsl_kdd`; inspect `find runs -name metrics.csv` and select the new, matched pipeline, not the legacy runs. If the raw data were moved from the manifest location, invoke `paper_audit.py --stage raw --raw-root /actual/path/to/dataset` with the corresponding run root and report directory, then run `--stage aggregate`.

### Staged workflow / resume

```bash
# Complete core (all 10 origins) and raw checks independently:
bash scripts/run_paper_audit.sh unsw core
bash scripts/run_paper_audit.sh unsw raw
# SHAP uses all ten existing core results, then regenerates aggregates:
bash scripts/run_paper_audit.sh unsw shap
```

If the GPU is busy, the first two commands can use `DEVICE=cpu`; GPU is not needed for the raw stage. For prediction-only work without access to checkpoints, call the Python script with `--stage core --predictions-only` in a **different output directory** (accuracy/F1 selection and saved probabilities only; no balanced accuracy, recall selection or exact margins).

The full default SHAP sample has up to 128 observations per correctness group, another 128 uniform observations, and 128 of each persistent failure type (deduplicated across sample sets). If computational resources are tight, predeclare smaller counts and run **both datasets with the same counts** in a fresh report root:

```bash
REPORT_ROOT=reports/paper_audit_64 SHAP_PER_GROUP=64 PERSISTENT_PER_GROUP=64 \
  bash scripts/run_paper_audit.sh both all
```

SHAP caches per-model values in `shap_targeted/cache/`; re-running the same `shap` stage with the same arguments resumes completed models. The cache manifest hashes the input data and model checkpoints and records exact sample/background indices. Different settings, devices or checkpoints require a fresh report directory or moving the old SHAP directory. Do not ignore a failed additivity or prediction parity check; save the log. Core reruns are safe for the input runs but recalculate their reports. Do not combine incompatible report settings in one directory.

## 4. Share the results

After both full analyses are complete, run:

```bash
python scripts/package_paper_reports.py
```

The archive is `reports/icmcis2027_paper_reports.zip`. Review it before uploading to the Drive folder `Agents / Results Model Multiplicity Intrusion detection`. It includes aggregate CSVs and run provenance, not checkpoints, source datasets, prepared arrays, individual prediction arrays, per-observation CSVs or SHAP caches. The SHAP manifest includes sampled row indices, not raw records. Confirm dataset/institutional permission before sharing. The script prints which origins have SHAP/raw outputs, so an incomplete analysis remains visible. To send UNSW first, use `--datasets unsw_nb15 --output reports/icmcis2027_unsw_reports.zip`.

If the default report root is changed, use `--root reports/paper_audit_64` (or the chosen root) when packaging.

## Analysis choices and limitations

- Primary set: within 0.001 absolute validation accuracy of the best model per origin. Sensitivity tolerances: 0.0005, 0.001, 0.0025, 0.005, 0.010 and 0.015. Alternative metrics use the same numerical tolerance in their own units, not an assertion that sets have equal size. FPR constraints of 5% and 10% are sensitivity settings, not military requirements. Infeasible validation constraints are reported without a test-informed fallback.
- Voting preserves unanimity; exact majority ties are explicitly assigned to alert, and their count is reported. The source repository uses `-1` for an abstaining tie, so do not equate this script's majority result with the original `majority_pred` column without reconciling the definition. Pairwise disagreement is undefined for singleton sets. Consensus error bounds are invariant to the majority tie rule.
- Calibration uses Brier score, clipped-probability log loss and 15 equal-width attack-probability bins. No calibration model is fitted to test labels. The review comparison is a retrospective **oracle upper bound**, not an operationally achievable guarantee.
- Selection metrics for accuracy and macro-F1 come from saved validation metrics; balanced accuracy and attack recall/FPR are recomputed by validation inference only. Exact logit margins come from checkpoint inference. Saved test predictions are used for voting. Numerical parity is checked against saved predictions/metrics; default tolerance 0.001 means 0.1 percentage points. Inspect mismatch logs; this is not bit-for-bit equivalence.
- SHAP output is the attack logit and the difference between the two logit attributions. L1-normalized explanations control attribution scale but change the estimand; report both. Sign instability uses positive vs non-positive sign, matching the original implementation. Additivity is verified against the model logits and background mean, maximum absolute residual 0.01 by default. SHAP is exploratory on stratified samples; use the separate uniform sample for representative descriptive estimates. Partial rank associations are not causal evidence. Raw SHAP variances cannot be compared directly across feature spaces.
- Duplicate screening hashes parsed raw predictor rows, excluding target, subtype and identifiers. Hash equality is not proof of duplicate capture sessions, and repeated vectors may be legitimate. Data provenance hashes are computed now, not claimed as training-time hashes. Full capture/group leakage and causal validity still require independent source review.
- Origin statistics are descriptive on a common held-out sample. Pairwise model comparisons share models and records; do not treat them as independent observations. Persistence is computed only after exact ordered source identity, label and subtype equality checks. No p-values are inferred from dependent model pairs.
- Tested locally with four mathematical unit tests and a two-origin synthetic end-to-end CPU fixture using the repository's inspected MLP/checkpoint interface (four models per origin). The actual saved checkpoints, original datasets and CUDA environment were not available to execute locally. The KI.Server pilot is the real-data compatibility check.
