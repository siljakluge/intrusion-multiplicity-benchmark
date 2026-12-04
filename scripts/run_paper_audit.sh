#!/usr/bin/env bash
# Run from the intrusion-multiplicity-benchmark repository root.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash scripts/run_paper_audit.sh {unsw|nsl|both} [core|raw|shap|aggregate|all]
Environment variables (optional):
  PYTHON=python                Existing training environment interpreter
  DEVICE=cuda                  cuda, cpu, auto
  THREADS=4                    Torch CPU thread cap
  REPORT_ROOT=reports/paper_audit_2027
  UNSW_ROOT=runs/unsw_nb15_gpu  Override if needed
  NSL_ROOT=runs/nsl_kdd         Override if needed
  SHAP_PER_GROUP=128            Six failure/correctness categories
  PERSISTENT_PER_GROUP=128     Common persistent misses and false alarms
  UNIFORM_SAMPLES=128           Separate uniform explanation sample
  BACKGROUND=64                Shared background per origin
Use the same SHAP settings for both datasets. A new report directory is required
if you change the SHAP settings after the first SHAP run.
EOF
}

[[ $# -ge 1 && $# -le 2 ]] || { usage; exit 2; }
which_dataset="$1"; stage="${2:-all}"
case "$which_dataset" in unsw|nsl|both) ;; *) usage; exit 2;; esac
case "$stage" in core|raw|shap|aggregate|all) ;; *) usage; exit 2;; esac
[[ -f src/idsmultiplicity/training.py && -f scripts/paper_audit.py ]] || { echo 'Run from the benchmark repository root.' >&2; exit 2; }
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python_bin="${PYTHON:-python}"
report_root="${REPORT_ROOT:-reports/paper_audit_2027}"

# Refuse ambiguous directories rather than silently selecting the wrong run.
resolve_root() {
  local override="$1"; shift
  if [[ -n "$override" ]]; then printf '%s\n' "$override"; return; fi
  local matches=() candidate
  for candidate in "$@"; do
    if [[ -d "$candidate/origin_seed1" ]]; then matches+=("$candidate"); fi
  done
  if [[ ${#matches[@]} -ne 1 ]]; then
    echo "Expected exactly one run root from: $*. Set UNSW_ROOT or NSL_ROOT explicitly." >&2
    return 2
  fi
  printf '%s\n' "${matches[0]}"
}

run_one() {
  local dataset="$1" root="$2"
  printf '\n=== %s | %s | %s ===\n' "$dataset" "$stage" "$root"
  if [[ "$stage" != 'aggregate' ]]; then
    for origin in {1..10}; do
      for f in metrics.csv prepared_data.npz metadata_test.csv split_manifest.json; do
        [[ -s "$root/origin_seed$origin/$f" ]] || { echo "Missing $root/origin_seed$origin/$f" >&2; exit 2; }
      done
    done
  fi
  "$python_bin" -u scripts/paper_audit.py \
    --run-root "$root" --out-dir "$report_root/$dataset" \
    --stage "$stage" --device "${DEVICE:-cuda}" --threads "${THREADS:-4}" \
    --shap-per-group "${SHAP_PER_GROUP:-128}" \
    --persistent-per-group "${PERSISTENT_PER_GROUP:-128}" \
    --uniform-samples "${UNIFORM_SAMPLES:-128}" --background "${BACKGROUND:-64}"
}

if [[ "$which_dataset" == unsw || "$which_dataset" == both ]]; then
  root=$(resolve_root "${UNSW_ROOT:-}" runs/unsw_nb15_gpu runs/unsw_nb15)
  run_one unsw_nb15 "$root"
fi
if [[ "$which_dataset" == nsl || "$which_dataset" == both ]]; then
  root=$(resolve_root "${NSL_ROOT:-}" runs/nsl_kdd_gpu runs/nsl_kdd)
  run_one nsl_kdd "$root"
fi
