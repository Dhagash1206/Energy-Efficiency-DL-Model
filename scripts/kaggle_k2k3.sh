#!/usr/bin/env bash
# Kaggle T4, second job (Day 1): K3 exactness replay -> Phase 0 freeze -> K2 held-out main
# -> M3 FP32 price of exactness -> analyses.
#
# Setup in the Kaggle notebook:
#   * Accelerator: GPU T4 x2, Internet: On, Secret HF_TOKEN (as for kaggle_t4.sh)
#   * Input: the private dataset with kaggle_code.zip. The zip already contains the
#     first T4 job's results in hardware_aware_selective_feedback/results/review/t4/
#     (p4_sweep.json, micro.json, micro_raw.json, ...).
# Notebook cell:
#   !find /kaggle/input -name kaggle_k2k3.sh -exec bash {} \;
# or, without a dataset (code from GitHub):
#   !git clone -q -b review_fixes https://github.com/Dhagash1206/Energy-Efficiency-DL-Model.git /kaggle/working/repo
#      && CODE_DIR=/kaggle/working/repo bash /kaggle/working/repo/scripts/kaggle_k2k3.sh
# Then "Save Version > Save & Run All (Commit)".
#
# Order matters (analysis_plan.md section 3): the T4 baseline is frozen from the
# DEVELOPMENT sweep under the primary rule (margin-explained) before `main` sees
# any held-out prompt.

set -u
# Job switch: the notebook cell always calls this script; scripts/KAGGLE_JOB names the job
# to run instead ("explore" -> kaggle_explore.sh), so the notebook never needs editing.
HERE="$(cd "$(dirname "$0")" && pwd)"
JOB="$( [ -f "$HERE/KAGGLE_JOB" ] && tr -d '[:space:]' < "$HERE/KAGGLE_JOB" )"
if [ -n "$JOB" ] && [ -f "$HERE/kaggle_$JOB.sh" ]; then
  exec bash "$HERE/kaggle_$JOB.sh"
fi
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0
WORK=/kaggle/working/repo
OUT=hardware_aware_selective_feedback/results/review/t4
TOKENS=${TOKENS:-256}
MAIN_REPEATS=${MAIN_REPEATS:-2}
LOG=/kaggle/working/k2k3_log.txt
STATUS=/kaggle/working/k2k3_status.txt
: > "$STATUS"

stage() {  # stage NAME command...
  local name=$1; shift
  echo "=== [$(date +%H:%M:%S)] $name" | tee -a "$LOG"
  local start=$SECONDS
  if "$@" >>"$LOG" 2>&1; then
    echo "$name OK $((SECONDS - start))s" | tee -a "$STATUS"
  else
    echo "$name FAILED $((SECONDS - start))s (see k2k3_log.txt)" | tee -a "$STATUS"
    tail -n 30 "$LOG"
  fi
}

# ---- code ---------------------------------------------------------------------
ZIP="$(find /kaggle/input -name kaggle_code.zip 2>/dev/null | head -1)"
if [ -n "${CODE_DIR:-}" ]; then
  WORK="$CODE_DIR"   # e.g. a fresh `git clone -b review_fixes` (results/review/t4 is committed)
elif [ -n "$ZIP" ]; then
  rm -rf "$WORK" && mkdir -p "$WORK"
  unzip -q "$ZIP" -d "$WORK"
else
  SRC="$(dirname "$(find /kaggle/input -name pyproject.toml | head -1)")"
  rm -rf "$WORK" && mkdir -p "$WORK"
  cp -r "$SRC"/. "$WORK"/   # Kaggle auto-extracted the zip
fi
cd "$WORK"
[ -d hardware_aware_selective_feedback ] || cd "$(dirname "$(find "$WORK" -maxdepth 3 -name pyproject.toml | head -1)")"
echo "code at $(pwd), commit $(cat COMMIT 2>/dev/null || git rev-parse HEAD)" | tee -a "$LOG"
[ -f "$OUT/p4_sweep.json" ] || { echo "missing $OUT/p4_sweep.json in the zip" | tee -a "$STATUS"; exit 1; }

# ---- environment ----------------------------------------------------------------
stage pip pip install -q "transformers==4.50.0" "huggingface-hub>=0.26,<1.0" nvidia-ml-py \
  sentencepiece accelerate matplotlib
stage hf_login python - <<'EOF'
from kaggle_secrets import UserSecretsClient
from huggingface_hub import login
login(token=UserSecretsClient().get_secret("HF_TOKEN"), add_to_git_credential=False)
print("HF login ok")
EOF
nvidia-smi | tee -a "$LOG"
stage datasets python -c "from hardware_aware_selective_feedback.run import source_file; source_file('gsm8k','train'); source_file('gsm8k','test'); source_file('humaneval'); print('datasets cached')"
stage model_download python -c "from hardware_aware_selective_feedback.run import load_model; m,t,r=load_model('cuda','fp16'); print('model ok', r)"

PY="python -m hardware_aware_selective_feedback"
COMMON="--device cuda --precision fp16 --tokens $TOKENS --task-stops --min-measure-seconds 1.0"

# ---- Deviation D1 (analysis_plan.md section 10): the first sweep's exactness flags
#      came from the old stop-boundary code. Keep those files for the record and
#      redo the development sweep and the micro calibration with the corrected code. --
OLD=$OUT/run1_old_stop_boundary
if [ ! -d "$OLD" ]; then
  mkdir -p "$OLD"
  for f in p4_sweep frozen_fixed_baseline micro micro_raw phase0_t4_prelim headroom_run headroom_dev headroom_heldout; do
    mv "$OUT/$f".* "$OLD"/ 2>/dev/null
  done
fi
stage sweep $PY.baseline_selection --split-config configs/review_heldout.json $COMMON --repeats 2 \
  --output-frozen $OUT/frozen_fixed_baseline.json --output-report $OUT/p4_sweep.json
stage micro $PY.micro_calibrate --split-config configs/review_heldout.json --prompts 6 $COMMON \
  --output $OUT/micro.json
stage micro_score $PY.micro_calibrate --score $OUT/micro_raw.json --against $OUT/p4_sweep.json \
  --output $OUT/micro_score.json
[ -f "$OUT/p4_sweep.json" ] || { echo "sweep failed; stopping" | tee -a "$STATUS"; exit 1; }

# ---- K3: replay every exactness failure of the development sweep (FP16 vs FP32) ----
stage margins $PY.exactness_margins --sweep $OUT/p4_sweep.json --output $OUT/margins.json

# ---- Phase 0: freeze the baseline under the primary rule, from development data only --
stage phase0 $PY.phase0 --sweep $OUT/p4_sweep.json --micro $OUT/micro_raw.json --margins $OUT/margins.json \
  --rule margin --write-frozen $OUT/frozen_primary.json --title "Phase 0: Tesla T4 sweep" \
  --output $OUT/phase0.json
stage decision $PY.decide --micro $OUT/micro_raw.json --margins $OUT/margins.json \
  --device-label "Tesla T4" --output $OUT/decision.json
[ -f $OUT/frozen_primary.json ] && cat $OUT/frozen_primary.json | tee -a "$LOG"

# ---- K2: held-out main with the frozen baseline (review points 1, 2, 5, 6) ------
stage main $PY.run --split-config configs/review_heldout.json $COMMON --repeats $MAIN_REPEATS --task-quality \
  --idle-seconds 2 --idle-samples 5 --cooldown-seconds 3 --observer-pairs 8 \
  --include-del --controller-study --published-baselines --frozen-baseline $OUT/frozen_primary.json \
  --output $OUT/p5_live.json

# ---- M3: price of exactness. Same configs in FP32: ordinary, the frozen config and
#      every config that mismatched in FP16. -----------------------------------------
FP32_CONFIGS="$(python - <<EOF
import json
configs = {"d0_k0"}
try:
    configs |= {p["config"] for p in json.load(open("$OUT/margins.json"))["pairs"]}
except Exception:
    pass
try:
    a = json.load(open("$OUT/frozen_primary.json"))["chosen_fixed_action"]
    configs.add(f"d{a['depth']}_k{a['draft_length']}")
except Exception:
    pass
print(" ".join(sorted(configs)))
EOF
)"
echo "FP32 configs: $FP32_CONFIGS" | tee -a "$LOG"
stage sweep_fp32 $PY.baseline_selection --split-config configs/review_heldout.json \
  --device cuda --precision fp32 --tokens $TOKENS --task-stops --min-measure-seconds 1.0 --repeats 2 \
  --configs $FP32_CONFIGS --output-frozen $OUT/fp32_frozen.json --output-report $OUT/p4_sweep_fp32.json
stage phase0_fp32 $PY.phase0 --sweep $OUT/p4_sweep_fp32.json --title "Phase 0: Tesla T4 FP32" \
  --output $OUT/phase0_fp32.json

# ---- analyses (CPU) -------------------------------------------------------------------
stage p6 $PY.controller_study --experiment-file $OUT/p5_live.json --output $OUT/p6_controller.json
stage p7 $PY.paired_analysis --report $OUT/p5_live.json --output $OUT/p7_paired.json
stage stats $PY.review_analysis $OUT/p5_live.json --output $OUT/review_stats.json
stage energy_model $PY.energy_model $OUT/p4_sweep.json --eval-report $OUT/p5_live.json \
  --output $OUT/energy_model_eval.json
stage headroom $PY.run --split-config configs/review_headroom.json $COMMON --repeats 2 --task-quality \
  --headroom-arms --frozen-baseline $OUT/frozen_primary.json --output $OUT/headroom_run.json
stage headroom_dev $PY.headroom $OUT/p4_sweep.json --output $OUT/headroom_dev.json
stage headroom_heldout $PY.headroom $OUT/headroom_run.json --output $OUT/headroom_heldout.json
MEASURED=$OUT/headroom_heldout.json; [ -f "$MEASURED" ] || MEASURED=$OUT/headroom_dev.json
stage theory $PY.headroom_theory $OUT/p4_sweep.json --measured $MEASURED --output $OUT/headroom_theory_k2.json
stage figures $PY.journal_figures $OUT

# ---- collect --------------------------------------------------------------------------
rm -rf /kaggle/working/results_t4_k2k3 && cp -r "$OUT" /kaggle/working/results_t4_k2k3
cp "$LOG" "$STATUS" /kaggle/working/results_t4_k2k3/ 2>/dev/null
nvidia-smi -q > /kaggle/working/results_t4_k2k3/nvidia_smi_q.txt 2>&1
(cd /kaggle/working && zip -qr results_t4_k2k3.zip results_t4_k2k3)
echo "==== stage summary"; cat "$STATUS"
