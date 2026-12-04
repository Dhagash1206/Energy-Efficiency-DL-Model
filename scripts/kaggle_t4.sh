#!/usr/bin/env bash
# Kaggle T4 job: second-hardware run of the full journal pipeline.
#
# Setup in the Kaggle notebook (one time):
#   * Accelerator: GPU T4 x2 (the job uses GPU 0), Internet: On
#   * Add-ons > Secrets: HF_TOKEN = a Hugging Face token whose account has been
#     granted access to facebook/layerskip-llama3.2-1B (and layerskip-llama2-7B for RUN_7B)
#   * Add the private dataset that contains this script and energy_code.zip
# Notebook cell (the whole notebook):
#   !find /kaggle/input -name kaggle_t4.sh -exec bash {} \;
# Then "Save Version > Save & Run All (Commit)" so it runs in the background (<= 12 h).
#
# Stages are independent: a failing stage is logged and the next one still runs.
# Results: /kaggle/working/results_t4/ (+ results_t4.zip) in the notebook output.

set -u
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
WORK=/kaggle/working/repo
OUT_REL=hardware_aware_selective_feedback/results/review/t4
TOKENS=${TOKENS:-256}
LOG=/kaggle/working/t4_log.txt
STATUS=/kaggle/working/t4_status.txt
: > "$STATUS"

stage() {  # stage NAME command...
  local name=$1; shift
  echo "=== [$(date +%H:%M:%S)] $name" | tee -a "$LOG"
  local start=$SECONDS
  if "$@" >>"$LOG" 2>&1; then
    echo "$name OK $((SECONDS - start))s" | tee -a "$STATUS"
  else
    echo "$name FAILED $((SECONDS - start))s (see t4_log.txt)" | tee -a "$STATUS"
    tail -n 30 "$LOG"
  fi
}

# ---- code -------------------------------------------------------------------
# CODE_DIR: an already prepared checkout (e.g. cloned vinanth_patch5 + applied patch).
if [ -n "${CODE_DIR:-}" ]; then
  WORK="$CODE_DIR"
elif true; then
rm -rf "$WORK" && mkdir -p "$WORK"
fi
if [ -n "${CODE_DIR:-}" ]; then
  :
elif [ -f "$HERE/energy_code.zip" ]; then
  unzip -q "$HERE/energy_code.zip" -d "$WORK"
else
  cp -r "$HERE"/. "$WORK"/   # Kaggle may have auto-extracted the zip
fi
cd "$WORK"
[ -d hardware_aware_selective_feedback ] || WORK="$(dirname "$(find "$WORK" -maxdepth 3 -name pyproject.toml | head -1)")"
cd "$WORK" || exit 1
mkdir -p "$OUT_REL"
echo "code at $WORK" | tee -a "$LOG"

# ---- environment ------------------------------------------------------------
stage pip pip install -q "transformers==4.50.0" "huggingface-hub>=0.26,<1.0" nvidia-ml-py \
  sentencepiece accelerate "bitsandbytes>=0.45" matplotlib
stage hf_login python - <<'EOF'
from kaggle_secrets import UserSecretsClient
from huggingface_hub import login
login(token=UserSecretsClient().get_secret("HF_TOKEN"), add_to_git_credential=False)
print("HF login ok")
EOF
nvidia-smi | tee -a "$LOG"
stage datasets python -c "from hardware_aware_selective_feedback.run import source_file; source_file('gsm8k','train'); source_file('gsm8k','test'); source_file('humaneval'); print('datasets cached')"
stage probe python -m hardware_aware_selective_feedback.measurement --device cuda --energy-source nvml
stage model_download python -c "from hardware_aware_selective_feedback.run import load_model; m,t,r=load_model('cuda','fp16'); print('model ok', r)"

PY="python -m hardware_aware_selective_feedback"
COMMON="--device cuda --precision fp16 --tokens $TOKENS --task-stops --min-measure-seconds 1.0"

# ---- 1B pipeline (same protocol as the RTX 3050) -----------------------------
stage sweep $PY.baseline_selection --split-config configs/review_heldout.json $COMMON --repeats 2 \
  --output-frozen $OUT_REL/frozen_fixed_baseline.json --output-report $OUT_REL/p4_sweep.json
stage micro $PY.micro_calibrate --split-config configs/review_heldout.json --prompts 6 $COMMON \
  --output $OUT_REL/micro.json
FROZEN=$OUT_REL/frozen_fixed_baseline.json; [ -f "$FROZEN" ] || FROZEN=data_splits/frozen_fixed_baseline.json
stage main $PY.run --split-config configs/review_heldout.json $COMMON --repeats 1 --task-quality \
  --idle-seconds 2 --idle-samples 5 --cooldown-seconds 3 --observer-pairs 8 \
  --include-del --controller-study --published-baselines --frozen-baseline $FROZEN \
  --output $OUT_REL/p5_live.json
stage headroom $PY.run --split-config configs/review_headroom.json $COMMON --repeats 2 --task-quality \
  --headroom-arms --frozen-baseline $FROZEN --output $OUT_REL/headroom_run.json

# ---- B2 quantisation, B1 power limit (Kaggle usually refuses; non-fatal) ------
REDUCED="d0_k0 d4_k1 d4_k2 d4_k3 d8_k1 d8_k2 d12_k3"
for q in int8 int4; do
  stage quant_$q $PY.baseline_selection --split-config configs/review_heldout.json $COMMON --repeats 2 \
    --quantize $q --configs $REDUCED --output-frozen $OUT_REL/quant_${q}_frozen.json \
    --output-report $OUT_REL/quant_$q.json
done
for w in 50 35; do
  stage dvfs_power$w $PY.baseline_selection --split-config configs/review_heldout.json $COMMON --repeats 2 \
    --gpu-power-limit-w $w --configs $REDUCED --output-frozen $OUT_REL/dvfs_power${w}_frozen.json \
    --output-report $OUT_REL/dvfs_power$w.json
done

# ---- optional 7B (needs HF access to facebook/layerskip-llama2-7B) ------------
if [ "${RUN_7B:-0}" = "1" ]; then
  stage sweep_7b env LAYERSKIP_MODEL=facebook/layerskip-llama2-7B $PY.baseline_selection \
    --split-config configs/review_heldout.json $COMMON --repeats 1 \
    --configs d0_k0 d4_k1 d4_k2 d8_k1 d8_k2 d16_k1 d16_k3 \
    --output-frozen $OUT_REL/frozen_7b.json --output-report $OUT_REL/p4_sweep_7b.json
  stage model_7b $PY.energy_model $OUT_REL/p4_sweep_7b.json --layers 32 --output $OUT_REL/energy_model_7b.json
fi

# ---- analysis (CPU) ------------------------------------------------------------
stage p6 $PY.controller_study --experiment-file $OUT_REL/p5_live.json --output $OUT_REL/p6_controller.json
stage p7 $PY.paired_analysis --report $OUT_REL/p5_live.json --output $OUT_REL/p7_paired.json
stage stats $PY.review_analysis $OUT_REL/p5_live.json --output $OUT_REL/review_stats.json
stage headroom_dev $PY.headroom $OUT_REL/p4_sweep.json --output $OUT_REL/headroom_dev.json
stage headroom_heldout $PY.headroom $OUT_REL/headroom_run.json --output $OUT_REL/headroom_heldout.json
stage energy_model $PY.energy_model $OUT_REL/p4_sweep.json --eval-report $OUT_REL/p5_live.json \
  --output $OUT_REL/energy_model.json
MEASURED=$OUT_REL/headroom_heldout.json; [ -f "$MEASURED" ] || MEASURED=$OUT_REL/headroom_dev.json
stage theory $PY.headroom_theory $OUT_REL/p4_sweep.json --measured $MEASURED --output $OUT_REL/headroom_theory.json
stage micro_score $PY.micro_calibrate --score $OUT_REL/micro_raw.json --against $OUT_REL/p4_sweep.json \
  --output $OUT_REL/micro_vs_sweep.json
for f in $OUT_REL/quant_int8.json $OUT_REL/quant_int4.json $OUT_REL/dvfs_power50.json $OUT_REL/dvfs_power35.json; do
  [ -f "$f" ] && stage "model_$(basename "$f" .json)" $PY.energy_model "$f" --output "${f%.json}_model.json"
done
stage figures $PY.journal_figures $OUT_REL

# ---- collect --------------------------------------------------------------------
rm -rf /kaggle/working/results_t4 && cp -r "$OUT_REL" /kaggle/working/results_t4
cp "$LOG" "$STATUS" /kaggle/working/results_t4/ 2>/dev/null
nvidia-smi -q > /kaggle/working/results_t4/nvidia_smi_q.txt 2>&1
(cd /kaggle/working && zip -qr results_t4.zip results_t4)
echo "==== stage summary"; cat "$STATUS"
