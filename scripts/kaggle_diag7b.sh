#!/usr/bin/env bash
# Kaggle T4, fourth job: is the ordinary-decoding baseline fair?
#
# Job 3 (E3) measured Llama2-7B ordinary decoding at ~6 ms per decoder-layer pass but the
# speculative path at ~2.5 ms on the same GPU (1B: 1.3-1.6 ms for both), giving savings
# beyond the self-speculation bound for k=3. This job
#   D1  times ordinary decoding three ways (engine path used so far, the model's own
#       forward/cache, model.generate) next to d4_k3/d8_k3, for the 1B and the 7B;
#   D2  repeats the 7B development sweep and held-out check with ordinary decoding through
#       the model's own forward/cache (--ordinary-impl hf);
#   D3  repeats the 1B held-out check of the frozen and decided configs the same way.
# Everything is exploratory (analysis_plan.md section 6); earlier results are not touched.
#
# Same notebook cell as before; scripts/KAGGLE_JOB = diag7b selects this script.

set -u
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0
cd "${CODE_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
T4=hardware_aware_selective_feedback/results/review/t4
OUT=hardware_aware_selective_feedback/results/review/t4_diag
mkdir -p "$OUT"
LOG=/kaggle/working/diag_log.txt
STATUS=/kaggle/working/diag_status.txt
: > "$STATUS"
echo "commit $(git rev-parse HEAD)" | tee -a "$LOG"

stage() {  # stage NAME command...
  local name=$1; shift
  echo "=== [$(date +%H:%M:%S)] $name" | tee -a "$LOG"
  local start=$SECONDS
  if "$@" >>"$LOG" 2>&1; then
    echo "$name OK $((SECONDS - start))s" | tee -a "$STATUS"
  else
    echo "$name FAILED $((SECONDS - start))s (see diag_log.txt)" | tee -a "$STATUS"
    tail -n 30 "$LOG"
  fi
}

mkdir -p /tmp/hfhub layerskip/cache
[ -e layerskip/cache/hub ] || ln -s /tmp/hfhub layerskip/cache/hub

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

PY="python -m hardware_aware_selective_feedback"
SPLIT=configs/review_heldout.json
FROZEN="$(python -m hardware_aware_selective_feedback.admitted frozen $T4/frozen_primary.json)"
DECIDED="$(python -m hardware_aware_selective_feedback.admitted decision $T4/decision.json)"
echo "1B frozen: $FROZEN  decision: $DECIDED" | tee -a "$LOG"

# ---- D1 (1B): baseline check -----------------------------------------------------------------
stage d1_1b $PY.diag_ordinary --split-config $SPLIT --prompts 6 --tokens 128 \
  --configs d4_k2 d4_k3 --output $OUT/diag_1b.json

# ---- D3 (1B): held-out, ordinary through the model's own forward/cache ------------------------
D3_CONFIGS="d0_k0 $FROZEN"
[ "$DECIDED" != "$FROZEN" ] && [ "$DECIDED" != "d0_k0" ] && D3_CONFIGS="$D3_CONFIGS $DECIDED"
stage d3_1b_heldout $PY.baseline_selection --split-config $SPLIT --split test --max-prompt-tokens 2048 \
  --device cuda --precision fp16 --tokens 256 --task-stops --min-measure-seconds 1.0 --repeats 1 \
  --idle-seconds 2 --idle-samples 5 --ordinary-impl hf --configs $D3_CONFIGS \
  --output-frozen $OUT/heldout_1b_hf_unused_frozen.json --output-report $OUT/heldout_1b_hf.json
stage d3_stats $PY.explore_analysis $OUT/heldout_1b_hf.json --output $OUT/heldout_1b_hf_analysis.json \
  --title "T4 1B held-out, ordinary through the model's own forward/cache (exploratory)"

# ---- 7B ----------------------------------------------------------------------------------------
export LAYERSKIP_MODEL=facebook/layerskip-llama2-7B
export LAYERSKIP_REVISION=7e0b20094ef76fb18fd8a9bdf7ee019c3d7b8880
stage d7_download python -c "from hardware_aware_selective_feedback.run import load_model; m,t,r=load_model('cuda','fp16'); print('7B ok', r, len(m.model.layers))"
stage d1_7b $PY.diag_ordinary --split-config $SPLIT --prompts 6 --tokens 128 \
  --configs d4_k3 d8_k3 --output $OUT/diag_7b.json
stage d2_7b_sweep $PY.baseline_selection --split-config $SPLIT --device cuda --precision fp16 --tokens 256 \
  --task-stops --min-measure-seconds 1.0 --repeats 1 --idle-seconds 2 --idle-samples 3 --ordinary-impl hf \
  --configs d0_k0 d4_k3 d8_k2 d8_k3 d8_k4 d12_k3 d16_k3 d24_k3 \
  --output-frozen $OUT/frozen_7b_hf.json --output-report $OUT/p4_sweep_7b_hf.json
stage d2_7b_phase0 $PY.phase0 --sweep $OUT/p4_sweep_7b_hf.json \
  --title "Phase 0: Llama2-7B on the T4, ordinary through the model's own forward/cache" \
  --output $OUT/phase0_7b_hf.json
WIN7="$(python -m hardware_aware_selective_feedback.admitted frozen $OUT/frozen_7b_hf.json 2>/dev/null)"
D2_CONFIGS="d0_k0 d8_k3"
[ -n "$WIN7" ] && [ "$WIN7" != "d8_k3" ] && [ "$WIN7" != "d0_k0" ] && D2_CONFIGS="$D2_CONFIGS $WIN7"
echo "7B sweep winner (hf ordinary): $WIN7; held-out configs: $D2_CONFIGS" | tee -a "$LOG"
stage d2_7b_heldout $PY.baseline_selection --split-config $SPLIT --split test --max-prompt-tokens 2048 \
  --device cuda --precision fp16 --tokens 256 --task-stops --min-measure-seconds 1.0 --repeats 1 \
  --idle-seconds 2 --idle-samples 3 --ordinary-impl hf --configs $D2_CONFIGS \
  --output-frozen $OUT/heldout_7b_hf_unused_frozen.json --output-report $OUT/heldout_7b_hf.json
stage d2_stats $PY.explore_analysis $OUT/heldout_7b_hf.json --output $OUT/heldout_7b_hf_analysis.json \
  --title "Llama2-7B on the T4, held-out, ordinary through the model's own forward/cache (exploratory)"

# ---- collect ----------------------------------------------------------------------------------
rm -rf /kaggle/working/results_diag && mkdir -p /kaggle/working/results_diag
cp -r "$OUT" /kaggle/working/results_diag/
cp "$LOG" "$STATUS" /kaggle/working/results_diag/ 2>/dev/null
nvidia-smi -q > /kaggle/working/results_diag/nvidia_smi_q.txt 2>&1
(cd /kaggle/working && zip -qr results_diag.zip results_diag)
echo "==== stage summary"; cat "$STATUS"
