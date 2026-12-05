#!/usr/bin/env bash
# Kaggle T4, run C: why did 1B outputs differ from ordinary decoding in the 200-prompt held-out
# runs of run B? exactness_margins.py replays every (config, prompt) pair that differed, finds the
# first diverging token, and takes the top-2 logit margin there under an FP32 copy of the same
# weights (pre-registered threshold 0.5 logits), then reruns both decoders in FP32.
#   M1  heldout_large.json     full head: 22 pairs (d4_k2, d4_k3, d4_km6)
#   M2  heldout_large_dv.json  8k draft head: 14 pairs (d4_k2, d4_k3)
# About 30-60 min. CodeLlama-7B is not replayed: its FP32 copy (27 GB) fits neither a T4 nor
# Kaggle's RAM. Same notebook cell; scripts/KAGGLE_JOB = margins selects this script.

set -u
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0
cd "${CODE_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
SRC=hardware_aware_selective_feedback/results/review/t4_improve
OUT=hardware_aware_selective_feedback/results/review/t4_margins
mkdir -p "$OUT"
LOG=/kaggle/working/margins_log.txt
STATUS=/kaggle/working/margins_status.txt
: > "$STATUS"
echo "commit $(git rev-parse HEAD)" | tee -a "$LOG"

stage() {  # stage NAME command...
  local name=$1; shift
  echo "=== [$(date +%H:%M:%S)] $name" | tee -a "$LOG"
  local start=$SECONDS
  if "$@" >>"$LOG" 2>&1; then
    echo "$name OK $((SECONDS - start))s" | tee -a "$STATUS"
  else
    echo "$name FAILED $((SECONDS - start))s (see margins_log.txt)" | tee -a "$STATUS"
    tail -n 30 "$LOG"
  fi
}

collect() {
  rm -rf /kaggle/working/results_margins && mkdir -p /kaggle/working/results_margins
  cp -r "$OUT" /kaggle/working/results_margins/
  cp "$LOG" "$STATUS" /kaggle/working/nvidia_smi_q.txt /kaggle/working/results_margins/ 2>/dev/null
  (cd /kaggle/working && rm -f results_margins.zip && zip -qr results_margins.zip results_margins)
  echo "==== stage summary ($1)"; cat "$STATUS"
}

mkdir -p /tmp/hfhub layerskip/cache
[ -e layerskip/cache/hub ] || ln -s /tmp/hfhub layerskip/cache/hub

stage pip pip install -q "transformers==4.50.0" "huggingface-hub>=0.26,<1.0" nvidia-ml-py \
  sentencepiece accelerate
stage hf_login python - <<'EOF'
from kaggle_secrets import UserSecretsClient
from huggingface_hub import login
login(token=UserSecretsClient().get_secret("HF_TOKEN"), add_to_git_credential=False)
print("HF login ok")
EOF
nvidia-smi | tee -a "$LOG"
nvidia-smi -q > /kaggle/working/nvidia_smi_q.txt 2>&1
stage datasets python -c "from hardware_aware_selective_feedback.run import source_file; source_file('gsm8k','train'); source_file('gsm8k','test'); source_file('humaneval'); print('datasets cached')"

PY="python -m hardware_aware_selective_feedback"
stage m1_full_head $PY.exactness_margins --sweep $SRC/heldout_large.json --device cuda \
  --output $OUT/margins_heldout_large.json
collect "after M1"
stage m2_8k_head $PY.exactness_margins --sweep $SRC/heldout_large_dv.json --device cuda \
  --output $OUT/margins_heldout_large_dv.json
collect "final"
