#!/usr/bin/env bash
# Kaggle T4, third job: exploratory runs that answer the open review points.
#   E1  Controllers under the same (margin) admission rule as the frozen baseline (review point 2).
#   E2  Fixed vs ordinary on the held-out prompts with a 512-token cap (review point 5).
#   E3  LayerSkip Llama2-7B: development sweep and held-out check of the prediction
#       committed in docs/prediction_7b.md (review point 4, H9).
# All three are exploratory (analysis_plan.md section 6). The confirmatory T4 results in
# results/review/t4/ are not touched; the frozen baseline and the phase0 admission set are
# read from there.
#
# Notebook (GPU T4 x2, Internet on, secret HF_TOKEN), one cell:
#   %%bash
#   git clone -q -b review_fixes https://github.com/Dhagash1206/Energy-Efficiency-DL-Model.git /kaggle/working/repo
#   cd /kaggle/working/repo && bash scripts/kaggle_explore.sh

set -u
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0
cd "${CODE_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
T4=hardware_aware_selective_feedback/results/review/t4
OUT=hardware_aware_selective_feedback/results/review/t4_explore
OUT7=hardware_aware_selective_feedback/results/review/t4_7b
mkdir -p "$OUT" "$OUT7"
LOG=/kaggle/working/explore_log.txt
STATUS=/kaggle/working/explore_status.txt
: > "$STATUS"
echo "commit $(git rev-parse HEAD)" | tee -a "$LOG"

stage() {  # stage NAME command...
  local name=$1; shift
  echo "=== [$(date +%H:%M:%S)] $name" | tee -a "$LOG"
  local start=$SECONDS
  if "$@" >>"$LOG" 2>&1; then
    echo "$name OK $((SECONDS - start))s" | tee -a "$STATUS"
  else
    echo "$name FAILED $((SECONDS - start))s (see explore_log.txt)" | tee -a "$STATUS"
    tail -n 30 "$LOG"
  fi
}

# Model weights go to /tmp: /kaggle/working is limited to ~20 GB and the 7B is 13.5 GB.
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

# Configurations admitted under the pre-registered margin rule on the DEVELOPMENT sweep.
ADMITTED="$(python - <<EOF
import json
p = json.load(open("$T4/phase0.json"))
names = {c["config"] for c in p["configs"]} - {"d0_k0"}
bad = {m["config"] for m in p["mismatch_table"] if not m["explained_by_margin"]}
print(",".join(sorted(names - bad)))
EOF
)"
echo "margin-admitted: $ADMITTED" | tee -a "$LOG"
FROZEN="$(python -c "import json;a=json.load(open('$T4/frozen_primary.json'))['chosen_fixed_action'];print(f\"d{a['depth']}_k{a['draft_length']}\")")"
DECIDED="$(python -c "import json;d=json.load(open('$T4/decision.json'));print(d.get('decision') or d.get('config') or '')" 2>/dev/null)"
echo "frozen: $FROZEN  decision: $DECIDED" | tee -a "$LOG"

# ---- E1: held-out main, identical to the confirmatory run except the admission rule -----
stage e1_main $PY.run --split-config $SPLIT --device cuda --precision fp16 --tokens 256 --task-stops \
  --min-measure-seconds 1.0 --repeats 2 --task-quality --idle-seconds 2 --idle-samples 5 \
  --cooldown-seconds 3 --observer-pairs 8 --include-del --controller-study --published-baselines \
  --frozen-baseline $T4/frozen_primary.json --admitted-configs "$ADMITTED" \
  --output $OUT/p5_margin_controllers.json
stage e1_stats $PY.review_analysis $OUT/p5_margin_controllers.json --output $OUT/review_stats_margin.json
stage e1_p6 $PY.controller_study --experiment-file $OUT/p5_margin_controllers.json \
  --output $OUT/p6_margin_controllers.json

# ---- E2: 512-token cap, held-out prompts, ordinary vs the frozen and the decided configs ---
E2_CONFIGS="d0_k0 $FROZEN"
[ -n "$DECIDED" ] && [ "$DECIDED" != "$FROZEN" ] && [ "$DECIDED" != "d0_k0" ] && E2_CONFIGS="$E2_CONFIGS $DECIDED"
stage e2_cap512 $PY.baseline_selection --split-config $SPLIT --split test --max-prompt-tokens 2048 \
  --device cuda --precision fp16 --tokens 512 --task-stops --min-measure-seconds 1.0 --repeats 1 \
  --idle-seconds 2 --idle-samples 5 --configs $E2_CONFIGS \
  --output-frozen $OUT/cap512_unused_frozen.json --output-report $OUT/cap512_heldout.json
stage e2_stats $PY.explore_analysis $OUT/cap512_heldout.json --output $OUT/cap512_analysis.json \
  --title "T4 1B held-out, 512-token cap (exploratory)"

# ---- E3: Llama2-7B -------------------------------------------------------------------------
export LAYERSKIP_MODEL=facebook/layerskip-llama2-7B
export LAYERSKIP_REVISION=7e0b20094ef76fb18fd8a9bdf7ee019c3d7b8880
stage e3_download python -c "from hardware_aware_selective_feedback.run import load_model; m,t,r=load_model('cuda','fp16'); print('7B ok', r, len(m.model.layers))"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv | tee -a "$LOG"
stage e3_sweep $PY.baseline_selection --split-config $SPLIT --device cuda --precision fp16 --tokens 256 \
  --task-stops --min-measure-seconds 1.0 --repeats 1 --idle-seconds 2 --idle-samples 3 \
  --configs d0_k0 d4_k3 d8_k2 d8_k3 d8_k4 d12_k3 d16_k3 d24_k3 \
  --output-frozen $OUT7/frozen_7b.json --output-report $OUT7/p4_sweep_7b.json
stage e3_phase0 $PY.phase0 --sweep $OUT7/p4_sweep_7b.json --title "Phase 0: Llama2-7B on the T4" \
  --output $OUT7/phase0_7b.json
WIN7="$(python -c "import json;a=json.load(open('$OUT7/frozen_7b.json'))['chosen_fixed_action'];print(f\"d{a['depth']}_k{a['draft_length']}\")" 2>/dev/null)"
E3_CONFIGS="d0_k0 d8_k3"
[ -n "$WIN7" ] && [ "$WIN7" != "d8_k3" ] && [ "$WIN7" != "d0_k0" ] && E3_CONFIGS="$E3_CONFIGS $WIN7"
echo "7B sweep winner (strict): $WIN7; held-out configs: $E3_CONFIGS" | tee -a "$LOG"
stage e3_heldout $PY.baseline_selection --split-config $SPLIT --split test --max-prompt-tokens 2048 \
  --device cuda --precision fp16 --tokens 256 --task-stops --min-measure-seconds 1.0 --repeats 1 \
  --idle-seconds 2 --idle-samples 3 --configs $E3_CONFIGS \
  --output-frozen $OUT7/heldout_unused_frozen.json --output-report $OUT7/heldout_7b.json
stage e3_stats $PY.explore_analysis $OUT7/heldout_7b.json --output $OUT7/heldout_7b_analysis.json \
  --title "Llama2-7B on the T4, held-out (exploratory, H9)"

# ---- collect --------------------------------------------------------------------------------
rm -rf /kaggle/working/results_explore && mkdir -p /kaggle/working/results_explore
cp -r "$OUT" "$OUT7" /kaggle/working/results_explore/
cp "$LOG" "$STATUS" /kaggle/working/results_explore/ 2>/dev/null
nvidia-smi -q > /kaggle/working/results_explore/nvidia_smi_q.txt 2>&1
(cd /kaggle/working && zip -qr results_explore.zip results_explore)
echo "==== stage summary"; cat "$STATUS"
