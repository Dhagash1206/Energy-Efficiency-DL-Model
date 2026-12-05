#!/usr/bin/env bash
# Kaggle T4, fifth job: do the root-cause fixes work, and does the result hold on other models?
#
# Root causes found in the earlier runs (docs/agent-handoff.md, "Root causes"):
#   * the 1B LM head (128k vocab) is ~21% of a full pass, so every draft step pays it;
#   * the adaptive selector tried each speculative arm once, on one noisy request, and
#     never again (all 120 E1 requests ran ordinary decoding).
# This job
#   I1  times d4_k2/d4_k3/d8_k3 with a reduced-vocabulary draft head (8k/16k/32k ids,
#       chosen from calibration tokens only) on calibration prompts, and picks the size
#       with the lowest J/token for the frozen config (calibrate, then decide);
#   I2  200-prompt held-out set x 2 repeats (H3): frozen/decided configs with the full head plus
#       the cost-model controller d4_km6 (H4c), then the same with the chosen draft vocabulary;
#   I3  reruns the E1 controllers with the adaptive selector started from the
#       development sweep's per-config costs (--selector-priors);
#   I4  CodeLlama-7B LayerSkip (32k vocab, fp16): baseline check, development sweep,
#       held-out check of the sweep winner;
#   I5  Llama3-8B LayerSkip (128k vocab) in int8 (16 GB in fp16 does not fit a T4):
#       baseline check with and without the reduced draft head.
# I4/I5 need access granted to facebook/layerskip-codellama-7B and facebook/layerskip-llama3-8B
# on the account behind HF_TOKEN; without it those stages fail and the rest still runs.
# Everything is exploratory (analysis_plan.md section 6); earlier results are not touched.
#
# Same notebook cell as before; scripts/KAGGLE_JOB = improve selects this script.
# scripts/KAGGLE_PART empty or "all": I1 picks the draft vocabulary on
# calibration prompts, then I2, I4, I5, I3 in priority order, about 7-9 h. results_improve.zip
# is rewritten after every part, so a session that hits Kaggle's 12 h limit keeps what finished.
# KAGGLE_PART = A stops after I1; scripts/KAGGLE_DV (if present) skips I1 and uses that size.

set -u
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0
cd "${CODE_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
T4=hardware_aware_selective_feedback/results/review/t4
OUT=hardware_aware_selective_feedback/results/review/t4_improve
mkdir -p "$OUT"
LOG=/kaggle/working/improve_log.txt
STATUS=/kaggle/working/improve_status.txt
: > "$STATUS"
echo "commit $(git rev-parse HEAD)" | tee -a "$LOG"

stage() {  # stage NAME command...
  local name=$1; shift
  echo "=== [$(date +%H:%M:%S)] $name" | tee -a "$LOG"
  local start=$SECONDS
  if "$@" >>"$LOG" 2>&1; then
    echo "$name OK $((SECONDS - start))s" | tee -a "$STATUS"
  else
    echo "$name FAILED $((SECONDS - start))s (see improve_log.txt)" | tee -a "$STATUS"
    tail -n 30 "$LOG"
  fi
}

collect() {
  rm -rf /kaggle/working/results_improve && mkdir -p /kaggle/working/results_improve
  cp -r "$OUT" /kaggle/working/results_improve/
  cp "$LOG" "$STATUS" /kaggle/working/nvidia_smi_q.txt /kaggle/working/results_improve/ 2>/dev/null
  (cd /kaggle/working && rm -f results_improve.zip && zip -qr results_improve.zip results_improve)
  echo "==== stage summary ($1)"; cat "$STATUS"
}

# scripts/KAGGLE_PART = A runs only I1 (decision point "Gate A" in docs/research_plan.md).
PART="$( [ -f scripts/KAGGLE_PART ] && tr -d '[:space:]' < scripts/KAGGLE_PART )"
echo "part: ${PART:-all}" | tee -a "$LOG"

mkdir -p /tmp/hfhub layerskip/cache
[ -e layerskip/cache/hub ] || ln -s /tmp/hfhub layerskip/cache/hub

stage pip pip install -q "transformers==4.50.0" "huggingface-hub>=0.26,<1.0" nvidia-ml-py \
  sentencepiece accelerate matplotlib bitsandbytes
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
SPLIT=configs/review_heldout.json
FROZEN="$(python -m hardware_aware_selective_feedback.admitted frozen $T4/frozen_primary.json)"
DECIDED="$(python -m hardware_aware_selective_feedback.admitted decision $T4/decision.json)"
# Configurations admitted under the pre-registered margin rule on the development sweep (as in E1).
ADMITTED="$(python - <<EOF
import json
p = json.load(open("$T4/phase0.json"))
names = {c["config"] for c in p["configs"]} - {"d0_k0"}
bad = {m["config"] for m in p["mismatch_table"] if not m["explained_by_margin"]}
print(",".join(sorted(names - bad)))
EOF
)"
echo "1B frozen: $FROZEN  decision: $DECIDED  admitted: $ADMITTED" | tee -a "$LOG"

# ---- I1 (1B): reduced-vocabulary draft head on calibration prompts --------------------------
# Run B reads the size chosen in run A from scripts/KAGGLE_DV (empty = full head) and skips I1.
if [ -f scripts/KAGGLE_DV ]; then
  DV="$(tr -d '[:space:]' < scripts/KAGGLE_DV)"
  echo "I1 skipped; draft vocabulary from run A: '${DV:-none (full head)}'" | tee -a "$LOG"
else
stage i1_1b_dv $PY.diag_ordinary --split-config $SPLIT --prompts 12 --tokens 128 \
  --configs d4_k2 d4_k3 d8_k3 --draft-vocab 8192 16384 32768 --output $OUT/diag_1b_dv.json
DV="$(python - "$OUT/diag_1b_dv.json" "$FROZEN" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
s, cfg = d["summary"], sys.argv[2]
bad = {}
for r in d["rows"]:
    if not r["match_ref"]:
        bad.setdefault((r["impl"], r["config"]), set()).add(r["prompt_id"])
# Admit a size if it adds no mismatch beyond the full head's own on the same prompts (the
# config's FP16 near-ties, admitted by the margin rule). Run A (V7) used all_match_ref here,
# which rejected every size for d4_k3 on two near-tie prompts the full head shares
# (analysis_plan.md deviation D5).
ok = {k: v for k, v in s.items() if k.startswith("spec_dv") and k.endswith(":" + cfg)
      and v["j_per_token"] is not None
      and bad.get((k.split(":")[0], cfg), set()) <= bad.get(("spec", cfg), set())}
full = s.get("spec:" + cfg, {}).get("j_per_token")
best = min(ok, key=lambda k: ok[k]["j_per_token"]) if ok else None
# Keep the reduced head only if it beats the full head on calibration prompts.
print(best.split(":")[0][len("spec_dv"):] if best and full and ok[best]["j_per_token"] < full else "")
EOF
)"
echo "I1 chosen draft vocabulary for $FROZEN: '${DV:-none (full head)}'" | tee -a "$LOG"
fi
collect "after I1"
if [ "$PART" = "A" ]; then exit 0; fi

# ---- I2 (1B, H3/H4c): 200-prompt held-out set, 2 repeats, lean ordinary baseline -------------
# I2a: full head; frozen + decided fixed configs and the cost-model controller d4_km6 (k chosen
# per cycle from the request's own acceptance, at most 6; engine._model_k).
# I2b: the same fixed configs with the run-A draft vocabulary.
BIG=configs/review_heldout_large.json
I2_CONFIGS="d0_k0 $FROZEN"
[ "$DECIDED" != "$FROZEN" ] && [ "$DECIDED" != "d0_k0" ] && I2_CONFIGS="$I2_CONFIGS $DECIDED"
stage i2a_1b_large $PY.baseline_selection --split-config $BIG --split test --max-prompt-tokens 2048 \
  --device cuda --precision fp16 --tokens 256 --task-stops --min-measure-seconds 1.0 --repeats 2 \
  --idle-seconds 2 --idle-samples 5 --ordinary-impl hf --configs $I2_CONFIGS d4_km6 \
  --output-frozen $OUT/heldout_large_unused_frozen.json --output-report $OUT/heldout_large.json
stage i2a_stats $PY.explore_analysis $OUT/heldout_large.json --output $OUT/heldout_large_analysis.json \
  --title "T4 1B, 200 held-out prompts x 2 repeats, lean ordinary baseline, incl. cost-model controller (exploratory)"
if [ -n "$DV" ]; then
  stage i2b_1b_large_dv $PY.baseline_selection --split-config $BIG --split test --max-prompt-tokens 2048 \
    --device cuda --precision fp16 --tokens 256 --task-stops --min-measure-seconds 1.0 --repeats 2 \
    --idle-seconds 2 --idle-samples 5 --ordinary-impl hf --draft-vocab "$DV" --configs $I2_CONFIGS \
    --output-frozen $OUT/heldout_large_dv_unused_frozen.json --output-report $OUT/heldout_large_dv.json
  stage i2b_stats $PY.explore_analysis $OUT/heldout_large_dv.json --output $OUT/heldout_large_dv_analysis.json \
    --title "T4 1B, 200 held-out prompts x 2 repeats, reduced draft vocabulary ($DV) (exploratory)"
fi

collect "after I2"

# ---- I4 (H5/H7): CodeLlama-7B LayerSkip ---------------------------------------------------------
export LAYERSKIP_MODEL=facebook/layerskip-codellama-7B
export LAYERSKIP_REVISION=56198818dd8c3a2eb494abff7626365838ca31f0
stage i4_download python -c "from hardware_aware_selective_feedback.run import load_model; m,t,r=load_model('cuda','fp16'); print('codellama ok', r, len(m.model.layers))"
stage i4_diag $PY.diag_ordinary --split-config $SPLIT --prompts 6 --tokens 128 \
  --configs d4_k3 d8_k3 --output $OUT/diag_codellama7b.json
stage i4_sweep $PY.baseline_selection --split-config $SPLIT --device cuda --precision fp16 --tokens 256 \
  --task-stops --min-measure-seconds 1.0 --repeats 1 --idle-seconds 2 --idle-samples 3 --ordinary-impl hf \
  --configs d0_k0 d4_k2 d4_k3 d4_k4 d8_k2 d8_k3 d8_k4 d12_k3 d16_k3 d24_k3 \
  --output-frozen $OUT/frozen_codellama7b.json --output-report $OUT/p4_sweep_codellama7b.json
stage i4_phase0 $PY.phase0 --sweep $OUT/p4_sweep_codellama7b.json \
  --title "Phase 0: CodeLlama-7B LayerSkip on the T4, lean ordinary baseline" \
  --output $OUT/phase0_codellama7b.json
stage i4_cost_model $PY.cost_model_check "CodeLlama-7B T4=$OUT/p4_sweep_codellama7b.json:codellama-7b" \
  --output $OUT/cost_model_codellama7b.json
WINC="$(python -m hardware_aware_selective_feedback.admitted frozen $OUT/frozen_codellama7b.json 2>/dev/null)"
I4_CONFIGS="d0_k0 d4_k3"
[ -n "$WINC" ] && [ "$WINC" != "d4_k3" ] && [ "$WINC" != "d0_k0" ] && I4_CONFIGS="$I4_CONFIGS $WINC"
echo "CodeLlama-7B sweep winner: $WINC; held-out configs: $I4_CONFIGS d4_km6" | tee -a "$LOG"
stage i4_heldout $PY.baseline_selection --split-config $SPLIT --split test --max-prompt-tokens 2048 \
  --device cuda --precision fp16 --tokens 256 --task-stops --min-measure-seconds 1.0 --repeats 1 \
  --idle-seconds 2 --idle-samples 3 --ordinary-impl hf --configs $I4_CONFIGS d4_km6 \
  --output-frozen $OUT/heldout_codellama7b_unused_frozen.json --output-report $OUT/heldout_codellama7b.json
stage i4_stats $PY.explore_analysis $OUT/heldout_codellama7b.json --sp-leading-space \
  --output $OUT/heldout_codellama7b_analysis.json \
  --title "CodeLlama-7B LayerSkip on the T4, held-out, lean ordinary baseline (exploratory)"
rm -rf /tmp/hfhub/models--facebook--layerskip-codellama-7B  # disk room for the 8B
collect "after I4"

# ---- I5 (H5): Llama3-8B LayerSkip, int8 ---------------------------------------------------------
export LAYERSKIP_MODEL=facebook/layerskip-llama3-8B
export LAYERSKIP_REVISION=3b9e03eaf3cc90812a7bd2b69106b626d63bac1f
stage i5_download python -c "from hardware_aware_selective_feedback.run import load_model; m,t,r=load_model('cuda','fp16',quantize='int8'); print('llama3-8B int8 ok', r, len(m.model.layers))"
stage i5_diag $PY.diag_ordinary --split-config $SPLIT --prompts 6 --tokens 128 --quantize int8 \
  --configs d4_k3 d8_k3 d16_k3 --draft-vocab 16384 32768 --output $OUT/diag_llama3_8b_int8.json
unset LAYERSKIP_MODEL LAYERSKIP_REVISION
rm -rf /tmp/hfhub/models--facebook--layerskip-llama3-8B
collect "after I5"

# ---- I3 (1B, H4b): controllers, adaptive selector with calibrated priors (last: lowest priority)
stage i3_controllers $PY.run --split-config $SPLIT --device cuda --precision fp16 --tokens 256 --task-stops \
  --min-measure-seconds 1.0 --repeats 2 --task-quality --idle-seconds 2 --idle-samples 5 \
  --cooldown-seconds 3 --observer-pairs 8 --controller-study --published-baselines \
  --frozen-baseline $T4/frozen_primary.json --admitted-configs "$ADMITTED" \
  --selector-priors $T4/p4_sweep.json --selector-prior-weight 3 \
  --output $OUT/p5_prior_controllers.json
stage i3_stats $PY.review_analysis $OUT/p5_prior_controllers.json --output $OUT/review_stats_prior.json
stage i3_p6 $PY.controller_study --experiment-file $OUT/p5_prior_controllers.json \
  --output $OUT/p6_prior_controllers.json

collect "final"
