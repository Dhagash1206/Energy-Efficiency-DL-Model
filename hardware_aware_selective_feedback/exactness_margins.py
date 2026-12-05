"""Replay a sweep's exactness failures and measure why they happened (K3).

For every (configuration, prompt) pair that broke greedy exactness in a sweep:
  1. Replay ordinary greedy and the speculative config at the sweep's precision
     (FP16 on the T4) and find the first diverging token.
  2. At that position, take the top-2 logit margin of the reference prefix under
     the sweep-precision model and under an FP32 copy of the same weights.
  3. Re-run both decoders in FP32 and check whether the config is exact there.

A mismatch counts as *explained by a near-tie* if the FP32 top-2 margin at the
first diverging reference position is below --threshold (pre-registered: 0.5
logits). A speculative output that runs past the end of the reference
("late_end") has no such position and is never counted as a near-tie. The output's
"pairs" list is the --margins input of phase0.py.

    python -m hardware_aware_selective_feedback.exactness_margins \
        --sweep results_t4/p4_sweep.json --output results_t4/margins.json

Needs a CUDA GPU when the sweep ran in FP16 (as on the T4).

Held-out reports (baseline_selection --split test) work too: the prompts come from the
split the report names, prompts are cut at its --max-prompt-tokens, a reduced draft head
(--draft-vocab) is rebuilt from the calibration prompts for each precision, and cost-model
configurations (dX_kmK) replay with the per-cycle draft length.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch

from hardware_aware_selective_feedback import phase0


def first_divergence(a: Sequence[int], b: Sequence[int]) -> Optional[int]:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


@torch.inference_mode()
def top2(model, ids: List[int]) -> Dict[str, Any]:
    logits = model(torch.tensor([ids], device=model.device)).logits[0, -1].float()
    values, indices = logits.topk(2)
    return {"margin": float(values[0] - values[1]), "top1": int(indices[0]), "top2": int(indices[1])}


def mismatch_pairs(sweep: Dict[str, Any]) -> List[Dict[str, Any]]:
    pairs = []
    for name, cells in phase0.per_prompt_totals(sweep).items():
        d, k = name.lstrip("d").split("_k")
        depth, model_k = int(d), str(k).startswith("m")
        length = int(str(k).lstrip("m"))
        for pid, cell in cells.items():
            if cell["mismatches"]:
                pairs.append({"config": name, "depth": depth, "draft_length": length, "model_k": model_k,
                              "prompt_id": pid,
                              "mismatched_repeats": cell["mismatches"], "repeats": cell["repeats"]})
    return sorted(pairs, key=lambda p: (p["config"], p["prompt_id"]))


def main() -> None:
    from hardware_aware_selective_feedback import protocol, run
    from hardware_aware_selective_feedback.engine import generate, native_greedy

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fp32-device", default=None,
                        help="Device for the FP32 copy (default: --device). Use cpu on GPUs under 8 GB.")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--split-config", type=Path, help="Override the sweep's split config path.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    sweep = json.loads(args.sweep.read_text(encoding="utf-8"))
    sweep_args = sweep.get("arguments", {})
    precision = sweep_args.get("precision", "fp16")
    tokens = int(sweep_args.get("tokens", 128))
    task_stops = bool(sweep_args.get("task_stops", False))
    split_path = args.split_config or Path(sweep_args["split_config"])
    split = "test_prompts" if sweep_args.get("split") == "test" else "calibration_prompts"
    max_prompt = int(sweep_args.get("max_prompt_tokens") or 256)
    dv_size = sweep_args.get("draft_vocab")

    pairs = mismatch_pairs(sweep)
    result: Dict[str, Any] = {"sweep": str(args.sweep), "precision": precision, "tokens": tokens,
                              "threshold": args.threshold, "pairs": []}
    if not pairs:
        result["note"] = "No exactness failures in the sweep."
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(result["note"])
        return

    cfg = protocol.SplitConfig(**json.loads(split_path.read_text(encoding="utf-8")))
    splits = protocol.load_dataset_splits(cfg)
    tasks = {str(t["id"]): t for t in splits[split]}

    model_lo, tokenizer, revision = run.load_model(args.device, precision)
    fp32_device = args.fp32_device or args.device
    model_32 = (model_lo if precision == "fp32" and fp32_device == args.device
                else run.load_model(fp32_device, "fp32")[0])
    eos = (tokenizer.eos_token_id,) if tokenizer.eos_token_id is not None else ()
    result.update({"revision": revision, "split": split, "max_prompt_tokens": max_prompt, "draft_vocab": dv_size})
    heads = {}
    if dv_size:
        from hardware_aware_selective_feedback import draft_vocab
        seen = set()
        for t in splits["calibration_prompts"]:  # as in baseline_selection: calibration data only
            seen.update(tokenizer.encode(t.get("prompt") or t.get("text", "")))
        for m in {id(model_lo): model_lo, id(model_32): model_32}.values():
            heads[id(m)] = draft_vocab.build(m, seen, int(dv_size), always=(tokenizer.eos_token_id or 128001,))

    def decode(model, ids, task, pair):
        stop = run.task_stop_criteria(task.get("dataset", ""), eos, tokens) if task_stops else None
        tok = tokenizer if task_stops else None
        ref = native_greedy(model, ids, tokens, eos, stop_criteria=stop, tokenizer=tok)
        out = generate(model, ids, tokens, pair["depth"], pair["draft_length"], eos=eos, stop_criteria=stop,
                       tokenizer=tok, draft_vocab=heads.get(id(model)),
                       adaptive_drafts="model" if pair.get("model_k") else False)["tokens"]
        return ref, out

    for pair in pairs:
        task = tasks.get(pair["prompt_id"])
        if task is None:
            pair["error"] = f"prompt not in the sweep's {split}"
            result["pairs"].append(pair)
            continue
        ids = tokenizer.encode(task.get("prompt") or task.get("text", ""), add_special_tokens=True)[:max_prompt]
        ref, out = decode(model_lo, ids, task, pair)
        pos = first_divergence(ref, out)
        pair["reproduced"] = pos is not None
        if pos is not None and pos < len(ref):
            prefix = ids + ref[:pos]
            lo, hi = top2(model_lo, prefix), top2(model_32, prefix)
            pair.update({
                "divergence_index": pos,
                "reference_token": ref[pos],
                "speculative_token": out[pos] if pos < len(out) else None,
                f"{precision}_top2_margin": lo["margin"],
                "fp32_top2_margin": hi["margin"],
                "fp32_argmax": hi["top1"],
                "fp32_agrees_with": ("reference" if hi["top1"] == ref[pos]
                                     else "speculative" if pos < len(out) and hi["top1"] == out[pos]
                                     else "neither"),
            })
            # Pre-registered rule: FP32 top-2 margin at the first divergence < threshold.
            # "early_end": the speculative output stops where the reference continues.
            # With the canonical stop boundary (deviation D1) this happens when the
            # speculative path chose a different token there that completed a stop
            # string, so the margin at that position is the relevant one.
            pair["divergence_kind"] = "token" if pos < len(out) else "early_end"
            pair["explained_by_near_tie"] = hi["margin"] < args.threshold
        elif pos is not None:
            pair.update({"divergence_index": pos, "divergence_kind": "late_end",
                         "explained_by_near_tie": False})
        ref32, out32 = decode(model_32, ids, task, pair)
        pair["exact_in_fp32"] = ref32 == out32
        pair["fp32_greedy_equals_sweep_greedy"] = ref32 == ref
        result["pairs"].append(pair)
        print(json.dumps(pair))

    done = [p for p in result["pairs"] if "error" not in p]
    result["summary"] = {
        "pairs": len(done),
        "reproduced": sum(bool(p.get("reproduced")) for p in done),
        "explained_by_near_tie": sum(bool(p.get("explained_by_near_tie")) for p in done),
        "exact_in_fp32": sum(bool(p.get("exact_in_fp32")) for p in done),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"]))


if __name__ == "__main__":
    main()
