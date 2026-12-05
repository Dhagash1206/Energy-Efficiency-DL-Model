"""Is the ordinary-decoding baseline as fast as a standard implementation?

Times ordinary greedy decoding three ways on the same prompts and token counts,
next to speculative configurations:

  engine       engine.generate(depth=0, drafts=0): the path the sweeps use for d0_k0
               (vendored forward(), legacy-cache round trip every token)
  hf_loop      engine.native_greedy: the model's own forward with its own cache
  hf_generate  model.generate(do_sample=False), the Hugging Face reference loop,
               forced to emit exactly as many tokens as the reference output

and reports latency and energy per token, ms per layer pass (one decoder layer on one
query position), GPU memory and clocks. A baseline that is much slower per layer pass
than the speculative path would inflate every saving measured against it.

    python -m hardware_aware_selective_feedback.diag_ordinary --split-config configs/review_heldout.json \
        --prompts 6 --tokens 128 --configs d4_k3 d8_k3 --output OUT.json

`--draft-vocab 16384 32768` also times each speculative configuration with a
reduced-vocabulary draft head (draft_vocab.py) built from calibration tokens only.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import torch

from hardware_aware_selective_feedback import draft_vocab, protocol, run
from hardware_aware_selective_feedback.engine import generate, native_greedy
from hardware_aware_selective_feedback.measurement import Meter


def layer_passes(impl: str, depth: int, drafts: int, layers: int, cycles: List[Dict[str, Any]],
                 tokens: int) -> int:
    """Decoder-layer invocations for one request (prefill excluded)."""
    if not impl.startswith("spec"):
        return layers * max(0, tokens - 1)
    total = 0
    for c in cycles:
        k = len(c.get("draft", ()))
        total += k * depth + layers if k else layers
    return total


def memory() -> Dict[str, float]:
    if not torch.cuda.is_available():
        return {}
    return {
        "allocated_gb": torch.cuda.memory_allocated() / 2**30,
        "reserved_gb": torch.cuda.memory_reserved() / 2**30,
        "max_allocated_gb": torch.cuda.max_memory_allocated() / 2**30,
        "total_gb": torch.cuda.get_device_properties(0).total_memory / 2**30,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split-config", type=Path, required=True)
    parser.add_argument("--prompts", type=int, default=6)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--configs", nargs="*", default=["d4_k3"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", default="fp16")
    parser.add_argument("--energy-source", default="auto")
    parser.add_argument("--min-measure-seconds", type=float, default=1.0)
    parser.add_argument("--quantize", choices=("int4", "int8"), default=None)
    parser.add_argument("--draft-vocab", type=int, nargs="*", default=[],
                        help="Draft-head vocabulary sizes to time next to the full head")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    cfg = protocol.SplitConfig(**json.loads(args.split_config.read_text(encoding="utf-8")))
    tasks = protocol.load_dataset_splits(cfg)["calibration_prompts"][: args.prompts]
    model, tokenizer, revision = run.load_model(args.device, args.precision, quantize=args.quantize)
    layers = len(model.model.layers)
    eos = (tokenizer.eos_token_id or 128001,)
    specs = [tuple(int(x) for x in c.lstrip("d").split("_k")) for c in args.configs]

    heads: Dict[int, Any] = {}
    if args.draft_vocab:
        # Calibration tokens only: every prompt token plus the ordinary outputs of the
        # measured calibration prompts (no held-out data).
        seen = set()
        for task in protocol.load_dataset_splits(cfg)["calibration_prompts"]:
            seen.update(tokenizer.encode(task.get("prompt") or task.get("text", "")))
        for task in tasks:
            ids = tokenizer.encode(task.get("prompt") or task.get("text", ""), add_special_tokens=True)[:256]
            seen.update(native_greedy(model, ids, args.tokens, eos))
        heads = {n: draft_vocab.build(model, seen, n, always=eos) for n in args.draft_vocab}
        print(json.dumps({"draft_vocab_seen_tokens": len(seen),
                          "draft_vocab_sizes": {n: h.size for n, h in heads.items()}}))

    rows: List[Dict[str, Any]] = []
    with Meter(args.device, args.energy_source) as meter:
        # Warm-up so the first measured request does not pay kernel/allocator start-up.
        warm = tokenizer.encode(tasks[0].get("prompt") or tasks[0].get("text", ""))[:256]
        native_greedy(model, warm, 16, eos)
        generate(model, warm, 16, 0, 0, eos=eos)
        for task in tasks:
            ids = tokenizer.encode(task.get("prompt") or task.get("text", ""), add_special_tokens=True)[:256]
            # No stop strings: every implementation emits exactly the reference token count.
            ref = native_greedy(model, ids, args.tokens, eos)
            n = len(ref)
            if n < 2:
                continue
            ids_t = torch.tensor([ids], device=model.device)

            def hf_generate():
                out = model.generate(ids_t, attention_mask=torch.ones_like(ids_t), do_sample=False,
                                     max_new_tokens=n, min_new_tokens=n, pad_token_id=eos[0],
                                     num_beams=1, temperature=None, top_p=None)
                return out[0, len(ids):].tolist()

            runs = [
                ("engine", 0, 0, lambda: generate(model, ids, n, 0, 0, eos=eos)),
                ("hf_loop", 0, 0, lambda: {"tokens": native_greedy(model, ids, n, eos), "cycles": []}),
                ("hf_generate", 0, 0, lambda: {"tokens": hf_generate(), "cycles": []}),
            ] + [(f"spec", d, k, (lambda d=d, k=k: generate(model, ids, n, d, k, eos=eos))) for d, k in specs] + [
                (f"spec_dv{v}", d, k, (lambda d=d, k=k, h=h: generate(model, ids, n, d, k, eos=eos, draft_vocab=h)))
                for v, h in heads.items() for d, k in specs]
            for impl, d, k, fn in runs:
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                out, m = meter.run(fn, args.min_measure_seconds)
                toks = out["tokens"]
                cycles = out.get("cycles") or []
                passes = layer_passes(impl, d, k, layers, cycles, len(toks))
                rows.append({
                    "prompt_id": task["id"], "impl": impl, "config": f"d{d}_k{k}",
                    "prompt_tokens": len(ids), "tokens": len(toks), "match_ref": toks == ref,
                    "latency_s": m["latency_s"], "energy_j": m["energy_j"],
                    "ms_per_token": 1000 * m["latency_s"] / len(toks),
                    "j_per_token": None if m["energy_j"] is None else m["energy_j"] / len(toks),
                    "layer_passes": passes,
                    "drafted": sum(len(c.get("draft", ())) for c in cycles),
                    "accepted": sum(c.get("accepted", 0) for c in cycles),
                    "cycles": len(cycles),
                    "ms_per_layer_pass": 1000 * m["latency_s"] / passes if passes else None,
                    "gpu_clock_mhz_end": m.get("gpu_clock_mhz_end"),
                    "gpu_temp_c_end": m.get("gpu_temp_c_end"),
                    "t_start_unix": m.get("t_start_unix"), "t_end_unix": m.get("t_end_unix"),
                    **memory(),
                })
                print(json.dumps({k2: rows[-1].get(k2) for k2 in ("prompt_id", "impl", "config", "tokens",
                                                              "match_ref", "ms_per_token", "j_per_token",
                                                              "ms_per_layer_pass", "reserved_gb")}))
        meter_description = meter.describe()

    summary: Dict[str, Any] = {}
    for key in sorted({(r["impl"], r["config"]) for r in rows}):
        g = [r for r in rows if (r["impl"], r["config"]) == key]
        tok = sum(r["tokens"] for r in g)
        en = [r["energy_j"] for r in g]
        summary[f"{key[0]}:{key[1]}"] = {
            "requests": len(g), "tokens": tok, "all_match_ref": all(r["match_ref"] for r in g),
            "ms_per_token": 1000 * sum(r["latency_s"] for r in g) / tok,
            "j_per_token": None if None in en else sum(en) / tok,
            "ms_per_layer_pass": 1000 * sum(r["latency_s"] for r in g) / max(1, sum(r["layer_passes"] for r in g)),
            "max_reserved_gb": max(r.get("reserved_gb", 0) for r in g),
            "acceptance": (sum(r["accepted"] for r in g) / sum(r["drafted"] for r in g)
                           if sum(r["drafted"] for r in g) else None),
            "tokens_per_cycle": tok / sum(r["cycles"] for r in g) if sum(r["cycles"] for r in g) else None,
        }
    base = summary.get("engine:d0_k0", {}).get("ms_per_token")
    for v in summary.values():
        v["latency_vs_engine_ordinary"] = v["ms_per_token"] / base if base else None
    result = {"model": revision, "layers": layers, "device": args.device, "precision": args.precision,
              "tokens_cap": args.tokens, "summary": summary, "rows": rows, "meter": meter_description}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = [f"# Ordinary-decoding baseline check ({revision}, {layers} layers)", "",
             "| Implementation | Requests | ms/token | J/token | ms per layer pass | vs engine ordinary | Acceptance | Exact |",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    for name, v in summary.items():
        jt = "n/a" if v["j_per_token"] is None else f"{v['j_per_token']:.3f}"
        rel = "n/a" if v["latency_vs_engine_ordinary"] is None else f"{v['latency_vs_engine_ordinary']:.3f}"
        lines.append(f"| {name} | {v['requests']} | {v['ms_per_token']:.1f} | {jt} | "
                     f"{v['ms_per_layer_pass']:.2f} | {rel} | "
                     f"{'n/a' if v['acceptance'] is None else format(v['acceptance'], '.3f')} | {v['all_match_ref']} |")
    args.output.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
