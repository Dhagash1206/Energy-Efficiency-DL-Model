"""Fidelity check: our DEL port (del_policy.py) against the authors' released code.

Runs both on the same prompts, model and precision, greedy, EOS-only stopping
(the authors' generator has no task stop strings), and compares:
  * output tokens (both must equal native greedy),
  * acceptance rate (accepted drafts / drafted tokens),
  * tokens per layer (the authors' efficiency metric),
  * the chosen exit layers and draft lengths per round.

Needs a local clone of https://github.com/hoenza/DEL (no files from it are
copied into this repository; it is imported from the clone at run time).

    python scripts/del_fidelity.py --upstream D:/SEM5/DEL_upstream --prompts 6 --tokens 128 \
        --output hardware_aware_selective_feedback/results/review/del_fidelity.json
"""

import argparse
import json
import statistics
import sys
import time
import types
from collections import Counter
from pathlib import Path


def stub_optional_imports():
    # The released generator imports plotting/console modules it does not use for
    # greedy generation; stub them so the check needs no extra installs.
    for name in ("matplotlib", "matplotlib.pyplot", "colorama", "lxml", "lxml.html", "lxml.html.diff"):
        if name not in sys.modules:
            try:
                __import__(name)
            except ImportError:
                module = types.ModuleType(name)
                sys.modules[name] = module
    sys.modules["lxml.html.diff"].token = None
    colorama = sys.modules["colorama"]
    if not hasattr(colorama, "Fore"):
        colorama.Fore = types.SimpleNamespace(LIGHTMAGENTA_EX="", GREEN="")
        colorama.Style = types.SimpleNamespace(RESET_ALL="")


def rotary_shim(model):
    """The released code targets transformers 4.45, whose decoder layers computed
    rotary embeddings from position_ids themselves. In 4.50 the caller passes
    them; compute them the same way when the caller (upstream code) does not."""
    rotary = model.model.rotary_emb

    def wrap(layer):
        original = layer.forward

        def forward(hidden_states, *args, position_embeddings=None, position_ids=None, **kwargs):
            if position_embeddings is not None or position_ids is None:
                return original(hidden_states, *args, position_embeddings=position_embeddings,
                                position_ids=position_ids, **kwargs)
            # Upstream (4.45-style) call: rotary from position_ids, and the layer
            # returns (hidden_states, cache) when use_cache is set.
            kwargs.pop("padding_mask", None)
            out = original(hidden_states, *args, position_ids=position_ids,
                           position_embeddings=rotary(hidden_states, position_ids), **kwargs)
            if kwargs.get("use_cache"):
                return out[0], kwargs.get("past_key_value")
            return out

        layer.forward = forward

    for layer in model.model.layers:
        wrap(layer)


def ours_summary(output, layers):
    cycles = output["cycles"]
    drafted = sum(len(c["draft"]) for c in cycles)
    accepted = sum(c["accepted"] for c in cycles)
    cost = sum(c["tpl_depth"] * len(c["draft"]) + layers for c in cycles)
    return {
        "rounds": len(cycles),
        "acceptance_rate": accepted / drafted if drafted else 0.0,
        "tokens_per_layer": len(output["tokens"]) / cost if cost else 0.0,
        "exit_layers": [c["tpl_depth"] for c in cycles if c["draft"]],
        "draft_lengths": [len(c["draft"]) for c in cycles],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--split-config", type=Path, default=Path("configs/review_reduced.json"))
    parser.add_argument("--prompts", type=int, default=6)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", default="fp32")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    stub_optional_imports()
    sys.path.insert(0, str(args.upstream.resolve()))
    import torch
    from self_speculation.DEL_speculation_generator import DELSpeculativeGenerationStrategy
    from self_speculation.generator_base import GenerationConfig

    from hardware_aware_selective_feedback import protocol, run
    from hardware_aware_selective_feedback.del_policy import generate_del
    from hardware_aware_selective_feedback.engine import native_greedy

    cfg = protocol.SplitConfig(**json.loads(args.split_config.read_text(encoding="utf-8")))
    calib = protocol.load_dataset_splits(cfg)["calibration_prompts"]
    by_dataset = {}
    for t in calib:
        by_dataset.setdefault(t.get("dataset", ""), []).append(t)
    tasks = []
    while len(tasks) < args.prompts and any(by_dataset.values()):
        for rows in by_dataset.values():
            if rows and len(tasks) < args.prompts:
                tasks.append(rows.pop(0))

    model, tokenizer, revision = run.load_model(args.device, args.precision)
    layers = len(model.model.layers)
    rotary_shim(model)
    eos = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []

    strategy = DELSpeculativeGenerationStrategy()
    trace = []
    original_select = None

    rows = []
    for task in tasks:
        ids = tokenizer.encode(task.get("prompt") or task.get("text", ""), add_special_tokens=True)[:256]
        reference = native_greedy(model, ids, args.tokens, tuple(eos))

        start = time.perf_counter()
        ours = generate_del(model, ids, args.tokens, eos=tuple(eos))
        ours_s = time.perf_counter() - start

        # Record the authors' (exit layer, draft length) choice before every round.
        trace.clear()
        from self_speculation import DEL as del_module

        if original_select is None:
            original_select = del_module.DEL.select_optimal_exit_and_gamma

            def recording_select(self):
                original_select(self)
                trace.append((self.current_exit_layer, self.current_gamma))

            del_module.DEL.select_optimal_exit_and_gamma = recording_select
        start = time.perf_counter()
        with torch.inference_mode():
            result = strategy.generate_token_ids(
                model=model,
                input_ids=ids,
                eos_token_ids=eos,
                generation_config=GenerationConfig(max_steps=args.tokens, sample=False),
            )
        theirs_s = time.perf_counter() - start
        theirs_tokens = list(result.predicted_tokens)
        # Our port keeps EOS in the output; the released generator removes it.
        ours_tokens = [t for t in ours["tokens"] if t not in eos]
        ref_tokens = [t for t in reference if t not in eos]

        def first_diff(a, b):
            return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                        None if len(a) == len(b) else min(len(a), len(b)))

        # The released loop can overshoot max_steps by up to one round; compare
        # the first `tokens` outputs as well as the full lists.
        theirs_capped = theirs_tokens[: args.tokens]
        mine = ours_summary(ours, layers)
        rows.append({
            "prompt_id": task["id"],
            "dataset": task.get("dataset", ""),
            "reference_tokens": len(ref_tokens),
            "ours_equals_greedy": ours_tokens == ref_tokens,
            "upstream_equals_greedy": theirs_tokens == ref_tokens,
            "ours_equals_upstream": ours_tokens == theirs_tokens,
            "upstream_capped_equals_greedy": theirs_capped == ref_tokens,
            "lengths": {"reference": len(ref_tokens), "ours": len(ours_tokens),
                        "upstream": len(theirs_tokens)},
            "first_divergence": {"ours_vs_greedy": first_diff(ours_tokens, ref_tokens),
                                 "upstream_vs_greedy": first_diff(theirs_tokens, ref_tokens)},
            "ours": {**mine, "seconds": ours_s},
            "upstream": {
                "acceptance_rate": result.acceptance_rate,
                "tokens_per_layer": result.tokens_per_layer,
                "exit_layers": [layer for layer, gamma in trace if gamma > 0],
                "draft_lengths": [gamma for _, gamma in trace],
                "seconds": theirs_s,
            },
        })
        print(json.dumps({k: rows[-1][k] for k in ("prompt_id", "ours_equals_greedy",
                                                   "upstream_equals_greedy", "upstream_capped_equals_greedy",
                                                   "lengths", "first_divergence")}
                         | {"acc_ours": round(mine["acceptance_rate"], 3),
                            "acc_upstream": round(result.acceptance_rate, 3),
                            "tpl_ours": round(mine["tokens_per_layer"], 4),
                            "tpl_upstream": round(result.tokens_per_layer, 4)}), flush=True)

    def mean(key, side):
        return statistics.mean(r[side][key] for r in rows)

    def modal(side, key):
        values = [v for r in rows for v in r[side][key]]
        return Counter(values).most_common(3)

    summary = {
        "prompts": len(rows),
        "ours_equals_greedy": sum(r["ours_equals_greedy"] for r in rows),
        "upstream_equals_greedy": sum(r["upstream_equals_greedy"] for r in rows),
        "ours_equals_upstream": sum(r["ours_equals_upstream"] for r in rows),
        "upstream_capped_equals_greedy": sum(r["upstream_capped_equals_greedy"] for r in rows),
        "acceptance_rate": {"ours": mean("acceptance_rate", "ours"),
                            "upstream": mean("acceptance_rate", "upstream")},
        "tokens_per_layer": {"ours": mean("tokens_per_layer", "ours"),
                             "upstream": mean("tokens_per_layer", "upstream")},
        "most_common_exit_layers": {"ours": modal("ours", "exit_layers"),
                                    "upstream": modal("upstream", "exit_layers")},
        "seconds": {"ours": mean("seconds", "ours"), "upstream": mean("seconds", "upstream")},
    }
    report = {"model_revision": revision, "device": args.device, "precision": args.precision,
              "tokens": args.tokens, "split_config": str(args.split_config),
              "upstream": "https://github.com/hoenza/DEL", "summary": summary, "rows": rows}
    try:
        import subprocess
        report["upstream_commit"] = subprocess.check_output(
            ["git", "-C", str(args.upstream), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        pass
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
