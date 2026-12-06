"""Fair baseline selection, fixed action sweep, and frozen policy serialization.

Phase P4: Selects the single best fixed configuration on development data only,
records tuning costs, freezes the winner to prevent held-out leakage, preserves
named anchors (d4/k3, d8/k3, d12/k3), and includes competitive upstream baselines.
"""

import datetime
import json
import statistics
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from hardware_aware_selective_feedback.engine import generate, native_greedy
from hardware_aware_selective_feedback.measurement import Meter
from hardware_aware_selective_feedback.selector import Action

NAMED_ANCHORS = {
    (4, 3): "fixed_d4_k3",
    (8, 3): "fixed_d8_k3",
    (12, 3): "fixed_d12_k3",
    (0, 0): "ordinary",
}


@dataclass
class SweepCandidateResult:
    depth: int
    draft_length: int
    name: str
    is_anchor: bool
    runs: int
    greedy_mismatches: int
    all_greedy_match: bool
    metric_value: Optional[float]
    latency_s_per_token: Optional[float]
    energy_j_per_token: Optional[float]


def select_best_fixed_baseline(
    sweep_results: List[Dict[str, Any]],
    objective: str = "energy_j_per_token",
) -> Dict[str, Any]:
    """Select the best valid fixed action from development evaluation rows/aggregates.

    Configurations with any greedy mismatch are strictly disqualified from selection.
    """
    candidates: List[SweepCandidateResult] = []
    total_tuning_energy_j = 0.0
    total_tuning_time_s = 0.0

    for item in sweep_results:
        d = item.get("depth", 0)
        k = item.get("draft_length", 0)
        mismatches = item.get("greedy_mismatches", 0)
        runs = item.get("runs", 0)

        lat_per_tok = item.get("latency_s_per_token")
        energy_per_tok = item.get("energy_j_per_token")

        if item.get("total_energy_j"):
            total_tuning_energy_j += item["total_energy_j"]
        if item.get("total_latency_s"):
            total_tuning_time_s += item["total_latency_s"]

        val = energy_per_tok if objective == "energy_j_per_token" else lat_per_tok
        is_anchor = (d, k) in NAMED_ANCHORS
        name = NAMED_ANCHORS.get((d, k), f"fixed_d{d}_k{k}")

        candidates.append(
            SweepCandidateResult(
                depth=d,
                draft_length=k,
                name=name,
                is_anchor=is_anchor,
                runs=runs,
                greedy_mismatches=mismatches,
                all_greedy_match=(mismatches == 0),
                metric_value=val,
                latency_s_per_token=lat_per_tok,
                energy_j_per_token=energy_per_tok,
            )
        )

    # Disqualify any candidate that had mismatches
    valid_candidates = [c for c in candidates if c.all_greedy_match and c.metric_value is not None]
    if not valid_candidates:
        raise ValueError("No valid candidate satisfied exact-output match on development data")

    # Select candidate minimizing the specified objective
    valid_candidates.sort(key=lambda c: c.metric_value)
    winner = valid_candidates[0]

    anchor_entries = {c.name: asdict(c) for c in candidates if c.is_anchor}

    manifest = {
        "frozen_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "selection_objective": objective,
        "chosen_fixed_action": {
            "depth": winner.depth,
            "draft_length": winner.draft_length,
            "name": winner.name,
            "metric_value": winner.metric_value,
        },
        "development_tuning_cost": {
            "total_tuning_energy_j": total_tuning_energy_j,
            "total_tuning_time_s": total_tuning_time_s,
            "candidates_evaluated": len(candidates),
        },
        "anchors": anchor_entries,
        "all_candidates": [
            asdict(c) for c in sorted(candidates, key=lambda x: (x.metric_value or float("inf")))
        ],
    }

    return manifest


def save_frozen_baseline(manifest: Dict[str, Any], output_path: Path):
    """Save the serialized frozen baseline configuration to disk."""
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def load_frozen_baseline(path: Path) -> Dict[str, Any]:
    """Load a previously frozen baseline configuration."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Frozen baseline file {p} does not exist")
    return json.loads(p.read_text(encoding="utf-8"))


def run_development_baseline_sweep(
    model: torch.nn.Module,
    tokenizer: Any,
    calibration_tasks: List[Dict[str, Any]],
    meter: Meter,
    depths: Sequence[int] = (4, 8, 12),
    lengths: Sequence[int] = (1, 2, 3, 4),
    tokens: int = 128,
    repeats: int = 1,
    objective: str = "energy_j_per_token",
    task_stops: bool = False,
    min_seconds: float = 0.0,
    seed: int = 42,
    actions: Optional[Sequence[Tuple[int, int]]] = None,
    select: bool = True,
    max_prompt_tokens: int = 256,
    keep_completions: bool = False,
    ordinary_impl: str = "engine",
    draft_vocab: Any = None,
    model_k: Sequence[Tuple[int, int]] = (),
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Execute fixed configuration sweep on development/calibration prompts only.

    Validates token exactness against native greedy reference and measures latency + energy.
    `model_k` lists (depth, max_k) actions that choose k per cycle (engine `_model_k`); they are
    recorded with draft_length "m<max_k>".
    """
    model_k = {tuple(a) for a in model_k}
    eos_id = tokenizer.eos_token_id or 128001
    eos = (eos_id,)

    # Candidate actions: ordinary (0, 0) + (d, k) for d in depths for k in lengths
    if actions is not None:
        actions = [Action(d, k) for d, k in actions]
    else:
        actions = [Action(0, 0)] + [Action(d, k) for d in depths for k in lengths]
    num_layers = (
        len(model.model.layers)
        if hasattr(model, "model") and hasattr(model.model, "layers")
        else 16
    )
    for a in actions:
        if a.depth >= num_layers:
            raise ValueError(
                f"Draft depth {a.depth} must be strictly below layer count {num_layers}"
            )

    sweep_records: List[Dict[str, Any]] = []
    stops = None
    if task_stops:
        from hardware_aware_selective_feedback.run import task_stop_criteria

        stops = task_stop_criteria

    from hardware_aware_selective_feedback.run import TASK_STOP_STRINGS
    from hardware_aware_selective_feedback.stopping import visible_text

    # Encode calibration tasks and generate reference tokens
    task_prompts = []
    for t in calibration_tasks:
        p_text = t.get("prompt") or t.get("text", "")
        p_ids = tokenizer.encode(p_text, add_special_tokens=True)[:max_prompt_tokens]
        criteria = stops(t.get("dataset", ""), eos, tokens) if stops else None
        ref_tokens = native_greedy(
            model, p_ids, limit=tokens, eos=eos, stop_criteria=criteria,
            tokenizer=tokenizer if stops else None,
        )
        task_prompts.append({"task_id": t["id"], "dataset": t.get("dataset", ""), "ids": p_ids,
                             "ref": ref_tokens, "stop": criteria})

    # Per (action, repeat) accumulators. Actions are shuffled for every
    # (repeat, prompt) so no configuration systematically runs hotter or later.
    acc = {
        (a, r): {"tokens": 0, "lat": 0.0, "energy": 0.0 if meter.available else None,
                 "runs": 0, "mismatches": 0, "requests": []}
        for a in actions for r in range(repeats)
    }
    rng = random.Random(seed)
    for repeat in range(repeats):
        for task_info in task_prompts:
            order = list(actions)
            rng.shuffle(order)
            for action in order:
                if ordinary_impl == "hf" and action.depth == 0:
                    # Ordinary decoding through the model's own forward and cache
                    # (native_greedy), with the same stop rule as every other config.
                    request = lambda: {"tokens": native_greedy(
                        model, task_info["ids"], limit=tokens, eos=eos,
                        stop_criteria=task_info["stop"], tokenizer=tokenizer if stops else None,
                    ), "cycles": []}
                else:
                    request = lambda: generate(
                        model,
                        task_info["ids"],
                        tokens,
                        action.depth,
                        action.length,
                        eos=eos,
                        stop_criteria=task_info["stop"],
                        tokenizer=tokenizer if stops else None,
                        draft_vocab=draft_vocab,
                        adaptive_drafts="model" if action.key in model_k else False,
                    )
                output, measured = meter.run(request, min_seconds)
                cell = acc[(action, repeat)]
                cell["runs"] += 1
                cell["tokens"] += len(output["tokens"])
                cell["lat"] += measured["latency_s"]
                if cell["energy"] is not None and measured.get("energy_j") is not None:
                    cell["energy"] += measured["energy_j"]
                if output["tokens"] != task_info["ref"]:
                    cell["mismatches"] += 1
                cycles = output.get("cycles") or []
                cell["requests"].append({
                    "prompt_id": task_info["task_id"],
                    "dataset": task_info["dataset"],
                    "repeat": repeat,
                    "energy_j": measured.get("energy_j"),
                    "latency_s": measured["latency_s"],
                    "cpu_energy_j": measured.get("secondary_energy_j"),
                    "gpu_temp_c_end": measured.get("gpu_temp_c_end"),
                    "gpu_clock_mhz": measured.get("gpu_clock_mhz_end"),
                    "generated_tokens": len(output["tokens"]),
                    "dynamic_energy_j": measured.get("dynamic_energy_j"),
                    "hit_token_limit": len(output["tokens"]) >= tokens,
                    "t_start_unix": measured.get("t_start_unix"),
                    "t_end_unix": measured.get("t_end_unix"),
                    **({"completion": visible_text(output["tokens"], tokenizer, TASK_STOP_STRINGS.get(task_info["dataset"], ()))}
                       if keep_completions and repeat == 0 else {}),
                    "prompt_tokens": len(task_info["ids"]),
                    "cycles": len(cycles),
                    "drafted_tokens": sum(len(c.get("draft", ())) for c in cycles),
                    "accepted_drafts": sum(c.get("accepted", 0) for c in cycles),
                    "greedy_match": output["tokens"] == task_info["ref"],
                    # Kept only for mismatches, so failures can be diagnosed offline.
                    **({} if output["tokens"] == task_info["ref"] else {
                        "output_tokens": output["tokens"],
                        "reference_tokens": task_info["ref"],
                    }),
                })

    for action in actions:
        cells = [acc[(action, r)] for r in range(repeats)]
        total_gen_tokens = sum(c["tokens"] for c in cells)
        total_lat = sum(c["lat"] for c in cells)
        total_energy = (
            sum(c["energy"] for c in cells) if all(c["energy"] is not None for c in cells) else None
        )
        per_repeat = [
            c["energy"] / c["tokens"] for c in cells if c["energy"] is not None and c["tokens"]
        ]
        sweep_records.append(
            {
                "depth": action.depth,
                "draft_length": f"m{action.length}" if action.key in model_k else action.length,
                "runs": sum(c["runs"] for c in cells),
                "repeats": repeats,
                "greedy_mismatches": sum(c["mismatches"] for c in cells),
                "latency_s_per_token": total_lat / total_gen_tokens if total_gen_tokens else 0.0,
                "energy_j_per_token": (
                    total_energy / total_gen_tokens
                    if total_energy is not None and total_gen_tokens
                    else None
                ),
                "energy_j_per_token_by_repeat": per_repeat,
                "energy_j_per_token_sd": statistics.stdev(per_repeat) if len(per_repeat) > 1 else None,
                "total_energy_j": total_energy,
                "total_latency_s": total_lat,
                "total_generated_tokens": total_gen_tokens,
                "requests": [req for c in cells for req in c["requests"]],
            }
        )

    if not select:
        # Micro-calibration only needs the records; the winner comes from the model.
        return None, sweep_records
    manifest = select_best_fixed_baseline(sweep_records, objective=objective)
    return manifest, sweep_records


def markdown_p4_report(manifest: Dict[str, Any], sweep_records: List[Dict[str, Any]]) -> str:
    """Generate Markdown report summarizing Phase P4 fixed baseline selection."""
    lines = [
        "# Phase P4: Development Fixed Baseline Sweep & Selection",
        "",
        f"- **Frozen At (UTC):** `{manifest['frozen_at_utc']}`",
        f"- **Selection Objective:** `{manifest['selection_objective']}`",
        f"- **Winning Action:** `{manifest['chosen_fixed_action']['name']}` (depth={manifest['chosen_fixed_action']['depth']}, draft_length={manifest['chosen_fixed_action']['draft_length']})",
        f"- **Winner Metric:** `{manifest['chosen_fixed_action']['metric_value']}`",
        f"- **Candidates Evaluated:** {manifest['development_tuning_cost']['candidates_evaluated']}",
        f"- **Total Tuning Energy:** {manifest['development_tuning_cost']['total_tuning_energy_j']:.4f} J",
        f"- **Total Tuning Time:** {manifest['development_tuning_cost']['total_tuning_time_s']:.2f} s",
        "",
        "## Evaluated Candidates",
        "",
        "| Candidate | Depth | Draft Length | Runs | Mismatches | Latency (s/tok) | Energy (J/tok) | SD across repeats | Valid Winner |",
        "|---|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for c in sorted(
        sweep_records,
        key=lambda x: (
            x.get("energy_j_per_token") if x.get("energy_j_per_token") is not None else float("inf")
        ),
    ):
        d = c["depth"]
        k = c["draft_length"]
        name = NAMED_ANCHORS.get((d, k), f"fixed_d{d}_k{k}")
        valid = "Yes" if c["greedy_mismatches"] == 0 else "DISQUALIFIED"
        e_str = (
            f"{c['energy_j_per_token']:.6f}" if c.get("energy_j_per_token") is not None else "N/A"
        )
        l_str = (
            f"{c['latency_s_per_token']:.6f}" if c.get("latency_s_per_token") is not None else "N/A"
        )
        sd = c.get("energy_j_per_token_sd")
        sd_str = f"{sd:.4f}" if sd is not None else "n/a"
        lines.append(
            f"| `{name}` | {d} | {k} | {c['runs']} | {c['greedy_mismatches']} | {l_str} | {e_str} | {sd_str} | {valid} |"
        )
    return "\n".join(lines) + "\n"


def main():
    import argparse
    from hardware_aware_selective_feedback import protocol, run, run_manifest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-config", type=Path, default=Path("configs/tiny_dev.json"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", default="fp16")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--depths", type=int, nargs="+", default=[4, 8, 12])
    parser.add_argument("--lengths", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--task-stops", action="store_true",
                        help="Apply task stop strings to reference and candidates (see run.py).")
    parser.add_argument("--min-measure-seconds", type=float, default=1.0,
                        help="Repeat each request until this window elapses (NVML resolution).")
    parser.add_argument("--objective", default="energy_j_per_token")
    parser.add_argument("--split", choices=("calibration", "test"), default="calibration",
                        help="Prompts to run. 'test' evaluates fixed configs on the held-out split "
                        "(exploratory runs only; never used for selection).")
    parser.add_argument("--max-prompt-tokens", type=int, default=256,
                        help="Prompt truncation (256 as in the development sweeps; use 2048 for "
                        "held-out GSM8K, whose few-shot prompts are ~800 tokens).")
    parser.add_argument("--idle-seconds", type=float, default=0.0,
                        help="Measure idle power first so requests carry dynamic energy.")
    parser.add_argument("--idle-samples", type=int, default=3)
    parser.add_argument("--ordinary-impl", choices=("engine", "hf"), default="engine",
                        help="d0_k0 through engine.generate (default, as in every earlier sweep) "
                        "or through the model's own forward/cache (native_greedy); see diag_ordinary.")
    parser.add_argument("--draft-vocab", type=int, default=None,
                        help="Draft over a reduced vocabulary of this size (draft_vocab.py), "
                             "chosen from calibration prompt tokens; verification is unchanged")
    parser.add_argument("--configs", nargs="+", default=None,
                        help="Explicit configs as d4_k1 d0_k0 ... (overrides --depths/--lengths).")
    parser.add_argument("--quantize", choices=("int4", "int8"), default=None,
                        help="bitsandbytes weight quantisation (CUDA only); study B2.")
    parser.add_argument("--gpu-clock-mhz", type=int, default=None,
                        help="Lock the NVIDIA graphics clock (admin); study B1.")
    parser.add_argument("--gpu-power-limit-w", type=float, default=None,
                        help="Cap NVIDIA board power (admin); study B1.")
    parser.add_argument("--energy-source", default="auto",
                        choices=("auto", "none", "nvml", "rapl", "emi", "file"))
    parser.add_argument("--cpu-energy-source", choices=("none", "emi", "rapl"), default="none",
                        help="Also record host CPU-package energy over the same window.")
    parser.add_argument(
        "--output-frozen",
        type=Path,
        default=Path("data_splits/frozen_fixed_baseline.json"),
    )
    parser.add_argument(
        "--output-report",
        type=Path,
        default=Path(
            "hardware_aware_selective_feedback/results/publication/p4_baseline_sweep.json"
        ),
    )
    args = parser.parse_args()

    # Held-out runs are measurement only: nothing is selected or frozen from them, and
    # mismatches are recorded per request instead of disqualifying configurations.
    select = args.split != "test"
    if select:
        run_manifest.assert_unique_output_path(args.output_frozen)
    run_manifest.assert_unique_output_path(args.output_report)

    cfg_data = json.loads(args.split_config.read_text(encoding="utf-8"))
    cfg = protocol.SplitConfig(**cfg_data)
    splits = protocol.load_dataset_splits(cfg)
    calib_tasks = splits["test_prompts" if args.split == "test" else "calibration_prompts"]

    model, tokenizer, _ = run.load_model(
        device=args.device, precision=args.precision, quantize=args.quantize
    )
    head = None
    if args.draft_vocab:
        from hardware_aware_selective_feedback import draft_vocab

        seen = set()
        for t in splits["calibration_prompts"]:  # calibration data only, never held-out
            seen.update(tokenizer.encode(t.get("prompt") or t.get("text", "")))
        head = draft_vocab.build(model, seen, args.draft_vocab,
                                 always=(tokenizer.eos_token_id or 128001,))
    actions, model_k = None, []
    if args.configs:
        # "d4_k3" = fixed k; "d4_km6" = k chosen per cycle by the cost model, at most 6.
        actions = []
        for c in args.configs:
            d, k = c.lstrip("d").split("_k")
            if k.startswith("m"):
                model_k.append((int(d), int(k[1:])))
                k = k[1:]
            actions.append((int(d), int(k)))
        if len(set(actions)) != len(actions):
            parser.error("a fixed d_k and a model-chosen d_km config with the same numbers cannot share a run")

    from hardware_aware_selective_feedback.gpu_clocks import pinned_gpu

    with Meter(args.device, args.energy_source) as meter, pinned_gpu(
        args.gpu_clock_mhz, args.gpu_power_limit_w
    ) as gpu_settings:
        if args.cpu_energy_source != "none":
            meter.secondary = Meter("cpu", args.cpu_energy_source)
        if args.idle_seconds and meter.available:
            meter.calibrate_idle(args.idle_seconds, args.idle_samples)
        manifest, sweep_records = run_development_baseline_sweep(
            model=model,
            tokenizer=tokenizer,
            calibration_tasks=calib_tasks,
            meter=meter,
            depths=args.depths,
            lengths=args.lengths,
            tokens=args.tokens,
            repeats=args.repeats,
            objective=args.objective,
            task_stops=args.task_stops,
            min_seconds=args.min_measure_seconds,
            actions=actions,
            max_prompt_tokens=args.max_prompt_tokens,
            keep_completions=args.split == "test",
            ordinary_impl=args.ordinary_impl,
            draft_vocab=head,
            model_k=model_k,
            select=select,
        )
        meter_description = meter.describe()

    if manifest is not None:
        save_frozen_baseline(manifest, args.output_frozen)

    # Save full sweep publication report
    report = {
        "frozen_baseline": manifest,
        "sweep_records": sweep_records,
        "gpu_settings": gpu_settings,
        "meter": meter_description,
        "environment_provenance": run_manifest.get_environment_provenance(),
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if manifest is not None:
        md = markdown_p4_report(manifest, sweep_records)
        args.output_report.with_suffix(".md").write_text(md, encoding="utf-8")
    print(
        json.dumps(
            {
                "frozen_output": str(args.output_frozen) if manifest is not None else None,
                "report_output": str(args.output_report),
                "winner": manifest["chosen_fixed_action"] if manifest is not None else None,
            }
        )
    )


if __name__ == "__main__":
    main()
