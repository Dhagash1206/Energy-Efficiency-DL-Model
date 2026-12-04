"""Measurement-boundary study: GPU board vs CPU package vs whole laptop (battery).

Each policy decodes the *same* block of held-out prompts while the laptop runs
on battery. Three nested boundaries are recorded over the same work:

    GPU board   NVML cumulative counter, summed over requests
    CPU package Windows EMI counter (secondary meter), summed over requests
    Whole laptop battery pack energy over the block (battery_meter.py),
                both integrated discharge rate and capacity delta

Blocks run in randomised policy order for `--rounds` rounds, with an idle block
(no inference, same duration budget) to estimate platform idle power. The
question: do savings and the ranking of policies survive when the boundary
widens from the GPU to the whole machine?

Run unplugged, display brightness fixed, no other apps, starting above ~80% charge.
NVIDIA laptops lower GPU power limits on battery; actual clocks are logged.
"""

import argparse
import json
import random
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List

from hardware_aware_selective_feedback import protocol, run
from hardware_aware_selective_feedback.battery_meter import Battery, BatteryBlock
from hardware_aware_selective_feedback.del_policy import DELConfig, generate_del
from hardware_aware_selective_feedback.measurement import Meter
from hardware_aware_selective_feedback.selector import Action, CostBandit, Selector

POLICIES = ("ordinary", "fixed", "fixed_d12_k3", "dynamic_k", "bandit", "del")


def summarize(blocks: List[Dict[str, Any]]) -> Dict[str, Any]:
    idle = [b for b in blocks if b["policy"] == "idle"]
    idle_w = statistics.fmean(b["battery"]["integrated_j"] / b["battery"]["seconds"] for b in idle) if idle else None
    out = {"idle_power_w": idle_w, "policies": {}}
    for policy in sorted({b["policy"] for b in blocks} - {"idle"}):
        group = [b for b in blocks if b["policy"] == policy]
        tokens = sum(b["tokens"] for b in group)
        seconds = sum(b["battery"]["seconds"] for b in group)
        entry = {
            "blocks": len(group),
            "tokens": tokens,
            "seconds": seconds,
            "gpu_j_per_token": sum(b["gpu_j"] for b in group) / tokens,
            "cpu_j_per_token": (sum(b["cpu_j"] for b in group) / tokens
                                if all(b["cpu_j"] is not None for b in group) else None),
            "laptop_j_per_token": sum(b["battery"]["integrated_j"] for b in group) / tokens,
            "laptop_capacity_j_per_token": (
                sum(b["battery"]["capacity_delta_j"] for b in group) / tokens
                if all(b["battery"]["capacity_delta_j"] is not None for b in group) else None),
            "mean_laptop_power_w": sum(b["battery"]["integrated_j"] for b in group) / seconds,
            "mean_gpu_clock_mhz": statistics.fmean(b["mean_gpu_clock_mhz"] for b in group
                                                   if b["mean_gpu_clock_mhz"]) if any(
                b["mean_gpu_clock_mhz"] for b in group) else None,
            "per_block_laptop_j": [b["battery"]["integrated_j"] for b in group],
        }
        if idle_w is not None:
            entry["laptop_minus_idle_j_per_token"] = (
                sum(b["battery"]["integrated_j"] - idle_w * b["battery"]["seconds"] for b in group) / tokens
            )
        out["policies"][policy] = entry
    base = out["policies"].get("ordinary")
    if base:
        for entry in out["policies"].values():
            for key in ("gpu_j_per_token", "cpu_j_per_token", "laptop_j_per_token",
                        "laptop_minus_idle_j_per_token"):
                if entry.get(key) is not None and base.get(key):
                    entry["saving_vs_ordinary_" + key] = 1 - entry[key] / base[key]
    return out


def markdown(summary: Dict[str, Any]) -> str:
    lines = [
        "# Measurement-boundary study (same work per policy, on battery)",
        "",
        f"Idle laptop power on battery: "
        + ("n/a" if summary["idle_power_w"] is None else f"{summary['idle_power_w']:.2f} W"),
        "",
        "| Policy | Blocks | GPU J/tok | CPU J/tok | Laptop J/tok | Laptop-idle J/tok | Saving vs ordinary (GPU / laptop) | Mean laptop W | GPU MHz |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|",
    ]

    def f(x, spec=".4f"):
        return "n/a" if x is None else format(x, spec)

    for p, e in summary["policies"].items():
        lines.append(
            f"| {p} | {e['blocks']} | {f(e['gpu_j_per_token'])} | {f(e.get('cpu_j_per_token'))} | "
            f"{f(e['laptop_j_per_token'])} | {f(e.get('laptop_minus_idle_j_per_token'))} | "
            f"{f(e.get('saving_vs_ordinary_gpu_j_per_token'), '+.1%')} / "
            f"{f(e.get('saving_vs_ordinary_laptop_j_per_token'), '+.1%')} | "
            f"{f(e['mean_laptop_power_w'], '.1f')} | {f(e.get('mean_gpu_clock_mhz'), '.0f')} |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-config", type=Path, required=True)
    parser.add_argument("--block-prompts", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--policies", nargs="+", default=list(POLICIES))
    parser.add_argument("--frozen", default="d4_k1")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", default="fp16")
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--cpu-energy-source", choices=("none", "emi", "rapl"), default="emi")
    parser.add_argument("--idle-seconds", type=float, default=120.0)
    parser.add_argument("--settle-seconds", type=float, default=20.0)
    parser.add_argument("--min-capacity-fraction", type=float, default=0.45,
                        help="Stop once remaining charge falls below this fraction of the charge "
                        "at the start (rate readings get non-linear near empty).")
    parser.add_argument("--allow-ac", action="store_true", help="Testing only: do not require battery.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused --output path")

    battery = Battery()
    if battery.status()["power_online"] and not args.allow_ac:
        parser.error("Unplug the charger first (whole-laptop boundary is measured from the battery)")
    cfg = protocol.SplitConfig(**json.loads(args.split_config.read_text(encoding="utf-8")))
    prompts = protocol.load_dataset_splits(cfg)["test_prompts"][: args.block_prompts]
    model, tokenizer, revision = run.load_model(args.device, args.precision)
    eos = (tokenizer.eos_token_id,) if tokenizer.eos_token_id is not None else ()
    for p in prompts:
        p["ids"] = tokenizer.encode(p["text"], add_special_tokens=True)
        p["stop"] = run.task_stop_criteria(p["dataset"], eos, args.tokens)
    depth, length = (int(x) for x in args.frozen.lstrip("d").split("_k"))
    frozen = Action(depth, length)

    meter = Meter(args.device)
    if args.cpu_energy_source != "none":
        meter.secondary = Meter("cpu", args.cpu_energy_source)
    bandit = CostBandit(Selector().arms, objective="energy")

    def request(policy, prompt):
        if policy == "del":
            return meter.run(lambda: generate_del(model, prompt["ids"], args.tokens, eos, DELConfig(),
                                                  stop_criteria=prompt["stop"], tokenizer=tokenizer))
        action = {
            "ordinary": Action(), "fixed": frozen, "fixed_d12_k3": Action(12, 3),
            "dynamic_k": Action(frozen.depth, 4),
        }.get(policy) or bandit.choose()
        output, measured = run.run_one(
            model, meter, prompt["ids"], args.tokens, action, eos, None,
            adaptive_drafts=policy == "dynamic_k", stop_on_mismatch=False,
            stop_criteria=prompt["stop"], tokenizer=tokenizer,
        )
        if policy == "bandit":
            bandit.update(action, measured, output)
        return output, measured

    # Warm-up (kernels, allocator) and bandit warm start, outside any block.
    for arm in bandit.arms:
        output, measured = run.run_one(model, meter, prompts[0]["ids"], args.tokens, arm, eos, None,
                                       stop_on_mismatch=False, stop_criteria=prompts[0]["stop"],
                                       tokenizer=tokenizer)
        bandit.update(arm, measured, output)

    start_capacity = battery.status()["capacity_mwh"]
    rng = random.Random(args.seed)
    blocks = []
    for round_index in range(args.rounds):
        order = list(args.policies) + ["idle"]
        rng.shuffle(order)
        for policy in order:
            status = battery.status()
            if status["capacity_mwh"] and start_capacity and \
                    status["capacity_mwh"] < args.min_capacity_fraction * start_capacity:
                print("Battery low; stopping early", flush=True)
                break
            time.sleep(args.settle_seconds)
            gpu_j = cpu_j = 0.0
            tokens, clocks = 0, []
            with BatteryBlock(require_unplugged=not args.allow_ac) as block:
                if policy == "idle":
                    time.sleep(args.idle_seconds)
                else:
                    for prompt in prompts:
                        output, measured = request(policy, prompt)
                        tokens += len(output["tokens"])
                        gpu_j += measured.get("energy_j") or 0.0
                        cpu = measured.get("secondary_energy_j")
                        cpu_j = None if cpu is None or cpu_j is None else cpu_j + cpu
                        if measured.get("gpu_clock_mhz_end"):
                            clocks.append(measured["gpu_clock_mhz_end"])
            blocks.append({
                "round": round_index, "policy": policy, "tokens": tokens, "gpu_j": gpu_j,
                "cpu_j": cpu_j, "battery": block.result,
                "mean_gpu_clock_mhz": statistics.fmean(clocks) if clocks else None,
            })
            print(f"round {round_index} {policy}: {block.result['seconds']:.0f}s "
                  f"{block.result['integrated_j']:.0f} J laptop, {gpu_j:.0f} J GPU", flush=True)
    meter.close()
    summary = summarize(blocks)
    report = {"blocks": blocks, "summary": summary, "prompts": [p["id"] for p in prompts],
              "revision": revision,
              "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.output.with_suffix(".md").write_text(markdown(summary), encoding="utf-8")
    print(json.dumps({"output": str(args.output)}))


if __name__ == "__main__":
    main()
