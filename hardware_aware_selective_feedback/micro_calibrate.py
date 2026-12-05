"""Zero-sweep configuration selection: measure briefly, predict, skip the sweep.

A full development sweep runs every (depth, draft length) configuration on
every calibration prompt (13 configs x prompts x repeats). Instead, run a few
six *design* configurations that make the energy model identifiable (ordinary,
two draft lengths at depths 4 and 12, one at depth 8), fit the per-pass costs and per-depth
acceptance, and predict the best configuration over the whole grid.

GPU mode (writes a sweep-format report with per-request records):
    python -m hardware_aware_selective_feedback.micro_calibrate \
        --split-config configs/review_heldout.json --prompts 6 --device cuda \
        --precision fp16 --tokens 256 --task-stops --output OUT/micro.json

Offline mode (score a micro report against a full sweep, no GPU):
    python -m hardware_aware_selective_feedback.micro_calibrate \
        --score OUT/micro.json --against OUT/p4_sweep.json --output OUT/micro_vs_sweep.json

Scored on the full sweep's measurements: regret (J/token of the predicted config
minus the sweep winner), calibration energy vs sweep energy, and break-even
request count where the saved tuning energy is repaid.
"""

import argparse
import json
import statistics
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from hardware_aware_selective_feedback import energy_model

# Two draft lengths at the shallowest and deepest exit separate the per-position
# cost from the draft-depth cost; one middle depth anchors alpha(8). On
# synthetic data this design matched the full-sweep winner at ~6% of its energy,
# where a 4-config design (one length per depth) sometimes missed by ~4%.
DESIGN = ((0, 0), (4, 1), (4, 3), (8, 2), (12, 1), (12, 4))
GRID = tuple((d, k) for d in (4, 8, 12) for k in (1, 2, 3, 4))


def total_cost(report: Dict[str, Any]) -> Tuple[float, float]:
    energy = latency = 0.0
    for record in report.get("sweep_records", []):
        for req in record.get("requests", []):
            energy += req.get("energy_j") or 0.0
            latency += req.get("latency_s") or 0.0
    return energy, latency


def predict(report: Dict[str, Any], layers: int = 16, grid: Sequence = GRID) -> Dict[str, Any]:
    rows = energy_model.load_requests(report)
    coef = energy_model.fit(rows, layers)
    alphas = energy_model.alphas_by_depth(rows)
    prompt_tokens = statistics.fmean(r.get("prompt_tokens", 0) for r in rows)
    tokens = statistics.fmean(r["generated_tokens"] for r in rows)
    predictions = {}
    for d, k in list(grid) + [(0, 0)]:
        if d and d not in alphas:
            continue
        predictions[f"d{d}_k{k}"] = energy_model.predicted_j_per_token(
            coef, d, k, alphas.get(d, 0.0), layers, prompt_tokens, tokens
        )
    best = min(predictions, key=predictions.get)
    energy, latency = total_cost(report)
    return {
        "coefficients": dict(zip(energy_model.FEATURES, map(float, coef))),
        "alpha_by_depth": alphas,
        "predicted_j_per_token": predictions,
        "predicted_best": best,
        "calibration_energy_j": energy,
        "calibration_time_s": latency,
        "calibration_requests": len(rows),
    }


def sweep_j_per_token(sweep: Dict[str, Any], strict: bool = True) -> Dict[str, float]:
    return {
        f"d{r['depth']}_k{r['draft_length']}": r["energy_j_per_token"]
        for r in sweep.get("sweep_records", [])
        if r.get("energy_j_per_token") is not None
        and (not strict or r.get("greedy_mismatches", 0) == 0)
    }


def score(micro: Dict[str, Any], sweep: Dict[str, Any], layers: int = 16) -> Dict[str, Any]:
    prediction = predict(micro, layers)
    measured = sweep_j_per_token(sweep)
    admission = "strict"
    if not any(c != "d0_k0" for c in measured):
        # Every speculative config had an FP16 mismatch (e.g. the Arc iGPU); score against all
        # of them and say so. phase0.json gives the same comparison under each admission rule.
        measured = sweep_j_per_token(sweep, strict=False)
        admission = "unfiltered (no speculative config was mismatch-free)"
    speculative = {c: v for c, v in measured.items() if c != "d0_k0"}
    winner = min(speculative, key=speculative.get)
    chosen = prediction["predicted_best"]
    chosen_cost = measured.get(chosen)
    regret = None if chosen_cost is None else chosen_cost - measured[winner]
    sweep_energy, sweep_time = total_cost(sweep)
    saved = sweep_energy - prediction["calibration_energy_j"]
    tokens_per_request = statistics.fmean(
        req["generated_tokens"]
        for r in sweep.get("sweep_records", [])
        for req in r.get("requests", [])
    ) if any(r.get("requests") for r in sweep.get("sweep_records", [])) else None
    repay = None
    if regret and regret > 0 and tokens_per_request:
        repay = saved / (regret * tokens_per_request)
    ranks_measured = sorted(speculative, key=speculative.get)
    ranks_predicted = sorted(
        (c for c in prediction["predicted_j_per_token"] if c in speculative),
        key=prediction["predicted_j_per_token"].get,
    )
    common = [c for c in ranks_measured if c in ranks_predicted]
    return {
        **prediction,
        "admission": admission,
        "sweep_winner": winner,
        "sweep_winner_j_per_token": measured[winner],
        "predicted_config_measured_j_per_token": chosen_cost,
        "regret_j_per_token": regret,
        "regret_relative": None if regret is None else regret / measured[winner],
        "predicted_rank_of_winner": ranks_predicted.index(winner) + 1 if winner in ranks_predicted else None,
        "measured_rank_of_prediction": ranks_measured.index(chosen) + 1 if chosen in ranks_measured else None,
        "spearman_rank": energy_model.spearman(
            [speculative[c] for c in common],
            [prediction["predicted_j_per_token"][c] for c in common],
        ),
        "sweep_energy_j": sweep_energy,
        "sweep_time_s": sweep_time,
        "tuning_energy_saved_j": saved,
        "tuning_energy_ratio": prediction["calibration_energy_j"] / sweep_energy if sweep_energy else None,
        "requests_until_regret_repays_saving": repay,
    }


def markdown(result: Dict[str, Any]) -> str:
    lines = [
        "# Zero-sweep configuration selection (micro-calibration)",
        "",
        f"Calibration: {result['calibration_requests']} requests, "
        f"{result['calibration_energy_j']:.1f} J, {result['calibration_time_s']:.1f} s.",
        f"Predicted best: `{result['predicted_best']}`.",
    ]
    if "sweep_winner" in result:
        regret = result["regret_relative"]
        lines += [
            f"Full-sweep winner: `{result['sweep_winner']}` "
            f"({result['sweep_winner_j_per_token']:.4f} J/token), sweep cost {result['sweep_energy_j']:.1f} J "
            f"and {result['sweep_time_s']:.1f} s.",
            f"Regret of the predicted config: "
            + ("n/a" if regret is None else f"{regret:+.2%}")
            + f"; measured rank of the prediction: {result['measured_rank_of_prediction']}; "
            f"Spearman (predicted vs measured, speculative configs): {result['spearman_rank']:.3f}.",
            f"Tuning energy: {result['tuning_energy_ratio']:.1%} of the full sweep "
            f"({result['tuning_energy_saved_j']:.1f} J saved).",
        ]
        if result["requests_until_regret_repays_saving"]:
            lines.append(
                f"The saved tuning energy covers the regret for "
                f"{result['requests_until_regret_repays_saving']:.0f} requests."
            )
    lines += ["", "| Config | Predicted J/token |", "|---|---:|"]
    for c, v in sorted(result["predicted_j_per_token"].items(), key=lambda x: x[1]):
        lines.append(f"| {c} | {v:.4f} |")
    return "\n".join(lines) + "\n"


def run_gpu(args) -> Dict[str, Any]:
    from hardware_aware_selective_feedback import baseline_selection, protocol, run
    from hardware_aware_selective_feedback.measurement import Meter

    cfg = protocol.SplitConfig(**json.loads(args.split_config.read_text(encoding="utf-8")))
    calib = protocol.load_dataset_splits(cfg)["calibration_prompts"]
    # alternate datasets so a small prompt budget still covers both tasks
    by_dataset: Dict[str, List] = {}
    for prompt in calib:
        by_dataset.setdefault(prompt.get("dataset", ""), []).append(prompt)
    chosen = []
    while len(chosen) < args.prompts and any(by_dataset.values()):
        for items in by_dataset.values():
            if items and len(chosen) < args.prompts:
                chosen.append(items.pop(0))
    model, tokenizer, revision = run.load_model(
        device=args.device, precision=args.precision, quantize=args.quantize
    )
    with Meter(args.device, args.energy_source) as meter:
        if args.cpu_energy_source != "none":
            meter.secondary = Meter("cpu", args.cpu_energy_source)
        manifest, records = baseline_selection.run_development_baseline_sweep(
            model=model, tokenizer=tokenizer, calibration_tasks=chosen, meter=meter,
            tokens=args.tokens, repeats=1, task_stops=args.task_stops,
            min_seconds=args.min_measure_seconds, actions=DESIGN, select=False,
        )
        description = meter.describe()
    return {"sweep_records": records, "design": [list(c) for c in DESIGN],
            "prompts": [p["id"] for p in chosen], "revision": revision, "meter": description,
            "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layers", type=int, default=16)
    parser.add_argument("--score", type=Path, help="micro report to score (offline)")
    parser.add_argument("--against", type=Path, help="full sweep report to score against")
    parser.add_argument("--split-config", type=Path)
    parser.add_argument("--prompts", type=int, default=6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", default="fp16")
    parser.add_argument("--quantize", choices=("int4", "int8"), default=None)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--task-stops", action="store_true")
    parser.add_argument("--min-measure-seconds", type=float, default=1.0)
    parser.add_argument("--energy-source", default="auto")
    parser.add_argument("--cpu-energy-source", choices=("none", "emi", "rapl"), default="none")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused --output path")

    if args.score:
        micro = json.loads(args.score.read_text(encoding="utf-8"))
        if args.against:
            result = score(micro, json.loads(args.against.read_text(encoding="utf-8")), args.layers)
        else:
            result = predict(micro, args.layers)
    else:
        if not args.split_config:
            parser.error("--split-config is required for a GPU calibration run")
        micro = run_gpu(args)
        micro_path = args.output.with_name(args.output.stem + "_raw.json")
        micro_path.parent.mkdir(parents=True, exist_ok=True)
        micro_path.write_text(json.dumps(micro, indent=2) + "\n", encoding="utf-8")
        result = predict(micro, args.layers)
        result["raw_report"] = str(micro_path)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    args.output.with_suffix(".md").write_text(markdown(result), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "predicted_best": result["predicted_best"]}))


if __name__ == "__main__":
    main()
