"""Phase 0: re-read a finished development sweep before any confirmatory run.

Answers, from the sweep report alone (no GPU):
  1. J/token of every configuration, including those the strict rule filtered out.
  2. Which (configuration, prompt) pairs broke greedy exactness, and in how many repeats.
  3. Which configuration each admission rule selects:
       strict      - no mismatch on any prompt (the rule used by baseline_selection)
       unfiltered  - lowest J/token, exactness ignored (shows what the filter costs)
       margin      - mismatches allowed only where a margins file marks them as
                     explained by a near-tie in the FP32 reference (top-2 margin < threshold)
  4. Selection stability: prompts resampled with replacement; how often each
     configuration wins under each rule. Freeze only if one wins >= --freeze-share.
  5. Paired ratio of every configuration to ordinary decoding, with a bootstrap CI.
  6. Optionally, the micro-calibration prediction scored against the sweep under
     the same rule.

    python -m hardware_aware_selective_feedback.phase0 \
        --sweep results_t4/p4_sweep.json [--micro results_t4/micro.json] \
        [--margins results_t4/margins.json] --output results_t4/t4_phase0.json

Writes the JSON and a Markdown summary next to it (same stem, .md).
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ORDINARY = "d0_k0"


def config_name(record: Dict[str, Any]) -> str:
    return f"d{record['depth']}_k{record['draft_length']}"


def per_prompt_totals(report: Dict[str, Any]) -> Dict[str, Dict[str, Dict[str, float]]]:
    """config -> prompt_id -> {energy_j, tokens, latency_s, mismatches, repeats}."""
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for record in report.get("sweep_records", []):
        name = config_name(record)
        prompts = out.setdefault(name, {})
        for req in record.get("requests", []):
            pid = str(req["prompt_id"])
            cell = prompts.setdefault(
                pid, {"energy_j": 0.0, "tokens": 0.0, "latency_s": 0.0, "mismatches": 0, "repeats": 0}
            )
            cell["energy_j"] += req.get("energy_j") or 0.0
            cell["tokens"] += req.get("generated_tokens") or 0
            cell["latency_s"] += req.get("latency_s") or 0.0
            cell["repeats"] += 1
            if req.get("greedy_match") is False:
                cell["mismatches"] += 1
    return out


def j_per_token(cells: Dict[str, Dict[str, float]], prompts: Sequence[str]) -> Optional[float]:
    energy = sum(cells[p]["energy_j"] for p in prompts if p in cells)
    tokens = sum(cells[p]["tokens"] for p in prompts if p in cells)
    return energy / tokens if tokens else None


def load_margins(path: Optional[Path], threshold: float) -> Set[Tuple[str, str]]:
    """(config, prompt) pairs whose every mismatch is explained by a near-tie.

    Expected format: {"pairs": [{"config": "d4_k2", "prompt_id": "...",
    "fp32_top2_margin": 0.12}, ...]}; a pair is explained if its margin < threshold.
    """
    if path is None:
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    explained = set()
    for pair in data.get("pairs", []):
        margin = pair.get("fp32_top2_margin")
        if margin is not None and margin < threshold:
            explained.add((pair["config"], str(pair["prompt_id"])))
    return explained


def admissible(
    rule: str,
    name: str,
    cells: Dict[str, Dict[str, float]],
    prompts: Sequence[str],
    explained: Set[Tuple[str, str]],
) -> bool:
    if rule == "unfiltered" or name == ORDINARY:
        return True
    bad = {p for p in set(prompts) if p in cells and cells[p]["mismatches"] > 0}
    if rule == "strict":
        return not bad
    if rule == "margin":
        return all((name, p) in explained for p in bad)
    raise ValueError(rule)


def select(
    rule: str,
    table: Dict[str, Dict[str, Dict[str, float]]],
    prompts: Sequence[str],
    explained: Set[Tuple[str, str]],
) -> Optional[str]:
    best, best_value = None, None
    for name, cells in table.items():
        if not admissible(rule, name, cells, prompts, explained):
            continue
        value = j_per_token(cells, prompts)
        if value is not None and (best_value is None or value < best_value):
            best, best_value = name, value
    return best


def percentile(values: List[float], q: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[index]


def analyse(
    sweep: Dict[str, Any],
    micro: Optional[Dict[str, Any]] = None,
    explained: Optional[Set[Tuple[str, str]]] = None,
    bootstraps: int = 1000,
    freeze_share: float = 0.60,
    seed: int = 0,
) -> Dict[str, Any]:
    explained = explained or set()
    table = per_prompt_totals(sweep)
    prompts = sorted({p for cells in table.values() for p in cells})
    rules = ("strict", "margin", "unfiltered")

    configs = []
    for record in sweep.get("sweep_records", []):
        name = config_name(record)
        cells = table.get(name, {})
        configs.append(
            {
                "config": name,
                "j_per_token": j_per_token(cells, prompts),
                "j_per_token_reported": record.get("energy_j_per_token"),
                "j_per_token_sd_over_repeats": record.get("energy_j_per_token_sd"),
                "latency_s_per_token": record.get("latency_s_per_token"),
                "greedy_mismatches": sum(c["mismatches"] for c in cells.values()),
                "mismatch_prompts": sorted(p for p, c in cells.items() if c["mismatches"]),
                "requests": int(sum(c["repeats"] for c in cells.values())),
            }
        )
    configs.sort(key=lambda c: (c["j_per_token"] is None, c["j_per_token"] or 0.0))

    mismatch_table = [
        {"config": name, "prompt_id": p, "mismatched_repeats": c["mismatches"], "repeats": c["repeats"],
         "explained_by_margin": (name, p) in explained}
        for name, cells in sorted(table.items())
        for p, c in sorted(cells.items())
        if c["mismatches"]
    ]

    selection = {rule: select(rule, table, prompts, explained) for rule in rules}

    rng = random.Random(seed)
    wins = {rule: defaultdict(int) for rule in rules}
    ratios: Dict[str, List[float]] = defaultdict(list)
    for _ in range(bootstraps):
        sample = [rng.choice(prompts) for _ in prompts]
        for rule in rules:
            wins[rule][select(rule, table, sample, explained) or "none"] += 1
        base = j_per_token(table.get(ORDINARY, {}), sample)
        if base:
            for name, cells in table.items():
                value = j_per_token(cells, sample)
                if value is not None:
                    ratios[name].append(value / base)

    # analysis_plan.md item 4: freeze the bootstrap winner if it wins >= freeze_share;
    # otherwise freeze the full-sample (cheapest admissible) winner and report the tie.
    stability = {}
    for rule in rules:
        shares = {k: v / bootstraps for k, v in sorted(wins[rule].items(), key=lambda kv: -kv[1])}
        top, top_share = next(iter(shares.items()))
        stability[rule] = {
            "win_share": shares,
            "top": top,
            "top_share": top_share,
            "freeze": top_share >= freeze_share,
            "frozen": top if top_share >= freeze_share else selection[rule],
            "decision": top if top_share >= freeze_share
            else f"{selection[rule]} (unstable: top share {top_share:.2f} < {freeze_share:.2f}; tie reported)",
        }

    base_point = j_per_token(table.get(ORDINARY, {}), prompts)
    ratio_to_ordinary = {}
    for name, cells in table.items():
        point = j_per_token(cells, prompts)
        if base_point and point is not None and ratios[name]:
            ratio_to_ordinary[name] = {
                "ratio": point / base_point,
                "ci95": [percentile(ratios[name], 0.025), percentile(ratios[name], 0.975)],
            }

    result: Dict[str, Any] = {
        "prompts": len(prompts),
        "bootstraps": bootstraps,
        "freeze_share": freeze_share,
        "configs": configs,
        "mismatch_table": mismatch_table,
        "selection": selection,
        "selection_stability": stability,
        "ratio_to_ordinary": ratio_to_ordinary,
    }
    if micro is not None:
        result["micro_vs_sweep"] = score_micro(micro, table, prompts, explained)
    return result


def score_micro(
    micro: Dict[str, Any],
    table: Dict[str, Dict[str, Dict[str, float]]],
    prompts: Sequence[str],
    explained: Set[Tuple[str, str]],
) -> Dict[str, Any]:
    from hardware_aware_selective_feedback import micro_calibrate

    prediction = micro_calibrate.predict(micro)
    predicted = prediction["predicted_best"]
    sweep_values = {name: j_per_token(cells, prompts) for name, cells in table.items()}
    out: Dict[str, Any] = {
        "predicted_best": predicted,
        "calibration_energy_j": prediction["calibration_energy_j"],
        "calibration_requests": prediction["calibration_requests"],
        "predicted_j_per_token": prediction["predicted_j_per_token"],
        "note": "micro_calibrate.predict does not apply the exactness filter; "
        "the predicted config is checked against the sweep's mismatches here.",
        "by_rule": {},
    }
    for rule in ("strict", "margin", "unfiltered"):
        winner = select(rule, table, prompts, explained)
        ok = predicted in table and admissible(rule, predicted, table[predicted], prompts, explained)
        # An inadmissible prediction falls back to ordinary decoding.
        used = predicted if ok else ORDINARY
        regret = None
        if winner and sweep_values.get(winner) and sweep_values.get(used) is not None:
            regret = sweep_values[used] / sweep_values[winner] - 1.0
        out["by_rule"][rule] = {
            "sweep_winner": winner,
            "prediction_admissible": ok,
            "config_used": used,
            "relative_regret": regret,
        }
    return out


def fmt(value: Optional[float], digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def markdown(result: Dict[str, Any], title: str) -> str:
    lines = [f"# {title}", "", f"Prompts: {result['prompts']}; bootstraps: {result['bootstraps']}.", ""]
    lines += ["## J/token of every configuration (all, including filtered)", "",
              "| Config | J/token | vs ordinary (95% CI) | Latency s/token | Mismatches | Mismatch prompts |",
              "|---|---|---|---|---|---|"]
    for c in result["configs"]:
        r = result["ratio_to_ordinary"].get(c["config"])
        ratio = f"{r['ratio']:.3f} ({r['ci95'][0]:.3f}-{r['ci95'][1]:.3f})" if r else "n/a"
        lines.append(
            f"| {c['config']} | {fmt(c['j_per_token'])} | {ratio} | {fmt(c['latency_s_per_token'])} | "
            f"{c['greedy_mismatches']} | {', '.join(c['mismatch_prompts']) or '-'} |"
        )
    lines += ["", "## Mismatches by configuration and prompt", ""]
    if result["mismatch_table"]:
        lines += ["| Config | Prompt | Mismatched repeats | Explained by margin |", "|---|---|---|---|"]
        for m in result["mismatch_table"]:
            lines.append(f"| {m['config']} | {m['prompt_id']} | {m['mismatched_repeats']}/{m['repeats']} | "
                         f"{'yes' if m['explained_by_margin'] else 'no'} |")
    else:
        lines.append("None.")
    lines += ["", "## Selection by admission rule", "",
              "| Rule | Full-sample winner | Bootstrap top (share) | Decision |", "|---|---|---|---|"]
    for rule, s in result["selection_stability"].items():
        lines.append(f"| {rule} | {result['selection'][rule]} | {s['top']} ({s['top_share']:.2f}) | {s['decision']} |")
    if "micro_vs_sweep" in result:
        m = result["micro_vs_sweep"]
        lines += ["", "## Micro calibration vs sweep (same rule)", "",
                  f"Micro predicted **{m['predicted_best']}** from {m['calibration_requests']} requests "
                  f"({fmt(m['calibration_energy_j'], 1)} J).", "",
                  "| Rule | Sweep winner | Prediction admissible | Used | Relative regret |", "|---|---|---|---|---|"]
        for rule, r in m["by_rule"].items():
            regret = "n/a" if r["relative_regret"] is None else f"{100 * r['relative_regret']:.1f} %"
            lines.append(f"| {rule} | {r['sweep_winner']} | {r['prediction_admissible']} | {r['config_used']} | {regret} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--micro", type=Path)
    parser.add_argument("--margins", type=Path)
    parser.add_argument("--margin-threshold", type=float, default=0.5)
    parser.add_argument("--bootstraps", type=int, default=1000)
    parser.add_argument("--freeze-share", type=float, default=0.60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--title", default="Phase 0: development sweep re-read")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rule", choices=("strict", "margin", "unfiltered"), default="margin",
                        help="Primary admission rule (analysis_plan.md section 3) for --write-frozen.")
    parser.add_argument("--write-frozen", type=Path,
                        help="Write the baseline frozen under --rule in run.py's --frozen-baseline format.")
    args = parser.parse_args()

    sweep = json.loads(args.sweep.read_text(encoding="utf-8"))
    micro = json.loads(args.micro.read_text(encoding="utf-8")) if args.micro else None
    result = analyse(
        sweep, micro, load_margins(args.margins, args.margin_threshold),
        args.bootstraps, args.freeze_share, args.seed,
    )
    result["inputs"] = {"sweep": str(args.sweep), "micro": str(args.micro) if args.micro else None,
                        "margins": str(args.margins) if args.margins else None,
                        "margin_threshold": args.margin_threshold}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    args.output.with_suffix(".md").write_text(markdown(result, args.title), encoding="utf-8")
    print(markdown(result, args.title))
    if args.write_frozen:
        write_frozen(result, args.rule, args.write_frozen)


def write_frozen(result: Dict[str, Any], rule: str, path: Path) -> Dict[str, Any]:
    stability = result["selection_stability"][rule]
    name = stability["frozen"]
    depth, length = (int(x) for x in name.lstrip("d").split("_k"))
    value = next((c["j_per_token"] for c in result["configs"] if c["config"] == name), None)
    manifest = {
        "chosen_fixed_action": {"depth": depth, "draft_length": length, "name": f"fixed_d{depth}_k{length}",
                                "metric_value": value},
        "selection_objective": "energy_j_per_token",
        "admission_rule": rule,
        "bootstrap_top_share": stability["top_share"],
        "stable": stability["freeze"],
        "source": "phase0.py (analysis_plan.md sections 3-4)",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    main()
