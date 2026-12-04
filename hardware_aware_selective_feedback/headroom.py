"""Oracle headroom: the most any configuration-selecting controller could save.

Every adaptive policy in this study picks a (depth, draft length) per request.
Its saving over the development-selected fixed configuration is bounded by the
*per-prompt oracle*, which picks the best configuration for each prompt in
hindsight. If that ceiling is small, no selector (UCB, Thompson, EXP3,
contextual, learned) can deliver a large gain on this hardware, whatever its
own overhead. This turns "our adaptive controller lost" into a statement about
the problem itself.

Inputs (either):
* a sweep report from baseline_selection.py (per-request records), or
* a run.py report made with --headroom-arms (policies arm_dX_kY).

Oracles reported:
* global_fixed: one configuration for all prompts (best in hindsight on this data)
* frozen_fixed: the configuration frozen on development data (if given)
* per_dataset: best configuration per dataset (a perfect task-type classifier)
* per_prompt: best configuration per prompt (perfect per-request selector)
* per_prompt_crossfit: chosen on repeat r, scored on the other repeats, which
  removes the winner's-curse optimism of the naive oracle when repeats >= 2.
"""

import argparse
import json
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ARM = re.compile(r"arm_d(\d+)_k(\d+)$")


def records_from_report(report: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Normalise sweep or run reports to rows with config=(depth, length)."""
    rows = []
    for record in report.get("sweep_records") or report.get("records") or []:
        for req in record.get("requests", []):
            if req.get("energy_j") is None or not req.get("greedy_match", True):
                continue
            rows.append(dict(req, config=(record["depth"], record["draft_length"])))
    for row in report.get("rows", []):
        if row.get("split") != "test" or row.get("energy_j") is None:
            continue
        match = ARM.match(row["policy"])
        if match:
            config = (int(match.group(1)), int(match.group(2)))
        elif row["policy"] == "ordinary":
            config = (0, 0)
        else:
            continue
        if row.get("greedy_match", True):
            rows.append(dict(row, config=config))
    return rows


def _table(rows) -> Dict[Tuple[str, int], Dict[Tuple[int, int], Dict[str, float]]]:
    table = defaultdict(dict)
    for r in rows:
        table[(r["prompt_id"], r.get("repeat", 0))][r["config"]] = {
            "energy_j": r["energy_j"],
            "tokens": r["generated_tokens"],
            "dataset": r.get("dataset", ""),
        }
    return table


def _complete(table, configs):
    return {k: v for k, v in table.items() if all(c in v for c in configs)}


def _energy(table, choice) -> Tuple[float, float]:
    """Total energy and tokens when cell key -> configuration via choice(key)."""
    energy = tokens = 0.0
    for key, cells in table.items():
        cell = cells[choice(key)]
        energy += cell["energy_j"]
        tokens += cell["tokens"]
    return energy, tokens


def analyze(rows, frozen: Optional[Tuple[int, int]] = None, samples=2000, seed=0) -> Dict[str, Any]:
    table = _table(rows)
    configs = sorted({c for cells in table.values() for c in cells})
    table = _complete(table, configs)
    if not table:
        raise ValueError("No prompt/repeat has every configuration measured")
    spec = [c for c in configs if c != (0, 0)]
    prompts = sorted({p for p, _ in table})
    repeats = sorted({r for _, r in table})
    dataset = {p: next(cells for (q, _), cells in table.items() if q == p) for p in prompts}
    dataset = {p: next(iter(cells.values()))["dataset"] for p, cells in dataset.items()}

    def per_prompt_mean(p, c):
        vals = [table[(p, r)][c]["energy_j"] for r in repeats if (p, r) in table]
        return statistics.fmean(vals)

    totals = {c: _energy(table, lambda k, c=c: c) for c in configs}
    global_best = min(spec, key=lambda c: totals[c][0] / totals[c][1])
    datasets = sorted(set(dataset.values()))
    per_dataset_best = {
        d: min(
            spec,
            key=lambda c: sum(per_prompt_mean(p, c) for p in prompts if dataset[p] == d),
        )
        for d in datasets
    }
    per_prompt_best = {p: min(spec, key=lambda c: per_prompt_mean(p, c)) for p in prompts}

    strategies = {
        "ordinary": lambda k: (0, 0),
        "global_fixed": lambda k: global_best,
        "per_dataset": lambda k: per_dataset_best[dataset[k[0]]],
        "per_prompt": lambda k: per_prompt_best[k[0]],
    }
    if frozen and frozen in configs:
        strategies["frozen_fixed"] = lambda k: frozen
    if len(repeats) >= 2:
        # choose on one repeat, evaluate on the others
        cross = {}
        for p in prompts:
            for r in repeats:
                others = [q for q in repeats if q != r and (p, q) in table]
                if (p, r) in table and others:
                    choice = min(
                        spec, key=lambda c: statistics.fmean(table[(p, q)][c]["energy_j"] for q in others)
                    )
                    cross[(p, r)] = choice
        strategies["per_prompt_crossfit"] = lambda k: cross[k]

    reference = strategies.get("frozen_fixed", strategies["global_fixed"])
    results = {}
    for name, choose in strategies.items():
        energy, tokens = _energy(table, choose)
        results[name] = {"energy_j": energy, "tokens": tokens, "j_per_token": energy / tokens}
    ref_jpt = results["frozen_fixed" if "frozen_fixed" in results else "global_fixed"]["j_per_token"]
    for name, r in results.items():
        r["saving_vs_fixed"] = 1 - r["j_per_token"] / ref_jpt

    # Bootstrap over prompts for the headroom of each oracle vs the reference.
    rng = random.Random(seed)
    by_prompt = defaultdict(list)
    for key in table:
        by_prompt[key[0]].append(key)

    def saving(name, chosen_prompts):
        keys = [k for p in chosen_prompts for k in by_prompt[p]]
        e_ref = sum(table[k][reference(k)]["energy_j"] for k in keys)
        e_new = sum(table[k][strategies[name](k)]["energy_j"] for k in keys)
        return 1 - e_new / e_ref

    for name in results:
        boots = sorted(
            saving(name, [prompts[rng.randrange(len(prompts))] for _ in prompts])
            for _ in range(samples)
        )
        results[name]["ci95"] = [boots[int(0.025 * samples)], boots[int(0.975 * samples) - 1]]

    choice_counts = defaultdict(int)
    for c in per_prompt_best.values():
        choice_counts[f"d{c[0]}_k{c[1]}"] += 1
    return {
        "prompts": len(prompts),
        "repeats": len(repeats),
        "configs": [f"d{c[0]}_k{c[1]}" for c in configs],
        "global_best": f"d{global_best[0]}_k{global_best[1]}",
        "frozen": f"d{frozen[0]}_k{frozen[1]}" if frozen else None,
        "per_dataset_best": {d: f"d{c[0]}_k{c[1]}" for d, c in per_dataset_best.items()},
        "per_prompt_choice_counts": dict(choice_counts),
        "config_j_per_token": {
            f"d{c[0]}_k{c[1]}": totals[c][0] / totals[c][1] for c in configs
        },
        "strategies": results,
    }


def markdown(result: Dict[str, Any]) -> str:
    lines = [
        "# Oracle headroom for configuration-selecting controllers",
        "",
        f"Prompts: {result['prompts']}, repeats: {result['repeats']}, "
        f"configurations: {len(result['configs'])}. Reference: "
        f"`{result['frozen'] or result['global_best']}`.",
        "",
        "Saving is relative to the reference fixed configuration (positive = less energy).",
        "`per_prompt` is optimistic (it picks winners on the same noisy data);",
        "`per_prompt_crossfit` is the honest ceiling when repeats >= 2.",
        "",
        "| Strategy | J/token | Saving vs fixed | 95% CI (prompt bootstrap) |",
        "|---|---:|---:|---|",
    ]
    for name, r in result["strategies"].items():
        lines.append(
            f"| {name} | {r['j_per_token']:.4f} | {r['saving_vs_fixed']:+.2%} | "
            f"[{r['ci95'][0]:+.2%}, {r['ci95'][1]:+.2%}] |"
        )
    lines += [
        "",
        f"Best single configuration in hindsight: `{result['global_best']}`.",
        f"Best per dataset: {result['per_dataset_best']}.",
        f"Per-prompt oracle choices: {result['per_prompt_choice_counts']}.",
        "",
        "## Energy per token by configuration",
        "",
        "| Config | J/token |",
        "|---|---:|",
    ]
    for c, v in sorted(result["config_j_per_token"].items(), key=lambda x: x[1]):
        lines.append(f"| {c} | {v:.4f} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="sweep report or run.py --headroom-arms report")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frozen", default=None, help="frozen config as d4_k1 (optional)")
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    frozen = None
    if args.frozen:
        d, k = re.match(r"d(\d+)_k(\d+)", args.frozen).groups()
        frozen = (int(d), int(k))
    elif "frozen_baseline" in report and report["frozen_baseline"]:
        win = (report["frozen_baseline"] or {}).get("chosen_fixed_action") or {}
        if win:
            frozen = (win["depth"], win["draft_length"])
    result = analyze(records_from_report(report), frozen)
    result["input"] = str(args.report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    args.output.with_suffix(".md").write_text(markdown(result), encoding="utf-8")
    print(json.dumps({"output": str(args.output)}))


if __name__ == "__main__":
    main()
