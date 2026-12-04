"""Predict adaptation headroom from the energy model and acceptance variability.

A per-prompt oracle can only beat the best fixed configuration if prompts
differ in which configuration is cheapest. With the energy model
(energy_model.py), J/token for (d, k) on a prompt with draft acceptance
alpha_d is

    e(d, k; alpha) = (c_draft * k * d / L + c_verify + c_pos * k) / tau(alpha_d, k)

so the predicted headroom is

    H = 1 - E_p[min_{d,k} e(d,k; alpha_p)] / min_{d,k} E_p[e(d,k; alpha_p)]

It depends only on (i) the hardware cost ratios and (ii) how much acceptance
varies across prompts. H = 0 when acceptance is identical across prompts
(scale = 0 below). This module:

1. estimates per-prompt acceptance alpha_{p,d} from per-request records;
2. computes predicted H with a prompt bootstrap CI;
3. sweeps a variance scale s (alpha'_p = mean + s * (alpha_p - mean)) and a
   draft-cost scale (c_draft x r) to map where adaptation could pay;
4. compares with the measured cross-fitted oracle headroom (headroom.py).
"""

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from hardware_aware_selective_feedback import energy_model

GRID = tuple((d, k) for d in (4, 8, 12) for k in (1, 2, 3, 4))


def per_prompt_alpha(rows: List[Dict[str, Any]]) -> Dict[str, Dict[int, float]]:
    """alpha per (prompt, depth), pooling all draft lengths at that depth."""
    grouped = defaultdict(list)
    for r in rows:
        d, k = r["config"]
        if d and r.get("cycles"):
            grouped[(r["prompt_id"], d)].append(
                (k, min(r["accepted_drafts"] / r["cycles"], k), r["cycles"])
            )
    out: Dict[str, Dict[int, float]] = defaultdict(dict)
    for (prompt, d), items in grouped.items():
        total = sum(c for _, _, c in items)
        out[prompt][d] = sum(energy_model.estimate_alpha(a, k) * c for k, a, c in items) / total
    return dict(out)


def cost(coef: Sequence[float], d: int, k: int, alpha: float, layers: int, draft_scale=1.0) -> float:
    c_draft, c_verify, c_pos = coef[0] * draft_scale, coef[1], coef[2]
    if d == 0:
        return c_verify
    return (c_draft * k * d / layers + c_verify + c_pos * k) / energy_model.tau(alpha, k)


def predicted_headroom(
    coef, alphas: Dict[str, Dict[int, float]], layers: int, grid=GRID, scale=1.0, draft_scale=1.0,
    prompts: Optional[List[str]] = None,
) -> Dict[str, Any]:
    prompts = prompts or sorted(alphas)
    depths = sorted({d for d, _ in grid})
    usable = [p for p in prompts if all(d in alphas[p] for d in depths)]
    if not usable:
        raise ValueError("No prompt has acceptance at every grid depth")
    means = {d: statistics.fmean(alphas[p][d] for p in usable) for d in depths}

    def alpha(p, d):
        value = means[d] + scale * (alphas[p][d] - means[d])
        return min(0.999, max(0.0, value))

    configs = list(grid) + [(0, 0)]
    avg = {
        c: statistics.fmean(cost(coef, c[0], c[1], alpha(p, c[0]) if c[0] else 0, layers, draft_scale)
                            for p in usable)
        for c in configs
    }
    best_fixed = min(avg, key=avg.get)
    oracle = statistics.fmean(
        min(cost(coef, c[0], c[1], alpha(p, c[0]) if c[0] else 0, layers, draft_scale) for c in configs)
        for p in usable
    )
    return {
        "headroom": 1 - oracle / avg[best_fixed],
        "best_fixed": f"d{best_fixed[0]}_k{best_fixed[1]}",
        "best_fixed_j_per_token": avg[best_fixed],
        "oracle_j_per_token": oracle,
        "prompts": len(usable),
    }


def bootstrap(coef, alphas, layers, samples=1000, seed=0) -> Tuple[float, float]:
    prompts = sorted(alphas)
    rng = random.Random(seed)
    values = []
    for _ in range(samples):
        pick = [prompts[rng.randrange(len(prompts))] for _ in prompts]
        # duplicate prompts are allowed in a bootstrap sample
        sample = {f"{p}#{i}": alphas[p] for i, p in enumerate(pick)}
        values.append(predicted_headroom(coef, sample, layers)["headroom"])
    values.sort()
    return values[int(0.025 * samples)], values[int(0.975 * samples) - 1]


def analyze(rows, layers=16, measured_headroom: Optional[Dict[str, Any]] = None, samples=1000):
    coef = energy_model.fit(rows, layers)
    alphas = per_prompt_alpha(rows)
    base = predicted_headroom(coef, alphas, layers)
    base["ci95"] = list(bootstrap(coef, alphas, layers, samples))
    spread = {
        d: statistics.pstdev([a[d] for a in alphas.values() if d in a])
        for d in sorted({d for a in alphas.values() for d in a})
    }
    variance_curve = [
        {"scale": s, **predicted_headroom(coef, alphas, layers, scale=s)}
        for s in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
    ]
    cost_map = [
        {"variance_scale": s, "draft_cost_scale": r,
         "headroom": predicted_headroom(coef, alphas, layers, scale=s, draft_scale=r)["headroom"]}
        for s in (0.0, 0.5, 1.0, 2.0, 3.0)
        for r in (0.25, 0.5, 1.0, 2.0, 4.0)
    ]
    result = {
        "coefficients": dict(zip(energy_model.FEATURES, map(float, coef))),
        "alpha_sd_by_depth": spread,
        "predicted": base,
        "variance_curve": variance_curve,
        "cost_map": cost_map,
    }
    if measured_headroom:
        strategies = measured_headroom.get("strategies", {})
        pick = strategies.get("per_prompt_crossfit") or strategies.get("per_prompt")
        if pick:
            result["measured"] = {
                "strategy": "per_prompt_crossfit" if "per_prompt_crossfit" in strategies else "per_prompt",
                "headroom": pick["saving_vs_fixed"],
                "ci95": pick.get("ci95"),
            }
    return result


def markdown(result) -> str:
    p = result["predicted"]
    lines = [
        "# Predicted adaptation headroom (energy model + acceptance variability)",
        "",
        f"Predicted per-prompt oracle headroom over the best fixed configuration "
        f"(`{p['best_fixed']}`): **{p['headroom']:.2%}** "
        f"(95% CI {p['ci95'][0]:.2%} to {p['ci95'][1]:.2%}, {p['prompts']} prompts).",
    ]
    if "measured" in result:
        m = result["measured"]
        ci = m.get("ci95") or [float("nan"), float("nan")]
        lines.append(
            f"Measured ({m['strategy']}): **{m['headroom']:.2%}** (95% CI {ci[0]:.2%} to {ci[1]:.2%})."
        )
    lines += [
        "",
        "Acceptance SD across prompts by draft depth: "
        + ", ".join(f"d{d}: {s:.3f}" for d, s in result["alpha_sd_by_depth"].items()),
        "",
        "## Headroom vs acceptance variability (s = 1 is the measured spread)",
        "",
        "| Variance scale s | Predicted headroom | Best fixed |",
        "|---:|---:|---|",
    ]
    for row in result["variance_curve"]:
        lines.append(f"| {row['scale']:.1f} | {row['headroom']:.2%} | `{row['best_fixed']}` |")
    lines += ["", "## Headroom map (rows: variance scale, columns: draft-cost scale)", ""]
    scales = sorted({r["draft_cost_scale"] for r in result["cost_map"]})
    lines.append("| s \\ draft cost x | " + " | ".join(f"{r:g}" for r in scales) + " |")
    lines.append("|---:|" + "---:|" * len(scales))
    for s in sorted({r["variance_scale"] for r in result["cost_map"]}):
        cells = [next(r for r in result["cost_map"]
                      if r["variance_scale"] == s and r["draft_cost_scale"] == x)["headroom"]
                 for x in scales]
        lines.append(f"| {s:g} | " + " | ".join(f"{c:.2%}" for c in cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="sweep report (per-request records) or headroom run")
    parser.add_argument("--measured", type=Path, default=None, help="headroom.py JSON to compare")
    parser.add_argument("--layers", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = energy_model.load_requests(json.loads(args.report.read_text(encoding="utf-8")))
    measured = json.loads(args.measured.read_text(encoding="utf-8")) if args.measured else None
    result = analyze(rows, args.layers, measured)
    result["input"] = str(args.report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    args.output.with_suffix(".md").write_text(markdown(result), encoding="utf-8")
    print(json.dumps({"output": str(args.output)}))


if __name__ == "__main__":
    main()
