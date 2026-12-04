"""Journal figures and the energy-vs-latency (A4) analysis from a results folder.

    python -m hardware_aware_selective_feedback.journal_figures RESULTS_DIR

Reads whatever exists in RESULTS_DIR (p4_sweep.json, p5_live.json,
review_stats.json, headroom_dev.json / headroom_heldout.json,
energy_model.json, headroom_theory.json, boundary.json, micro_vs_sweep.json)
and writes PNG + PDF figures to RESULTS_DIR/figures plus pareto.md.
Missing inputs are skipped, so it can run after any subset of stages.
"""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from hardware_aware_selective_feedback import energy_model  # noqa: E402

# Colour-blind-safe palette (Okabe-Ito)
C = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00",
     "purple": "#CC79A7", "sky": "#56B4E9", "grey": "#7F7F7F", "yellow": "#F0E442"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def _load(folder: Path, name: str) -> Optional[Dict[str, Any]]:
    path = folder / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png")
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)


def sweep_points(sweep: Dict[str, Any]) -> List[Dict[str, Any]]:
    points = []
    for record in sweep["sweep_records"]:
        by_repeat = defaultdict(lambda: [0.0, 0.0, 0])
        for req in record.get("requests", []):
            cell = by_repeat[req.get("repeat", 0)]
            cell[0] += req.get("energy_j") or 0.0
            cell[1] += req["latency_s"]
            cell[2] += req["generated_tokens"]
        energy = [e / t for e, _, t in by_repeat.values() if t]
        latency = [l / t for _, l, t in by_repeat.values() if t]
        points.append({
            "config": f"d{record['depth']}_k{record['draft_length']}",
            "energy": record.get("energy_j_per_token") or (statistics.fmean(energy) if energy else None),
            "latency": record.get("latency_s_per_token") or (statistics.fmean(latency) if latency else None),
            "energy_sd": statistics.stdev(energy) if len(energy) > 1 else 0.0,
            "latency_sd": statistics.stdev(latency) if len(latency) > 1 else 0.0,
            "valid": record.get("greedy_mismatches", 0) == 0,
        })
    return [p for p in points if p["energy"] is not None and p["valid"]]


def pareto_analysis(points: List[Dict[str, Any]]) -> Dict[str, Any]:
    front = [p for p in points if not any(
        q["energy"] <= p["energy"] and q["latency"] <= p["latency"] and
        (q["energy"] < p["energy"] or q["latency"] < p["latency"]) for q in points)]
    best_e = min(points, key=lambda p: p["energy"])
    best_l = min(points, key=lambda p: p["latency"])
    # scalarised objective E + lam * latency: which config wins as lam grows (J per s)
    switches, current = [], None
    for lam in [0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]:
        win = min(points, key=lambda p: p["energy"] + lam * p["latency"])["config"]
        if win != current:
            switches.append({"lambda_j_per_s": lam, "winner": win})
            current = win
    distinct = best_e["config"] != best_l["config"]
    separated = distinct and (best_l["energy"] - best_e["energy"]) > (best_e["energy_sd"] + best_l["energy_sd"])
    return {"front": [p["config"] for p in front], "energy_optimal": best_e["config"],
            "latency_optimal": best_l["config"], "optima_differ": distinct,
            "energy_gap_exceeds_repeat_sd": separated,
            "energy_gap_relative": best_l["energy"] / best_e["energy"] - 1,
            "lambda_switches": switches}


def fig_pareto(sweep, out):
    points = sweep_points(sweep)
    analysis = pareto_analysis(points)
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    for p in points:
        on_front = p["config"] in analysis["front"]
        colour = C["grey"] if p["config"] == "d0_k0" else (C["blue"] if on_front else C["sky"])
        ax.errorbar(p["latency"] * 1000, p["energy"], xerr=p["latency_sd"] * 1000, yerr=p["energy_sd"],
                    fmt="o", ms=4, color=colour, capsize=2, lw=0.8)
        ax.annotate("ordinary" if p["config"] == "d0_k0" else p["config"].replace("_", " "),
                    (p["latency"] * 1000, p["energy"]), fontsize=6, xytext=(3, 2),
                    textcoords="offset points")
    front = sorted((p for p in points if p["config"] in analysis["front"]), key=lambda p: p["latency"])
    ax.plot([p["latency"] * 1000 for p in front], [p["energy"] for p in front], color=C["blue"], lw=1)
    ax.set_xlabel("Latency (ms / token)")
    ax.set_ylabel("GPU energy (J / token)")
    ax.set_title("Fixed configurations: energy vs latency", fontsize=9)
    _save(fig, out, "fig_sweep_pareto")
    return analysis


def fig_energy_model(model, out):
    rows = model["configs"]
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    meas = [r["measured_j_per_token"] for r in rows]
    pred = [r["predicted_j_per_token"] for r in rows]
    lo, hi = min(meas + pred) * 0.97, max(meas + pred) * 1.03
    ax.plot([lo, hi], [lo, hi], color=C["grey"], lw=0.8, ls="--")
    ax.scatter(meas, pred, s=14, color=C["blue"], zorder=3)
    for r in rows:
        ax.annotate(r["config"].replace("d0_k0", "ordinary"), (r["measured_j_per_token"],
                    r["predicted_j_per_token"]), fontsize=5.5, xytext=(2, 2), textcoords="offset points")
    ax.set_xlabel("Measured J / token")
    ax.set_ylabel("Predicted J / token")
    ax.set_title(f"Energy model (LOPO $R^2$={model['r2_leave_one_prompt_out']:.2f}, "
                 f"$\\rho$={model['spearman_rank']:.2f})", fontsize=8)
    _save(fig, out, "fig_energy_model")


def fig_break_even(model, out):
    coef = [model["coefficients"][f] for f in energy_model.FEATURES]
    layers = model.get("layers", 16)
    colours = [C["blue"], C["orange"], C["green"], C["purple"]]
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    for colour, (depth, alpha) in zip(colours, sorted((int(d), a) for d, a in model["alpha_by_depth"].items())):
        ks = list(range(1, 7))
        need = [energy_model.break_even_alpha(coef, depth, k, layers) for k in ks]
        ax.plot([k for k, n in zip(ks, need) if n is not None], [n for n in need if n is not None],
                marker="o", ms=3, color=colour, label=f"d={depth}: break-even")
        ax.axhline(alpha, color=colour, ls=":", lw=1)
        ax.text(6.05, alpha, f"measured $\\alpha_{{{depth}}}$", fontsize=6, color=colour, va="center")
    ax.set_xlabel("Draft length k")
    ax.set_ylabel("Acceptance needed to beat ordinary")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=6, frameon=False, loc="lower right")
    _save(fig, out, "fig_break_even")


def fig_headroom(folder, out):
    head = _load(folder, "headroom_heldout.json") or _load(folder, "headroom_dev.json")
    stats = _load(folder, "review_stats.json")
    if not head and not stats:
        return
    labels, values, lows, highs, colours = [], [], [], [], []
    if head:
        for name, colour in (("per_dataset", C["green"]), ("per_prompt_crossfit", C["green"]),
                             ("global_fixed", C["sky"])):
            s = head["strategies"].get(name)
            if s:
                labels.append({"per_dataset": "oracle: per task", "per_prompt_crossfit": "oracle: per prompt",
                               "global_fixed": "best single (hindsight)"}[name])
                values.append(s["saving_vs_fixed"] * 100)
                lows.append(s["ci95"][0] * 100)
                highs.append(s["ci95"][1] * 100)
                colours.append(colour)
    if stats:
        for c in stats["comparisons"]:
            if c.get("metric") == "energy_j" and c.get("baseline") == "fixed" and "error" not in c:
                labels.append(c["candidate"])
                values.append(c["relative_saving"] * 100)
                base = c["mean_diff_baseline_minus_candidate"] / c["relative_saving"] if c["relative_saving"] else None
                lows.append(c["ci95"][0] / base * 100 if base else values[-1])
                highs.append(c["ci95"][1] / base * 100 if base else values[-1])
                colours.append(C["orange"] if c["candidate"] != "del" else C["red"])
    fig, ax = plt.subplots(figsize=(4.4, 0.32 * len(labels) + 0.8))
    y = range(len(labels))
    ax.barh(list(y), values, color=colours)
    ax.errorbar(values, list(y), xerr=[[v - l for v, l in zip(values, lows)], [h - v for v, h in zip(values, highs)]],
                fmt="none", ecolor="black", lw=0.8, capsize=2)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(list(y), labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Energy saving vs frozen fixed configuration (%)")
    ax.set_title("Oracle headroom (green) vs adaptive controllers (orange)", fontsize=8)
    _save(fig, out, "fig_headroom")


def fig_headroom_theory(theory, out):
    curve = theory["variance_curve"]
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    ax.plot([c["scale"] for c in curve], [c["headroom"] * 100 for c in curve], marker="o", ms=3,
            color=C["blue"], label="predicted (energy model)")
    if "measured" in theory:
        m = theory["measured"]
        ci = m.get("ci95") or [m["headroom"]] * 2
        ax.errorbar([1.0], [m["headroom"] * 100], yerr=[[(m["headroom"] - ci[0]) * 100], [(ci[1] - m["headroom"]) * 100]],
                    fmt="s", color=C["red"], ms=5, capsize=3, label="measured oracle")
    ax.axvline(1.0, color=C["grey"], ls=":", lw=0.8)
    ax.set_xlabel("Acceptance spread across prompts (x measured)")
    ax.set_ylabel("Oracle headroom (%)")
    ax.legend(fontsize=6, frameon=False)
    _save(fig, out, "fig_headroom_theory")


def fig_host(stats, out):
    rows = [c for c in stats["host_sensitivity"] if "error" not in c]
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    for (cand, base), colour in ((("fixed", "ordinary"), C["blue"]), (("adaptive", "fixed"), C["orange"]),
                                 (("adaptive", "ordinary"), C["green"])):
        pts = sorted((c["host_power_w"], c["relative_saving"] * 100) for c in rows
                     if c["candidate"] == cand and c["baseline"] == base)
        if pts:
            ax.plot(*zip(*pts), marker="o", ms=3, color=colour, label=f"{cand} vs {base}")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel("Assumed constant host power (W)")
    ax.set_ylabel("Energy saving (%)")
    ax.legend(fontsize=6, frameon=False)
    _save(fig, out, "fig_host_sensitivity")


def fig_boundary(boundary, out):
    policies = [p for p in boundary["summary"]["policies"] if p != "ordinary"]
    keys = (("saving_vs_ordinary_gpu_j_per_token", "GPU board", C["blue"]),
            ("saving_vs_ordinary_cpu_j_per_token", "CPU package", C["orange"]),
            ("saving_vs_ordinary_laptop_j_per_token", "Whole laptop (battery)", C["green"]))
    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    width = 0.26
    for i, (key, label, colour) in enumerate(keys):
        vals = [(boundary["summary"]["policies"][p].get(key) or 0) * 100 for p in policies]
        ax.bar([x + (i - 1) * width for x in range(len(policies))], vals, width, color=colour, label=label)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(range(len(policies)), policies, fontsize=7, rotation=20)
    ax.set_ylabel("Saving vs ordinary (%)")
    ax.legend(fontsize=6, frameon=False)
    _save(fig, out, "fig_boundary")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    out = args.folder / "figures"
    made, lines = [], ["# Energy-optimal vs latency-optimal (A4)", ""]
    sweep = _load(args.folder, "p4_sweep.json")
    if sweep:
        a = fig_pareto(sweep, out)
        made.append("fig_sweep_pareto")
        lines += [
            f"- Energy-optimal: `{a['energy_optimal']}`; latency-optimal: `{a['latency_optimal']}`.",
            f"- Optima differ: {a['optima_differ']}; energy gap {a['energy_gap_relative']:+.2%}; "
            f"gap larger than repeat SD: {a['energy_gap_exceeds_repeat_sd']}.",
            f"- Pareto front: {', '.join(a['front'])}.",
            "- Winner of E + lambda x latency as lambda (J/s) grows: "
            + ", ".join(f"{s['lambda_j_per_s']}: `{s['winner']}`" for s in a["lambda_switches"]) + ".",
        ]
        (args.folder / "pareto.json").write_text(json.dumps(a, indent=2) + "\n", encoding="utf-8")
    model = _load(args.folder, "energy_model.json")
    if model:
        fig_energy_model(model, out)
        fig_break_even(model, out)
        made += ["fig_energy_model", "fig_break_even"]
    fig_headroom(args.folder, out)
    if (out / "fig_headroom.png").exists():
        made.append("fig_headroom")
    theory = _load(args.folder, "headroom_theory.json")
    if theory:
        fig_headroom_theory(theory, out)
        made.append("fig_headroom_theory")
    stats = _load(args.folder, "review_stats.json")
    if stats and stats.get("host_sensitivity"):
        fig_host(stats, out)
        made.append("fig_host_sensitivity")
    boundary = _load(args.folder, "boundary.json")
    if boundary:
        fig_boundary(boundary, out)
        made.append("fig_boundary")
    (args.folder / "pareto.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"figures": made, "folder": str(out)}))


if __name__ == "__main__":
    main()
