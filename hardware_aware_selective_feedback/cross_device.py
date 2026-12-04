"""Cross-device comparison of the development sweeps (analysis_plan.md H1, H2, H3, H7; M4, M7).

Input: one results folder per device, each with p4_sweep.json and, if available,
phase0.json (admission rules, bootstrap stability), decision.json (calibrate-then-decide)
and margins.json.

    python -m hardware_aware_selective_feedback.cross_device \
        --device "RTX 3050=results/review/final" --device "Tesla T4=results/review/t4" \
        --device "Arc iGPU=results/review/final_xpu" --device "Core Ultra CPU=results/review/final_cpu" \
        --output results/review/cross_device.json

Reports, per device and under the primary rule:
  * optimum, its bootstrap share, and its J/token ratio to ordinary decoding with CI (H1, H2);
  * cross-regret: the cost on device B of using device A's optimum (portable default);
  * calibrate-then-decide regret including calibration energy and break-even (H3);
  * leave-one-device-out transfer: cost ratios from the other devices + this
    device's own acceptance rates -> predicted optimum -> regret (H7);
  * fastest vs greenest configuration (M4);
  * energy and CO2 saved per million tokens at stated grid intensities (M7).
"""

import argparse
import json
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from hardware_aware_selective_feedback import energy_model, phase0

ORDINARY = phase0.ORDINARY
LAYERS = 16
# Grid carbon intensities (g CO2 / kWh); stated in the paper with sources.
GRID_G_PER_KWH = {"low-carbon grid (100)": 100.0, "EU average (250)": 250.0,
                  "world average (480)": 480.0, "coal-heavy grid (700)": 700.0}


def load(folder: Path, name: str) -> Optional[Dict[str, Any]]:
    path = folder / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def device_summary(label: str, folder: Path, rule: str, bootstraps: int) -> Dict[str, Any]:
    sweep = load(folder, "p4_sweep.json")
    if sweep is None:
        raise FileNotFoundError(f"{folder / 'p4_sweep.json'} missing for {label}")
    p0 = load(folder, "phase0.json")
    if p0 is None:
        p0 = phase0.analyse(sweep, load(folder, "micro_raw.json"),
                            phase0.load_margins(folder / "margins.json" if (folder / "margins.json").exists() else None, 0.5),
                            bootstraps)
    table = phase0.per_prompt_totals(sweep)
    prompts = sorted({p for cells in table.values() for p in cells})
    explained = phase0.load_margins(folder / "margins.json" if (folder / "margins.json").exists() else None, 0.5)
    admissible = sorted(c for c, cells in table.items()
                        if phase0.admissible(rule, c, cells, prompts, explained))
    jpt = {c: phase0.j_per_token(table[c], prompts) for c in table}
    lat = {f"d{r['depth']}_k{r['draft_length']}": r.get("latency_s_per_token")
           for r in sweep.get("sweep_records", [])}
    stability = p0["selection_stability"][rule]
    optimum = stability.get("frozen") or p0["selection"][rule]

    rows = energy_model.load_requests(sweep)
    coef = energy_model.fit(rows, LAYERS)
    alphas = energy_model.alphas_by_depth(rows)
    tokens = statistics.fmean(r["generated_tokens"] for r in rows)
    prompt_tokens = statistics.fmean(r.get("prompt_tokens", 0) for r in rows)

    greenest = min(admissible, key=lambda c: jpt[c])
    timed = [c for c in admissible if lat.get(c) is not None]
    fastest = min(timed, key=lambda c: lat[c]) if timed else None

    out: Dict[str, Any] = {
        "device": label,
        "folder": str(folder),
        "admissible": admissible,
        "j_per_token": jpt,
        "latency_s_per_token": lat,
        "optimum": optimum,
        "optimum_bootstrap_share": stability["top_share"],
        "optimum_stable": stability["freeze"],
        "ratio_to_ordinary": p0["ratio_to_ordinary"].get(optimum),
        "coefficients": dict(zip(energy_model.FEATURES, map(float, coef))),
        "cost_ratios": {"draft_over_verify": float(coef[0] / coef[1]) if coef[1] else None,
                        "position_over_verify": float(coef[2] / coef[1]) if coef[1] else None},
        "alpha_by_depth": alphas,
        "mean_tokens": tokens,
        "mean_prompt_tokens": prompt_tokens,
        "fastest_vs_greenest": {
            "greenest": greenest, "fastest": fastest,
            "energy_penalty_of_fastest": (jpt[fastest] / jpt[greenest] - 1) if fastest else None,
            "latency_penalty_of_greenest": (lat[greenest] / lat[fastest] - 1)
            if fastest and lat.get(greenest) else None,
        },
    }
    decision = load(folder, "decision.json")
    if decision:
        used = decision["decision"] if decision["decision"] in jpt else ORDINARY
        regret = jpt[used] / jpt[greenest] - 1
        sweep_energy = sum(c["energy_j"] for cells in table.values() for c in cells.values())
        saved = sweep_energy - decision["calibration_energy_j"]
        per_token_loss = jpt[used] - jpt[greenest]
        out["calibrate_then_decide"] = {
            "decision": decision["decision"], "reason": decision["reason"],
            "regret": regret, "within_2pct": regret <= 0.02,
            "calibration_energy_j": decision["calibration_energy_j"], "sweep_energy_j": sweep_energy,
            "calibration_share_of_sweep": decision["calibration_energy_j"] / sweep_energy if sweep_energy else None,
            "break_even_tokens": (saved / per_token_loss) if per_token_loss > 0 else None,
        }
    return out


def transfer(devices: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Leave-one-device-out: other devices' cost ratios + own acceptance -> predicted optimum."""
    out = {}
    for held in devices:
        others = [d for d in devices if d is not held and d["coefficients"]["verify_passes"] > 0]
        if not others:
            continue
        normalised = np.mean([[d["coefficients"][f] / d["coefficients"]["verify_passes"]
                               for f in energy_model.FEATURES] for d in others], axis=0)
        predictions = {}
        for c in held["admissible"]:
            depth, k = (int(x) for x in c.lstrip("d").split("_k"))
            if depth and depth not in held["alpha_by_depth"]:
                continue
            predictions[c] = energy_model.predicted_j_per_token(
                normalised, depth, k, held["alpha_by_depth"].get(depth, 0.0), LAYERS,
                held["mean_prompt_tokens"], held["mean_tokens"])
        if not predictions:
            continue
        chosen = min(predictions, key=predictions.get)
        greenest = held["fastest_vs_greenest"]["greenest"]
        jpt = held["j_per_token"]
        out[held["device"]] = {"predicted_optimum": chosen, "measured_optimum": greenest,
                               "regret": jpt[chosen] / jpt[greenest] - 1}
    return out


def cross_regret(devices: List[Dict[str, Any]]) -> Dict[str, Dict[str, Optional[float]]]:
    """Cost on device B of running device A's optimum (inadmissible on B -> None)."""
    out: Dict[str, Dict[str, Optional[float]]] = {}
    for a in devices:
        row = {}
        for b in devices:
            jpt, best = b["j_per_token"], b["fastest_vs_greenest"]["greenest"]
            row[b["device"]] = (jpt[a["optimum"]] / jpt[best] - 1) if a["optimum"] in b["admissible"] else None
        out[a["device"]] = row
    return out


def carbon(devices: List[Dict[str, Any]]) -> Dict[str, Any]:
    out = {}
    for d in devices:
        jpt = d["j_per_token"]
        saved_j = (jpt[ORDINARY] - jpt[d["optimum"]]) * 1e6  # per million tokens
        kwh = saved_j / 3.6e6
        out[d["device"]] = {"saved_wh_per_million_tokens": kwh * 1000,
                            "saved_g_co2_per_million_tokens": {k: kwh * v for k, v in GRID_G_PER_KWH.items()}}
    return out


def hypotheses(devices, transfer_result) -> Dict[str, Any]:
    optima = {d["device"]: d["optimum"] for d in devices}
    stable = [d for d in devices if d["optimum_stable"]]
    h1 = len({d["optimum"] for d in stable}) > 1
    savers = [d["device"] for d in devices
              if d["ratio_to_ordinary"] and d["ratio_to_ordinary"]["ci95"][1] < 1.0]
    ctd = [d["calibrate_then_decide"]["within_2pct"] for d in devices if "calibrate_then_decide" in d]
    return {
        "H1_optimum_differs": {"confirmed": h1, "optima": optima,
                               "stable_devices": [d["device"] for d in stable]},
        "H2_saves_somewhere": {"confirmed": bool(savers), "devices": savers,
                               "note": "unadjusted bootstrap CI; Holm-adjusted test in review_analysis"},
        "H3_calibrate_then_decide": {"confirmed": sum(ctd) >= 3, "within_2pct": sum(ctd), "devices": len(ctd)},
        "H7_transfer": {"confirmed": bool(transfer_result) and all(
            v["regret"] <= 0.02 for v in transfer_result.values()), "by_device": transfer_result},
    }


def markdown(result: Dict[str, Any]) -> str:
    pct = lambda v: "n/a" if v is None else f"{100 * v:.1f} %"
    lines = ["# Cross-device comparison", "", f"Admission rule: **{result['rule']}**.", "",
             "| Device | Optimum (bootstrap share) | Ratio to ordinary (95% CI) | Draft/verify cost | Fastest | Energy penalty of fastest |",
             "|---|---|---|---|---|---|"]
    for d in result["devices"]:
        r = d["ratio_to_ordinary"]
        ratio = f"{r['ratio']:.3f} ({r['ci95'][0]:.3f}-{r['ci95'][1]:.3f})" if r else "n/a"
        fg = d["fastest_vs_greenest"]
        dv = d["cost_ratios"]["draft_over_verify"]
        lines.append(f"| {d['device']} | {d['optimum']} ({d['optimum_bootstrap_share']:.2f}) | {ratio} | "
                     f"{'n/a' if dv is None else f'{dv:.3f}'} | {fg['fastest']} | {pct(fg['energy_penalty_of_fastest'])} |")
    lines += ["", "## Cross-regret (row = whose optimum, column = where it runs)", "",
              "| Optimum of \\ on | " + " | ".join(d["device"] for d in result["devices"]) + " |",
              "|---|" + "---|" * len(result["devices"])]
    for a, row in result["cross_regret"].items():
        lines.append(f"| {a} | " + " | ".join("inadmissible" if v is None else pct(v) for v in row.values()) + " |")
    lines += ["", "## Calibrate-then-decide", "", "| Device | Decision | Regret | Calibration / sweep energy | Reason |",
              "|---|---|---|---|---|"]
    for d in result["devices"]:
        c = d.get("calibrate_then_decide")
        if c:
            lines.append(f"| {d['device']} | {c['decision']} | {pct(c['regret'])} | {pct(c['calibration_share_of_sweep'])} | {c['reason']} |")
    lines += ["", "## Leave-one-device-out transfer", "", "| Device | Predicted | Measured | Regret |", "|---|---|---|---|"]
    for dev, t in result["transfer"].items():
        lines.append(f"| {dev} | {t['predicted_optimum']} | {t['measured_optimum']} | {pct(t['regret'])} |")
    lines += ["", "## Energy and CO2 saved per million tokens (optimum vs ordinary)", ""]
    grids = list(GRID_G_PER_KWH)
    lines += ["| Device | Wh | " + " | ".join(f"g CO2, {g}" for g in grids) + " |", "|---|---|" + "---|" * len(grids)]
    for dev, c in result["carbon"].items():
        lines.append(f"| {dev} | {c['saved_wh_per_million_tokens']:.1f} | " +
                     " | ".join(f"{c['saved_g_co2_per_million_tokens'][g]:.1f}" for g in grids) + " |")
    lines += ["", "## Hypotheses", ""]
    for h, v in result["hypotheses"].items():
        lines.append(f"- **{h}**: {'confirmed' if v['confirmed'] else 'not confirmed'}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", action="append", required=True, help='"Label=folder"')
    parser.add_argument("--rule", choices=("strict", "margin", "unfiltered"), default="margin")
    parser.add_argument("--bootstraps", type=int, default=1000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    devices = []
    for spec in args.device:
        label, folder = spec.split("=", 1)
        devices.append(device_summary(label, Path(folder), args.rule, args.bootstraps))
    transfer_result = transfer(devices)
    result = {"rule": args.rule, "devices": devices, "cross_regret": cross_regret(devices),
              "transfer": transfer_result, "carbon": carbon(devices),
              "hypotheses": hypotheses(devices, transfer_result), "grid_g_per_kwh": GRID_G_PER_KWH}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    args.output.with_suffix(".md").write_text(markdown(result), encoding="utf-8")
    print(markdown(result))


if __name__ == "__main__":
    main()
