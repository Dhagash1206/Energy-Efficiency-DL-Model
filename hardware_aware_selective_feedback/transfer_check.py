"""H7 (docs/research_plan.md): choose a configuration on a device without measuring energy there.

Acceptance (tokens per cycle, drafted tokens per cycle) is a property of the model and the
prompts, not of the hardware. On memory-bound devices the cost of a draft step relative to a
full pass follows from parameter counts. So acceptance measured once, on any device, plus the
target model's shape predicts every configuration's energy ratio on another device.

Reports, for development sweeps given as "Label=path:arch":
  1. the cost model used as a decision rule on each sweep (its own acceptance): regret;
  2. cross-device transfer for every ordered pair with the same model: target ratios predicted
     from the SOURCE sweep's acceptance only; MAE, Spearman, regret of the predicted best;
  3. the i.i.d. acceptance formula (Leviathan et al.) vs measured tokens per cycle, to show why
     measured tokens per cycle is used.
Labelled post hoc for the existing pairs; new devices/models are predicted before their results
are opened (docs/prediction_*.md).
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

from hardware_aware_selective_feedback.cost_model_check import rows_for, spearman, unit_costs


def predict(source: Dict[str, Dict], arch: str) -> Dict[str, float]:
    layer, head, _ = unit_costs(arch)
    return {c: (r["k_eff"] * (r["depth"] * layer + head) + 1) / r["tokens_per_cycle"]
            for c, r in source.items()}


def score(pred: Dict[str, float], target: Dict[str, Dict]) -> Dict:
    common = sorted(set(pred) & set(target))
    p = [pred[c] for c in common]
    m = [target[c]["measured"] for c in common]
    pick = min(common, key=pred.get)
    best = min(common, key=lambda c: target[c]["measured"])
    return {"configs": len(common), "mae": sum(abs(a - b) for a, b in zip(p, m)) / len(common),
            "spearman": spearman(p, m), "predicted_best": pick, "measured_best": best,
            "regret": target[pick]["measured"] / target[best]["measured"] - 1,
            "predicted_ratio_of_pick": pred[pick], "measured_ratio_of_pick": target[pick]["measured"]}


def iid_tokens_per_cycle(acceptance: float, k: float) -> float:
    a = min(acceptance, 0.999999)
    return (1 - a ** (k + 1)) / (1 - a)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sweeps", nargs="+", help='"Label=path/to/p4_sweep.json:arch"')
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    points = {}
    for spec in args.sweeps:
        label, _, rest = spec.partition("=")
        path, _, arch = rest.rpartition(":")
        points[label] = {"arch": arch, "rows": {r["config"]: r for r in rows_for(Path(path), arch)}}

    own = {lab: score(predict(p["rows"], p["arch"]), p["rows"]) for lab, p in points.items()}
    transfer = {}
    for s, sp in points.items():
        for t, tp in points.items():
            if s != t and sp["arch"] == tp["arch"]:
                transfer[f"{s} -> {t}"] = score(predict(sp["rows"], tp["arch"]), tp["rows"])
    iid = {}
    for lab, p in points.items():
        errs = []
        for r in p["rows"].values():
            est = iid_tokens_per_cycle(r["acceptance"], r["k_eff"])
            errs.append((est - r["tokens_per_cycle"]) / r["tokens_per_cycle"])
        iid[lab] = {"mean_relative_error": sum(errs) / len(errs),
                    "max_abs_relative_error": max(abs(e) for e in errs)}

    result = {"own_acceptance": own, "transfer": transfer, "iid_tokens_per_cycle": iid,
              "note": "existing pairs are post hoc; new points are predicted before results are opened"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")

    lines = ["# H7: choosing a configuration without measuring energy on the device", "",
             "Cost model with zero fitted parameters; acceptance from the sweep named on the left.", "",
             "## Cost model as a decision rule (own acceptance)", "",
             "| Point | Configs | MAE | Spearman | Model's pick | Measured best | Regret |",
             "|---|---:|---:|---:|---|---|---:|"]
    for lab, s in own.items():
        lines.append(f"| {lab} | {s['configs']} | {s['mae']:.3f} | {s['spearman']:.2f} | "
                     f"{s['predicted_best']} | {s['measured_best']} | {s['regret']:.1%} |")
    lines += ["", "## Transfer: acceptance from one device, energy ratios predicted on another (post hoc)", "",
              "| Source -> target | Configs | MAE | Spearman | Pick | Measured best | Regret |",
              "|---|---:|---:|---:|---|---|---:|"]
    for lab, s in transfer.items():
        lines.append(f"| {lab} | {s['configs']} | {s['mae']:.3f} | {s['spearman']:.2f} | "
                     f"{s['predicted_best']} | {s['measured_best']} | {s['regret']:.1%} |")
    lines += ["", "## Why measured tokens per cycle (not the i.i.d. formula)", "",
              "| Point | Mean relative error of (1-a^(k+1))/(1-a) | Max abs error |", "|---|---:|---:|"]
    for lab, s in iid.items():
        lines.append(f"| {lab} | {s['mean_relative_error']:+.1%} | {s['max_abs_relative_error']:.1%} |")
    args.output.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
