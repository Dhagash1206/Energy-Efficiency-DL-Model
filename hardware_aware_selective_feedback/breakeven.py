"""Break-even law for self-speculative decoding energy (docs/research_plan.md H1/H2).

The zero-parameter cost model (cost_model_check.py) gives, per cycle,

    ratio = (k_eff * c + 1) / tokens_per_cycle,      c = (d * layer + head) / full pass

and every cycle commits its accepted drafts plus one token from the verifying pass, so
tokens_per_cycle = 1 + alpha * k_eff (alpha = accepted / drafted). Substituting,

    ratio < 1   <=>   k_eff * c + 1 < 1 + alpha * k_eff   <=>   c < alpha.

Speculation saves energy exactly when one draft step costs less (as a fraction of a full
pass) than the probability that its token is accepted; the saving is
1 - (k_eff * c + 1) / (alpha * k_eff + 1). With a verification overhead of gamma passes per
cycle (the CPU, post hoc in cost_model_check) the threshold becomes c < alpha - gamma / k_eff.

This script checks the law three ways, on data already measured:
  1. per configuration in each development sweep: predicted vs measured sign of the saving;
  2. per request (paired with ordinary decoding of the same prompt and repeat): does
     alpha_request > c predict that this request saved energy?
  3. draft-head ablation (Kaggle run A, diag_1b_dv.json): full head vs 32k/16k/8k draft heads;
     the head size changes c only, so the model must predict each measured ratio from the
     head size alone, and gives the break-even head size V* where c(V*) = alpha.

    python -m hardware_aware_selective_feedback.breakeven --output results/review/h1/breakeven.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

from hardware_aware_selective_feedback.cost_model_check import SHAPES, rows_for, spearman, unit_costs

ROOT = Path(__file__).resolve().parent / "results" / "review"
SWEEPS = [  # label, path, arch (same development sweeps as h1/cost_model_check)
    ("T4 1B", ROOT / "t4" / "p4_sweep.json", "llama3.2-1b"),
    ("Arc iGPU 1B", ROOT / "final_xpu" / "p4_sweep.json", "llama3.2-1b"),
    ("CPU 1B", ROOT / "final_cpu" / "p4_sweep.json", "llama3.2-1b"),
    ("T4 Llama2-7B", ROOT / "t4_diag" / "p4_sweep_7b_hf.json", "llama2-7b"),
]
DIAG_DV = ROOT / "t4_improve" / "diag_1b_dv.json"
COST_MODEL = ROOT / "h1" / "cost_model_check.json"


def config_level(path: Path, arch: str, gamma: Optional[float]) -> Dict:
    rows = rows_for(path, arch)
    out = []
    for r in rows:
        alpha, c, k = r["acceptance"], r["draft_cost"], r["k_eff"]
        out.append({
            "config": r["config"], "alpha": alpha, "draft_cost": c, "margin": alpha - c,
            "tokens_per_cycle": r["tokens_per_cycle"], "identity_tpc": 1 + alpha * k,
            "predicted_ratio": r["ideal"], "measured_ratio": r["measured"],
            "predicted_save": alpha > c, "measured_save": r["measured"] < 1,
            "predicted_save_gamma": (alpha > c + gamma / k) if gamma is not None and k else None,
        })
    agree = sum(o["predicted_save"] == o["measured_save"] for o in out)
    res = {"configs": out, "agree": agree, "n": len(out),
           "max_identity_gap": max(abs(o["tokens_per_cycle"] - o["identity_tpc"]) for o in out)}
    if gamma is not None:
        res["agree_gamma"] = sum(o["predicted_save_gamma"] == o["measured_save"] for o in out)
        res["gamma"] = gamma
    return res


def request_level(path: Path, arch: str, gamma: Optional[float]) -> Dict:
    sweep = json.loads(path.read_text(encoding="utf-8"))
    layer, head, _ = unit_costs(arch)
    ordinary = {}
    for rec in sweep["sweep_records"]:
        if rec["depth"] == 0:
            for q in rec["requests"]:
                if q.get("energy_j") and q["generated_tokens"]:
                    ordinary[(q["prompt_id"], q.get("repeat", 0))] = q["energy_j"] / q["generated_tokens"]
    pts = []
    for rec in sweep["sweep_records"]:
        d = rec["depth"]
        if d == 0:
            continue
        c = d * layer + head
        for q in rec["requests"]:
            base = ordinary.get((q["prompt_id"], q.get("repeat", 0)))
            if not base or not q.get("energy_j") or not q["cycles"] or not q["drafted_tokens"]:
                continue
            alpha = q["accepted_drafts"] / q["drafted_tokens"]
            k = q["drafted_tokens"] / q["cycles"]
            tpc = q["generated_tokens"] / q["cycles"]
            pts.append({"config": f"d{d}_k{rec['draft_length']}", "prompt_id": q["prompt_id"],
                        "alpha": alpha, "draft_cost": c, "margin": alpha - c,
                        "predicted_ratio": (k * c + 1) / tpc,
                        "measured_ratio": q["energy_j"] / q["generated_tokens"] / base,
                        "gamma_threshold": (alpha - gamma / k) if gamma is not None else None})

    def agreement(points, key="margin", band=0.0):
        sel = [p for p in points if abs(p[key] if key == "margin" else p["gamma_threshold"] - p["draft_cost"]) > band]
        if key == "margin":
            ok = sum((p["margin"] > 0) == (p["measured_ratio"] < 1) for p in sel)
        else:
            ok = sum((p["gamma_threshold"] > p["draft_cost"]) == (p["measured_ratio"] < 1) for p in sel)
        return {"n": len(sel), "agree": ok, "share": ok / len(sel) if sel else None}

    res = {"requests": len(pts),
           "agreement_all": agreement(pts),
           "agreement_outside_0.1": agreement(pts, band=0.1),
           "spearman_predicted_vs_measured": spearman([p["predicted_ratio"] for p in pts],
                                                      [p["measured_ratio"] for p in pts]) if len(pts) > 2 else None,
           "points": pts}
    if gamma is not None:
        res["agreement_gamma_all"] = agreement(pts, key="gamma")
    return res


def head_ablation(path: Path, arch: str = "llama3.2-1b") -> Dict:
    diag = json.loads(path.read_text(encoding="utf-8"))
    s = diag["summary"]
    base = s["engine:d0_k0"]["j_per_token"]
    lean = s.get("hf_loop:d0_k0", {}).get("j_per_token")
    h, _, vocab, _, _ = SHAPES[arch]
    agg = defaultdict(lambda: {"drafted": 0, "accepted": 0, "cycles": 0, "tokens": 0})
    for r in diag["rows"]:
        if r["impl"].startswith("spec") and r.get("cycles"):
            a = agg[(r["impl"], r["config"])]
            for k_src, k_dst in (("drafted", "drafted"), ("accepted", "accepted"), ("cycles", "cycles"),
                                 ("tokens", "tokens")):
                a[k_dst] += r[k_src]
    layer, _, _ = unit_costs(arch)
    full = None
    out = []
    for (impl, cfg), a in sorted(agg.items()):
        v = vocab if impl == "spec" else int(impl[len("spec_dv"):])
        d = int(cfg.split("_")[0][1:])
        _, head_v, _ = unit_costs(arch, head_vocab=v)
        c = d * layer + head_v
        alpha = a["accepted"] / a["drafted"]
        k = a["drafted"] / a["cycles"]
        tpc = a["tokens"] / a["cycles"]
        measured = s[f"{impl}:{cfg}"]["j_per_token"] / base
        head_unit = unit_costs(arch, head_vocab=1)[1]  # one vocabulary row, in passes
        v_star = (alpha - d * layer) / head_unit       # head size at which c = alpha
        out.append({"impl": impl, "config": cfg, "head_vocab": v, "draft_cost": c, "alpha": alpha,
                    "k_eff": k, "tokens_per_cycle": tpc,
                    "predicted_ratio": (k * c + 1) / tpc, "measured_ratio": measured,
                    "measured_ratio_vs_lean": s[f"{impl}:{cfg}"]["j_per_token"] / lean if lean else None,
                    "breakeven_head_vocab": v_star})
    for o in out:  # change from the full head of the same config, predicted vs measured
        f = next(x for x in out if x["config"] == o["config"] and x["impl"] == "spec")
        o["predicted_change_vs_full"] = o["predicted_ratio"] / f["predicted_ratio"] - 1
        o["measured_change_vs_full"] = o["measured_ratio"] / f["measured_ratio"] - 1
    p = [o["predicted_ratio"] for o in out]
    m = [o["measured_ratio"] for o in out]
    return {"source": str(path), "engine_ordinary_j_per_token": base, "lean_ordinary_j_per_token": lean,
            "points": out, "mae": sum(abs(x - y) for x, y in zip(p, m)) / len(out),
            "spearman": spearman(p, m)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    cm = json.loads(COST_MODEL.read_text(encoding="utf-8")) if COST_MODEL.exists() else {}
    result = {"law": "save iff draft_cost < acceptance (zero-parameter, memory-bound verification)",
              "devices": {}}
    lines = ["# Break-even law: speculation saves energy iff c < alpha", "",
             "c = cost of one draft step as a fraction of a full forward pass (parameter counts); "
             "alpha = share of drafted tokens accepted. From the zero-parameter cost model with "
             "tokens per cycle = 1 + alpha k_eff: ratio < 1 exactly when c < alpha. With a verification "
             "overhead of gamma passes per cycle (CPU, post hoc) the threshold is c < alpha - gamma / k_eff.", "",
             "## 1. Per configuration (development sweeps)", "",
             "| Device / model | Configs | Sign agrees (c < alpha vs measured < 1) | With gamma | max abs(tpc - (1 + alpha k)) |",
             "|---|---:|---:|---:|---:|"]
    req_lines = ["", "## 2. Per request (each speculative request paired with ordinary decoding of the same prompt and repeat)", "",
                 "| Device / model | Requests | Sign agrees | Agrees where abs(alpha - c) > 0.1 | Spearman predicted vs measured ratio | With gamma |",
                 "|---|---:|---:|---:|---:|---:|"]
    for label, path, arch in SWEEPS:
        if not path.exists():
            continue
        gamma = cm.get(label, {}).get("gamma_full_fit") if label.startswith("CPU") else None
        cl = config_level(path, arch, gamma)
        rl = request_level(path, arch, gamma)
        result["devices"][label] = {"sweep": str(path), "arch": arch, "config_level": cl, "request_level": rl}
        g = f"{cl['agree_gamma']}/{cl['n']} (gamma {gamma:+.2f})" if gamma is not None else "n/a"
        lines.append(f"| {label} | {cl['n']} | {cl['agree']}/{cl['n']} | {g} | {cl['max_identity_gap']:.3f} |")
        a, b = rl["agreement_all"], rl["agreement_outside_0.1"]
        gg = rl.get("agreement_gamma_all")
        req_lines.append(f"| {label} | {rl['requests']} | {a['agree']}/{a['n']} ({a['share']:.0%}) | "
                         f"{b['agree']}/{b['n']} ({(b['share'] or 0):.0%}) | {rl['spearman_predicted_vs_measured']:.2f} | "
                         f"{(str(gg['agree']) + '/' + str(gg['n'])) if gg else 'n/a'} |")
    lines += req_lines
    lines += ["", "Per-configuration detail (alpha, c, margin alpha - c, predicted and measured ratio):", ""]
    for label, dv in result["devices"].items():
        lines += [f"### {label}", "", "| Config | alpha | c | alpha - c | Predicted | Measured |", "|---|---:|---:|---:|---:|---:|"]
        for o in sorted(dv["config_level"]["configs"], key=lambda o: o["measured_ratio"]):
            lines.append(f"| {o['config']} | {o['alpha']:.3f} | {o['draft_cost']:.3f} | {o['margin']:+.3f} | "
                         f"{o['predicted_ratio']:.3f} | {o['measured_ratio']:.3f} |")
        lines.append("")
    if DIAG_DV.exists():
        hd = head_ablation(DIAG_DV)
        result["head_ablation"] = hd
        lines += ["## 3. Draft-head ablation (T4 1B, Kaggle run A, 12 calibration prompts, 128 tokens)", "",
                  "Only the draft head changes, so only c changes; the model predicts each ratio from the head size alone. "
                  "Ratios against the engine's ordinary decoding (the cost model's reference); last column against the lean ordinary loop. "
                  "V* = head size at which c = alpha (larger heads cannot save energy at this acceptance).", "",
                  "| Config | Draft head | c | alpha | Predicted | Measured | Predicted change vs full head | Measured change | Measured vs lean | V* |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for o in sorted(hd["points"], key=lambda o: (o["config"], -o["head_vocab"])):
            lines.append(f"| {o['config']} | {o['head_vocab']:,} | {o['draft_cost']:.3f} | {o['alpha']:.3f} | "
                         f"{o['predicted_ratio']:.3f} | {o['measured_ratio']:.3f} | {o['predicted_change_vs_full']:+.1%} | "
                         f"{o['measured_change_vs_full']:+.1%} | {o['measured_ratio_vs_lean']:.3f} | {o['breakeven_head_vocab']:,.0f} |")
        vmax = max(o["breakeven_head_vocab"] for o in hd["points"])
        lines += ["", f"MAE {hd['mae']:.3f}, Spearman {hd['spearman']:.2f} over {len(hd['points'])} points. "
                  + ("Fails the pre-set accuracy criterion (MAE <= 0.05): " if hd["mae"] > 0.05 else "")
                  + "the model ranks the heads but overstates what a smaller head saves.", "",
                  "Reading the table:", "",
                  "- **Fixed floor in the reduced head.** The model scales the head cost with the number of ids, so it "
                  "predicts 8k < 16k < 32k by a clear step; measured, the three sizes are within a few percent of each other. "
                  "Below about 32k ids the head is likely no longer the main cost (not measured separately: the final norm, the id gather "
                  "and launch overhead of a small matmul remain). The model omits such fixed costs, so it overstates the saving of a smaller head.",
                  f"- **V\\* above the full vocabulary** (up to {vmax:,.0f} vs {128256:,} ids) means the full head is already "
                  "below break-even at this acceptance: the reduced head makes a configuration that already saves save more; "
                  "it does not turn a losing configuration into a winning one here."]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    args.output.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
