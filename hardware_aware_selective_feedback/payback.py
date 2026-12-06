"""Calibration payback rule (docs/research_plan.md H4a/H6): when is finding the configuration worth it?

Deploy a speculative configuration only if the energy it is expected to save over the
deployment horizon repays the energy spent finding it:

    deploy  iff  H * s_LCB * E_req  >  E_cal        (payback horizon H* = E_cal / (s_LCB * E_req))

E_cal  energy of the micro calibration (6 configurations x 6 prompts, decision.json), counted
       in full as overhead (a dedicated calibration; on live traffic it is smaller);
s_LCB  lower end of the 95 % bootstrap interval of the predicted relative saving (decide.py);
       s_LCB <= 0 means abstain at any horizon;
E_req  ordinary-decoding energy per request on the device (development sweep, d0_k0).

Assumptions (stated, not proved): calibration prompts are exchangeable with deployment
requests; the interval is a prompt bootstrap over 6 prompts after choosing the best of
several configurations (selection makes it optimistic); energy per request is stationary.
The same accounting applied to an online learner (controller_bound.py: requests needed per
arm to resolve the arms, times the excess cost of the wrong arms) gives its break-even horizon;
both are reported side by side.

    python -m hardware_aware_selective_feedback.payback --output results/review/h1/payback.json
"""

import argparse
import json
from pathlib import Path

from hardware_aware_selective_feedback import decide, phase0

ROOT = Path(__file__).resolve().parent / "results" / "review"
DEVICES = [("Tesla T4", "t4"), ("Intel Arc iGPU", "final_xpu"), ("Intel Core Ultra CPU", "final_cpu"),
           ("RTX 3050 Laptop", "rtx3050"), ("RTX 4060 Laptop", "rtx4060")]
HORIZONS = (10, 100, 1000, 10000)


def ordinary_per_request(sweep_path: Path):
    s = json.loads(sweep_path.read_text(encoding="utf-8"))
    b = next(r for r in s["sweep_records"] if r["depth"] == 0)
    return b["total_energy_j"] / b["runs"], b["total_generated_tokens"] / b["runs"]


def assess(label: str, folder: Path) -> dict:
    dec = json.loads((folder / "decision.json").read_text(encoding="utf-8"))
    e_req, tok = ordinary_per_request(folder / "p4_sweep.json")
    out = {"device": label, "committed_decision": dec["decision"], "candidate": dec.get("candidate"),
           "calibration_energy_j": dec["calibration_energy_j"],
           "calibration_time_s": dec.get("calibration_time_s"),
           "ordinary_j_per_request": e_req, "tokens_per_request": tok,
           "calibration_cost_in_requests": dec["calibration_energy_j"] / e_req}
    variants = {"committed (strict rule)": dec}
    margins = folder / "margins.json"
    if margins.exists() and (folder / "micro_raw.json").exists():
        micro = json.loads((folder / "micro_raw.json").read_text(encoding="utf-8"))
        variants["margin rule (post hoc)"] = decide.decide(micro, phase0.load_margins(margins, 0.5), 500)
    out["variants"] = {}
    for name, d in variants.items():
        ci = d.get("saving_ci95")
        lcb = float(ci[0]) if ci else None
        v = {"decision": d["decision"], "candidate": d.get("candidate"),
             "predicted_saving": d.get("candidate_predicted_saving"), "saving_lcb": lcb}
        if lcb is not None and lcb > 0:
            v["payback_requests"] = dec["calibration_energy_j"] / (lcb * e_req)
            v["net_saving_share_at"] = {str(h): (h * lcb * e_req - dec["calibration_energy_j"]) / (h * e_req)
                                        for h in HORIZONS}
        else:
            v["payback_requests"] = None   # abstain: no horizon repays the calibration
        out["variants"][name] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--controller-bound", type=Path, default=ROOT / "h1" / "controller_bound.json")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    rows = [assess(label, ROOT / f) for label, f in DEVICES
            if (ROOT / f / "decision.json").exists() and (ROOT / f / "p4_sweep.json").exists()]
    bound = json.loads(args.controller_bound.read_text(encoding="utf-8")) if args.controller_bound.exists() else None
    result = {"rule": "deploy iff H * s_LCB * E_req > E_cal", "devices": rows,
              "online_learner_break_even_t4": bound["requests_needed"] if bound else None}

    lines = ["# Calibration payback: deploy only if the saving repays the search", "",
             "Deploy iff H x s_LCB x E_req > E_cal. E_cal = micro-calibration energy (all of it counted as overhead); "
             "s_LCB = lower 95 % bound of the predicted saving; E_req = ordinary energy per request. "
             "Payback horizon H* = E_cal / (s_LCB x E_req).", "",
             "| Device | Rule | Decision | Predicted saving | Lower bound | Calibration cost (ordinary requests) | Payback H* (requests) | Net saving at 100 / 1,000 / 10,000 requests |",
             "|---|---|---|---:|---:|---:|---:|---|"]
    for r in rows:
        for name, v in r["variants"].items():
            ps = f"{v['predicted_saving']:.1%}" if v["predicted_saving"] is not None else "n/a"
            lb = f"{v['saving_lcb']:.1%}" if v["saving_lcb"] is not None else "n/a"
            hstar = f"{v['payback_requests']:,.0f}" if v["payback_requests"] else "never (abstain)"
            net = " / ".join(f"{v['net_saving_share_at'][str(h)]:+.1%}" for h in (100, 1000, 10000)) \
                if v.get("net_saving_share_at") else "0 (ordinary decoding)"
            lines.append(f"| {r['device']} | {name} | {v['decision']} | {ps} | {lb} | "
                         f"{r['calibration_cost_in_requests']:.1f} | {hstar} | {net} |")
    if bound:
        lines += ["", "Online learner on the T4 (controller_bound.py, same accounting): break-even after "
                  + ", ".join(f"{v['break_even_requests']:,} requests to resolve a {float(d):.0%} difference"
                              for d, v in bound["requests_needed"].items() if v.get("break_even_requests"))
                  + ". The held-out runs had 60 requests per policy."]
    lines += ["", "Assumptions: calibration prompts exchangeable with deployment requests; the bound is a prompt "
              "bootstrap over 6 prompts taken after choosing the best configuration (optimistic); stationary energy "
              "per request. Calibration on live traffic would cost less than shown (its requests are served)."]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    args.output.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
