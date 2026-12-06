"""H4a (docs/research_plan.md): how much can an online configuration controller gain at all?

From the T4 headroom run (every arm executed on every prompt, 2 repeats) this computes:
  * the gain ceilings over the frozen fixed configuration (best single arm in hindsight,
    best arm per task, best arm per prompt cross-fitted) and over the best fixed arm;
  * the noise an online learner sees: spread of J/token between requests of the same arm
    (unpaired, what a bandit observes) and between repeats of the same prompt (paired);
  * the requests needed per arm to tell two arms delta apart (two-sided 95 %, 80 % power);
  * the exploration cost of learning, n requests on each non-best arm at its measured excess
    cost, and the break-even horizon: requests after which the best possible gain repays it.
A controller that cannot repay its exploration within the deployment horizon cannot beat a
calibrated fixed choice; the measured E1 controllers are compared with this.
"""

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

Z = 1.96 + 0.84  # two-sided 95 %, 80 % power


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--headroom-run", type=Path, required=True, help="run.py report with arm_* rows")
    ap.add_argument("--headroom", type=Path, required=True, help="headroom.py output")
    ap.add_argument("--controllers", type=Path, help="review_analysis output with controller ratios")
    ap.add_argument("--delta", type=float, nargs="*", default=[0.02, 0.05])
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    run = json.loads(args.headroom_run.read_text(encoding="utf-8"))
    head = json.loads(args.headroom.read_text(encoding="utf-8"))
    arms = defaultdict(list)  # arm -> [(prompt, repeat, J/token)]
    for r in run["rows"]:
        p = r.get("policy", "")
        if p.startswith("arm_") and r.get("energy_j") is not None and r["generated_tokens"]:
            arms[p[4:]].append((r["prompt_id"], r["repeat"], r["energy_j"] / r["generated_tokens"]))
    cost = {a: sum(x[2] for x in v) / len(v) for a, v in arms.items()}  # mean of per-request J/token
    j_tok = head["config_j_per_token"]
    best = min(j_tok, key=j_tok.get)
    frozen = head["frozen"]

    def strat(name):
        return head["strategies"][name]["j_per_token"] if isinstance(head["strategies"][name], dict) \
            else head["strategies"][name]
    ceilings = {}
    for name in ("global_fixed", "per_dataset", "per_prompt_crossfit"):
        try:
            v = strat(name)
            ceilings[name] = {"vs_frozen": 1 - v / j_tok[frozen], "vs_best_fixed": 1 - v / j_tok[best]}
        except (KeyError, TypeError):
            pass

    # Noise: unpaired coefficient of variation within an arm, and paired repeat-to-repeat.
    cv_unpaired = statistics.median(
        statistics.stdev([x[2] for x in v]) / statistics.fmean([x[2] for x in v]) for v in arms.values())
    rep = []
    for v in arms.values():
        byp = defaultdict(dict)
        for pid, r, j in v:
            byp[pid][r] = j
        rep += [abs(math.log(d[0] / d[1])) / math.sqrt(2) for d in byp.values() if 0 in d and 1 in d]
    cv_repeat = statistics.median(rep) * 1.4826 if rep else None  # MAD -> sd

    need = {}
    for delta in args.delta:
        n = math.ceil(2 * (Z * cv_unpaired / delta) ** 2)
        excess = {a: j_tok[a] / j_tok[best] - 1 for a in j_tok if a != best}
        explore = n * sum(excess.values())             # in "requests at best cost" units
        gain = ceilings.get("per_dataset", {}).get("vs_best_fixed", 0.0)
        need[str(delta)] = {
            "requests_per_arm": n, "arms": len(j_tok), "exploration_requests": n * len(j_tok),
            "exploration_cost_request_equivalents": explore,
            "best_possible_gain_per_request (per-task oracle vs best fixed)": gain,
            "break_even_requests": math.ceil(explore / gain) if gain > 0 else None,
        }

    result = {"best_fixed": best, "frozen": frozen, "ceilings": ceilings,
              "cv_unpaired_within_arm": cv_unpaired, "cv_paired_repeat": cv_repeat,
              "requests_needed": need, "arm_mean_j_per_token": j_tok}
    if args.controllers:
        result["measured_controllers"] = json.loads(args.controllers.read_text(encoding="utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")

    lines = ["# H4a: the most an online controller can gain, and what learning it costs", "",
             f"Headroom run `{args.headroom_run.parent.name}`: {len(j_tok)} configurations; best fixed in hindsight `{best}`, "
             f"frozen `{frozen}`.", "", "| Ceiling | vs frozen | vs best fixed |", "|---|---:|---:|"]
    for k, v in ceilings.items():
        lines.append(f"| {k} | {v['vs_frozen']:.1%} | {v['vs_best_fixed']:.1%} |")
    lines += ["", f"Noise an online learner sees: J/token varies by {cv_unpaired:.0%} between requests "
              f"of the same configuration (different prompts); repeats of the same prompt differ by "
              f"{(cv_repeat or 0):.1%}.", "",
              "| Difference to detect | Requests per arm | Exploration requests | Exploration cost (requests at best cost) | Best gain per request | Break-even requests |",
              "|---:|---:|---:|---:|---:|---:|"]
    for d, v in need.items():
        g = v["best_possible_gain_per_request (per-task oracle vs best fixed)"]
        lines.append(f"| {float(d):.0%} | {v['requests_per_arm']} | {v['exploration_requests']} | "
                     f"{v['exploration_cost_request_equivalents']:.0f} | {g:.1%} | {v['break_even_requests']} |")
    args.output.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
