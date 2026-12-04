"""Analytical energy model for early-exit self-speculative decoding.

Fits per-pass energy costs on measured requests, then predicts energy per
committed token for any (depth d, draft length k) from the acceptance rate.

Request energy (J) is modelled as linear in the work actually executed:

    E = c_draft * (drafted_tokens * d / L)     # draft layer-passes, in full-model units
      + c_verify * cycles                      # full-depth passes (verify, or ordinary steps)
      + c_pos * drafted_tokens                 # extra positions scored per verify pass
      + c_prefill * prompt_tokens              # prompt prefill
      + c_0                                    # fixed per-request cost

For ordinary decoding, cycles = generated tokens and drafted_tokens = 0.
With per-position acceptance alpha (i.i.d. model of Leviathan et al., 2023),
committed tokens per cycle are tau(alpha, k) = (1 - alpha^(k+1)) / (1 - alpha), so

    E/token ~= [c_draft * k * d / L + c_verify + c_pos * k] / tau(alpha_d, k)

Ordinary costs c_verify per token. Speculation pays off only when
tau(alpha, k) > 1 + (c_draft * d / L + c_pos) * k / c_verify. The model gives the
break-even acceptance per configuration, ranks configurations, and explains
why short drafts from a shallow exit win on a memory-bound laptop GPU, without
running every configuration on new hardware.

Outputs: coefficients, leave-one-prompt-out R^2, predicted vs measured J/token
per configuration (Spearman rank correlation), and break-even acceptance.
"""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from hardware_aware_selective_feedback.headroom import ARM

FEATURES = ("draft_layer_passes", "verify_passes", "draft_positions", "prompt_tokens", "intercept")


def _config(row) -> Optional[tuple]:
    if "config" in row:
        return tuple(row["config"])
    match = ARM.match(row.get("policy", ""))
    if match:
        return int(match.group(1)), int(match.group(2))
    if row.get("policy") == "ordinary":
        return (0, 0)
    # Policies that execute one fixed (depth, length) per request without
    # observers or in-request adaptation; dynamic_k, DEL and observed runs are excluded.
    single_config = ("fixed", "fixed_d12_k3", "never_observe", "bandit", "thompson", "exp3",
                     "adaptive", "frozen_context")
    if row.get("policy") in single_config and row.get("depth") is not None:
        return (row["depth"], row["draft_length"])
    return None


def load_requests(report: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for record in report.get("sweep_records", []):
        for req in record.get("requests", []):
            out.append(dict(req, config=(record["depth"], record["draft_length"])))
    for row in report.get("rows", []):
        if row.get("split") == "test" and not row.get("observed_exits") and _config(row):
            out.append(dict(row, config=_config(row)))
    return [
        r for r in out
        if r.get("energy_j") is not None and r.get("cycles") is not None and r.get("greedy_match", True)
    ]


def features(row, layers: int) -> List[float]:
    depth, _ = row["config"]
    drafted = row.get("drafted_tokens", 0) if depth else 0
    cycles = row["cycles"] if depth else row["generated_tokens"]
    return [
        drafted * depth / layers,
        cycles,
        drafted,
        row.get("prompt_tokens", 0),
        1.0,
    ]


def fit(rows, layers: int) -> np.ndarray:
    x = np.array([features(r, layers) for r in rows])
    y = np.array([r["energy_j"] for r in rows])
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    return coef


def r2(y, pred) -> float:
    y, pred = np.asarray(y), np.asarray(pred)
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return 1 - ss_res / ss_tot if ss_tot else float("nan")


def leave_one_prompt_out(rows, layers: int) -> float:
    prompts = sorted({r["prompt_id"] for r in rows})
    ys, preds = [], []
    for p in prompts:
        train = [r for r in rows if r["prompt_id"] != p]
        test = [r for r in rows if r["prompt_id"] == p]
        if len(train) < len(FEATURES) + 1:
            continue
        coef = fit(train, layers)
        for r in test:
            ys.append(r["energy_j"])
            preds.append(float(np.dot(coef, features(r, layers))))
    return r2(ys, preds) if ys else float("nan")


def tau(alpha: float, k: int) -> float:
    if alpha >= 1:
        return k + 1
    return (1 - alpha ** (k + 1)) / (1 - alpha)


def expected_accepted(alpha: float, k: int) -> float:
    return tau(alpha, k) - 1


def estimate_alpha(accepted_per_cycle: float, k: int) -> float:
    """Invert E[accepted | k] = tau(alpha, k) - 1 by bisection."""
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if expected_accepted(mid, k) < accepted_per_cycle:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def alphas_by_depth(rows) -> Dict[int, float]:
    by = defaultdict(list)
    for r in rows:
        d, k = r["config"]
        if d and r.get("cycles"):
            by[d].append((k, r["accepted_drafts"] / r["cycles"], r["cycles"]))
    out = {}
    for d, items in by.items():
        estimates, weights = [], []
        for k, acc, cycles in items:
            estimates.append(estimate_alpha(min(acc, k), k))
            weights.append(cycles)
        out[d] = sum(e * w for e, w in zip(estimates, weights)) / sum(weights)
    return out


def predicted_j_per_token(coef, depth, k, alpha, layers, prompt_tokens, tokens) -> float:
    c_draft, c_verify, c_pos, c_prefill, c0 = coef
    fixed = c_prefill * prompt_tokens + c0
    if depth == 0:
        return c_verify + fixed / tokens
    per_cycle = c_draft * k * depth / layers + c_verify + c_pos * k
    return per_cycle / tau(alpha, k) + fixed / tokens


def break_even_alpha(coef, depth, k, layers) -> Optional[float]:
    """Smallest acceptance at which (d, k) uses less energy per token than ordinary."""
    c_draft, c_verify, c_pos, _, _ = coef
    needed = (c_draft * k * depth / layers + c_verify + c_pos * k) / c_verify
    if needed > k + 1:
        return None  # cannot break even even with perfect acceptance
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if tau(mid, k) < needed:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def spearman(a: List[float], b: List[float]) -> float:
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        out = [0.0] * len(v)
        for rank, i in enumerate(order):
            out[i] = rank
        return out

    ra, rb = ranks(a), ranks(b)
    return float(np.corrcoef(ra, rb)[0, 1]) if len(a) > 2 else float("nan")


def analyze(fit_rows, eval_rows=None, layers=16) -> Dict[str, Any]:
    eval_rows = eval_rows or fit_rows
    coef = fit(fit_rows, layers)
    in_sample = r2([r["energy_j"] for r in fit_rows],
                   [float(np.dot(coef, features(r, layers))) for r in fit_rows])
    alphas = alphas_by_depth(eval_rows)
    mean_prompt = statistics.fmean(r.get("prompt_tokens", 0) for r in eval_rows)
    mean_tokens = statistics.fmean(r["generated_tokens"] for r in eval_rows)
    measured = defaultdict(lambda: [0.0, 0])
    for r in eval_rows:
        measured[r["config"]][0] += r["energy_j"]
        measured[r["config"]][1] += r["generated_tokens"]
    table = []
    for config, (energy, tokens) in sorted(measured.items()):
        d, k = config
        if d and d not in alphas:
            continue
        pred = predicted_j_per_token(coef, d, k, alphas.get(d, 0.0), layers, mean_prompt, mean_tokens)
        table.append({
            "config": f"d{d}_k{k}",
            "measured_j_per_token": energy / tokens,
            "predicted_j_per_token": pred,
            "alpha": alphas.get(d),
            "break_even_alpha": break_even_alpha(coef, d, k, layers) if d else None,
        })
    meas = [t["measured_j_per_token"] for t in table]
    pred = [t["predicted_j_per_token"] for t in table]
    best_measured = min(table, key=lambda t: t["measured_j_per_token"])["config"]
    best_predicted = min(table, key=lambda t: t["predicted_j_per_token"])["config"]
    return {
        "layers": layers,
        "coefficients": dict(zip(FEATURES, map(float, coef))),
        "r2_in_sample": in_sample,
        "r2_leave_one_prompt_out": leave_one_prompt_out(fit_rows, layers),
        "alpha_by_depth": alphas,
        "configs": table,
        "spearman_rank": spearman(meas, pred),
        "mean_abs_pct_error": statistics.fmean(abs(p - m) / m for p, m in zip(pred, meas)),
        "best_measured": best_measured,
        "best_predicted": best_predicted,
        "fit_requests": len(fit_rows),
        "eval_requests": len(eval_rows),
    }


def markdown(result: Dict[str, Any]) -> str:
    c = result["coefficients"]
    lines = [
        "# Analytical energy model",
        "",
        f"Fit on {result['fit_requests']} requests, evaluated on {result['eval_requests']}.",
        f"R^2 in-sample {result['r2_in_sample']:.3f}; leave-one-prompt-out "
        f"{result['r2_leave_one_prompt_out']:.3f}.",
        "",
        "| Coefficient | J |",
        "|---|---:|",
        f"| full-depth pass (verify / ordinary step), c_verify | {c['verify_passes']:.4f} |",
        f"| draft pass in full-model units, c_draft | {c['draft_layer_passes']:.4f} |",
        f"| extra verified position, c_pos | {c['draft_positions']:.4f} |",
        f"| prefill per prompt token, c_prefill | {c['prompt_tokens']:.5f} |",
        f"| per-request constant, c_0 | {c['intercept']:.4f} |",
        "",
        f"Draft cost relative to a full pass at equal depth: "
        f"{c['draft_layer_passes'] / c['verify_passes']:.2f} (1.0 = proportional to layers).",
        f"Extra verified position relative to a full pass: "
        f"{c['draft_positions'] / c['verify_passes']:.3f} (memory-bound regime: near 0).",
        "",
        f"Acceptance by draft depth: "
        + ", ".join(f"d{d}: {a:.3f}" for d, a in sorted(result["alpha_by_depth"].items())),
        "",
        "| Config | Measured J/tok | Predicted J/tok | alpha | Break-even alpha vs ordinary |",
        "|---|---:|---:|---:|---:|",
    ]
    for t in result["configs"]:
        be = "n/a" if t["break_even_alpha"] is None else f"{t['break_even_alpha']:.3f}"
        al = "-" if t["alpha"] is None else f"{t['alpha']:.3f}"
        lines.append(f"| {t['config']} | {t['measured_j_per_token']:.4f} | "
                     f"{t['predicted_j_per_token']:.4f} | {al} | {be} |")
    lines += [
        "",
        f"Spearman rank correlation (measured vs predicted): {result['spearman_rank']:.3f}; "
        f"mean absolute error {result['mean_abs_pct_error']:.1%}.",
        f"Best measured: `{result['best_measured']}`; best predicted: `{result['best_predicted']}`.",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit_report", type=Path, help="sweep report (or run report) to fit on")
    parser.add_argument("--eval-report", type=Path, default=None,
                        help="held-out report to validate predictions on (e.g. --headroom-arms run)")
    parser.add_argument("--layers", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fit_rows = load_requests(json.loads(args.fit_report.read_text(encoding="utf-8")))
    eval_rows = (
        load_requests(json.loads(args.eval_report.read_text(encoding="utf-8")))
        if args.eval_report else None
    )
    result = analyze(fit_rows, eval_rows, args.layers)
    result["inputs"] = {"fit": str(args.fit_report), "eval": str(args.eval_report)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    args.output.with_suffix(".md").write_text(markdown(result), encoding="utf-8")
    print(json.dumps({"output": str(args.output)}))


if __name__ == "__main__":
    main()
