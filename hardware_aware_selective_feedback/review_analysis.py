"""Review-response statistics for live experiment reports (run.py JSON).

Addresses the reviewer's statistical points directly:

* Small samples: reports the number of prompt clusters, an exact (or Monte
  Carlo) sign-flip permutation test on cluster means, and the minimum
  detectable effect (MDE) at 80% power, so a null result is stated as
  "no difference larger than MDE", not "adaptive fails".
* Null results: two one-sided tests (TOST) against an equivalence margin
  (default 5% of the baseline's mean request energy). Only a TOST pass
  supports "equivalent"; a CI crossing zero without TOST is "inconclusive".
* Boundary: host-power sensitivity (GPU board energy + P_host x latency) and,
  when the run recorded it, measured CPU-package energy from the secondary
  counter, so conclusions are checked beyond the GPU board.
* Realism and thermal control: stop reasons, committed lengths and GPU
  temperatures per policy.

Several reports (e.g. two GPUs or two seeds) can be pooled; clusters are then
(report, prompt) pairs.
"""

import argparse
import itertools
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_COMPARISONS = (
    ("fixed", "ordinary"),
    ("adaptive", "ordinary"),
    ("adaptive", "fixed"),
    ("bandit", "fixed"),
    ("frozen_context", "fixed"),
    ("del", "fixed"),
)
# Pre-registered primary family (analysis_plan.md section 6): fixed vs ordinary and
# every controller vs the frozen fixed configuration. Holm-corrected together.
PRIMARY_COMPARISONS = (
    ("fixed", "ordinary"),
    ("adaptive", "fixed"),
    ("bandit", "fixed"),
    ("thompson", "fixed"),
    ("exp3", "fixed"),
    ("dynamic_k", "fixed"),
    ("frozen_context", "fixed"),
    ("del", "fixed"),
)
PRIMARY_MARGIN = 0.03  # TOST bound on the J/token ratio, analysis_plan.md section 6
HOST_POWERS_W = (0.0, 15.0, 30.0, 45.0)


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    index = min(len(sorted_values) - 1, max(0, int(q * len(sorted_values))))
    return sorted_values[index]


def cluster_means(pairs: List[Tuple[Any, float]]) -> Dict[Any, float]:
    grouped = defaultdict(list)
    for cluster, diff in pairs:
        grouped[cluster].append(diff)
    return {c: sum(v) / len(v) for c, v in grouped.items()}


def bootstrap_ci(means: List[float], level: float, samples: int, seed: int) -> Tuple[float, float]:
    rng = random.Random(seed)
    n = len(means)
    boots = sorted(sum(means[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples))
    alpha = (1 - level) / 2
    return _percentile(boots, alpha), _percentile(boots, 1 - alpha)


def sign_flip_p(means: List[float], samples: int = 20000, seed: int = 0) -> float:
    """Two-sided permutation p-value for mean cluster difference = 0.

    Exact over all 2^n sign patterns when n <= 16, Monte Carlo otherwise.
    Valid for small n, unlike percentile bootstrap.
    """
    n = len(means)
    observed = abs(sum(means))
    if n <= 16:
        count = total = 0
        for signs in itertools.product((1, -1), repeat=n):
            total += 1
            count += abs(sum(s * m for s, m in zip(signs, means))) >= observed - 1e-12
        return count / total
    rng = random.Random(seed)
    count = sum(
        abs(sum(m if rng.random() < 0.5 else -m for m in means)) >= observed - 1e-12
        for _ in range(samples)
    )
    return (count + 1) / (samples + 1)


def tost(means: List[float], margin: float) -> Dict[str, Any]:
    """Two one-sided t-tests on cluster means against +/- margin (alpha = 0.05)."""
    n = len(means)
    if n < 2:
        return {"equivalent": False, "reason": "fewer than 2 clusters"}
    mean = statistics.fmean(means)
    se = statistics.stdev(means) / math.sqrt(n)
    if se == 0:
        return {"equivalent": abs(mean) < margin, "p_lower": 0.0, "p_upper": 0.0}
    t_lower = (mean + margin) / se
    t_upper = (mean - margin) / se
    p_lower = 1 - _t_cdf(t_lower, n - 1)
    p_upper = _t_cdf(t_upper, n - 1)
    return {
        "equivalent": max(p_lower, p_upper) < 0.05,
        "p_lower": p_lower,
        "p_upper": p_upper,
        "p_tost": max(p_lower, p_upper),
    }


def _t_cdf(t: float, df: int) -> float:
    """Student-t CDF via the regularized incomplete beta function."""
    x = df / (df + t * t)
    tail = 0.5 * _betainc(df / 2, 0.5, x)
    return 1 - tail if t > 0 else tail


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    log_front = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    )
    if x > (a + 1) / (a + b + 2):
        return 1 - _betainc(b, a, 1 - x)
    # Lentz continued fraction
    f, c, d = 1.0, 1.0, 0.0
    for i in range(400):
        m = i // 2
        if i == 0:
            num = 1.0
        elif i % 2 == 0:
            num = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
        else:
            num = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
        d = 1 + num * d
        d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1 + num / c if abs(c) > 1e-300 else 1e300
        f *= c * d
        if abs(1 - c * d) < 1e-12:
            break
    return math.exp(log_front) * (f - 1) / a


def minimum_detectable_effect(means: List[float]) -> Optional[float]:
    """Smallest true mean difference detectable with 80% power at alpha = 0.05."""
    if len(means) < 2:
        return None
    return 2.8 * statistics.stdev(means) / math.sqrt(len(means))


def load_rows(reports: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for index, report in enumerate(reports):
        for row in report.get("rows", []):
            if row.get("split") == "test":
                rows.append(dict(row, _cluster=(index, row["prompt_id"])))
    return rows


def request_value(row: Dict[str, Any], metric: str, host_w: float = 0.0) -> Optional[float]:
    energy = row.get("energy_j")
    if metric == "latency_s":
        return row.get("latency_s")
    if metric == "cpu_plus_gpu_j":
        cpu = row.get("cpu_energy_j")
        return None if energy is None or cpu is None else energy + cpu
    if energy is None:
        return None
    value = energy + host_w * row["latency_s"]
    if metric == "energy_j_per_token":
        return value / max(1, row["generated_tokens"])
    return value


def compare(
    rows, candidate, baseline, metric="energy_j", host_w=0.0, margin_fraction=0.05, samples=4000
) -> Dict[str, Any]:
    table = {(r["policy"], r["_cluster"], r.get("repeat", 0)): r for r in rows}
    pairs, base_values = [], []
    for r in rows:
        if r["policy"] != candidate:
            continue
        b = table.get((baseline, r["_cluster"], r.get("repeat", 0)))
        if b is None:
            continue
        bv, cv = request_value(b, metric, host_w), request_value(r, metric, host_w)
        if bv is None or cv is None:
            continue
        pairs.append((r["_cluster"], bv - cv))
        base_values.append(bv)
    if not pairs:
        return {"error": "no matched pairs"}
    means = list(cluster_means(pairs).values())
    margin = margin_fraction * statistics.fmean(base_values)
    low95, high95 = bootstrap_ci(means, 0.95, samples, 1)
    low90, high90 = bootstrap_ci(means, 0.90, samples, 2)
    p = sign_flip_p(means)
    eq = tost(means, margin)
    mean = statistics.fmean(means)
    if p < 0.05 and low95 > 0:
        verdict = "candidate better (significant)"
    elif p < 0.05 and high95 < 0:
        verdict = "candidate worse (significant)"
    elif eq.get("equivalent"):
        verdict = f"equivalent within +/-{margin_fraction:.0%}"
    else:
        verdict = "inconclusive (no difference detected; not shown equivalent)"
    return {
        "candidate": candidate,
        "baseline": baseline,
        "metric": metric,
        "host_power_w": host_w,
        "clusters": len(means),
        "observations": len(pairs),
        "mean_diff_baseline_minus_candidate": mean,
        "relative_saving": mean / statistics.fmean(base_values),
        "ci95": [low95, high95],
        "ci90": [low90, high90],
        # Upper end of the 90% two-sided CI = one-sided 95% upper bound on the
        # candidate's saving: "candidate saves at most this much".
        "max_saving_one_sided_95": high90,
        "max_relative_saving_one_sided_95": high90 / statistics.fmean(base_values),
        "sign_flip_p": p,
        "equivalence_margin": margin,
        "tost": eq,
        "mde_80_power": minimum_detectable_effect(means),
        "verdict": verdict,
    }


def primary_ratio(rows, candidate, baseline, energy_key="dynamic_energy_j", exclude_capped=False,
                  samples=4000, seed=7) -> Dict[str, Any]:
    """Pre-registered primary metric: J/token as total energy / total tokens.

    Ratio candidate / baseline over matched (prompt, repeat) pairs; 95 % and 90 %
    CIs by bootstrapping prompts (all repeats of a prompt move together).
    Verdict: better if the 95 % CI is below 1, worse if above 1, equivalent if
    the 90 % CI lies inside 1 +/- PRIMARY_MARGIN (TOST), else inconclusive.
    """
    table = {(r["policy"], r["_cluster"], r.get("repeat", 0)): r for r in rows}
    clusters = defaultdict(lambda: [0.0, 0, 0.0, 0])  # cand E, cand T, base E, base T
    for r in rows:
        if r["policy"] != candidate:
            continue
        b = table.get((baseline, r["_cluster"], r.get("repeat", 0)))
        if b is None or r.get(energy_key) is None or b.get(energy_key) is None:
            continue
        if exclude_capped and (r.get("hit_token_limit") or b.get("hit_token_limit")):
            continue
        c = clusters[r["_cluster"]]
        c[0] += r[energy_key]; c[1] += r["generated_tokens"]
        c[2] += b[energy_key]; c[3] += b["generated_tokens"]
    if not clusters:
        return {"candidate": candidate, "baseline": baseline, "error": "no matched pairs"}
    values = list(clusters.values())

    def ratio(sample):
        ce, ct, be, bt = (sum(v[i] for v in sample) for i in range(4))
        return (ce / ct) / (be / bt) if ct and bt and be else float("nan")

    point = ratio(values)
    rng = random.Random(seed)
    n = len(values)
    boots = sorted(ratio([values[rng.randrange(n)] for _ in range(n)]) for _ in range(samples))
    ci95 = (_percentile(boots, 0.025), _percentile(boots, 0.975))
    ci90 = (_percentile(boots, 0.05), _percentile(boots, 0.95))
    # Two-sided bootstrap p-value for ratio = 1.
    p = min(1.0, 2 * min(sum(b >= 1 for b in boots), sum(b <= 1 for b in boots)) / samples)
    if ci95[1] < 1:
        verdict = "candidate better"
    elif ci95[0] > 1:
        verdict = "candidate worse"
    elif 1 - PRIMARY_MARGIN < ci90[0] and ci90[1] < 1 + PRIMARY_MARGIN:
        verdict = f"equivalent within +/-{PRIMARY_MARGIN:.0%}"
    else:
        verdict = "inconclusive"
    return {"candidate": candidate, "baseline": baseline, "energy": energy_key,
            "exclude_capped": exclude_capped, "prompts": n, "ratio": point,
            "saving": 1 - point, "ci95": list(ci95), "ci90": list(ci90), "p_bootstrap": p,
            "verdict": verdict}


def holm(results: List[Dict[str, Any]]) -> None:
    """Holm step-down adjustment of p_bootstrap, in place (key p_holm)."""
    valid = sorted((r for r in results if "p_bootstrap" in r), key=lambda r: r["p_bootstrap"])
    m, running = len(valid), 0.0
    for i, r in enumerate(valid):
        running = max(running, min(1.0, (m - i) * r["p_bootstrap"]))
        r["p_holm"] = running
        # A CI that excludes 1 is only called a difference if it survives Holm.
        if r["verdict"].startswith("candidate") and running >= 0.05:
            r["verdict"] += " (nominal only; Holm p >= 0.05)"


def primary_analysis(rows, samples=4000) -> Dict[str, Any]:
    policies = {r["policy"] for r in rows}
    family = [(c, b) for c, b in PRIMARY_COMPARISONS if c in policies and b in policies]
    out = {}
    for label, kwargs in (("dynamic", {"energy_key": "dynamic_energy_j"}),
                          ("raw", {"energy_key": "energy_j"}),
                          ("dynamic_no_cap", {"energy_key": "dynamic_energy_j", "exclude_capped": True})):
        results = [primary_ratio(rows, c, b, samples=samples, **kwargs) for c, b in family]
        holm(results)
        out[label] = results
    return out


def length_and_thermal_summary(rows) -> Dict[str, Any]:
    out = {}
    by_dataset = defaultdict(list)
    for r in rows:
        if r["policy"] == "ordinary":
            by_dataset[r["dataset"]].append(r)
    for dataset, group in by_dataset.items():
        lengths = sorted(r["generated_tokens"] for r in group)
        reasons = defaultdict(int)
        for r in group:
            # The decoders do not set finish_reason (run.py defaults it to "length"),
            # so use the explicit cap flag when it was recorded.
            if "hit_token_limit" in r:
                reasons["token cap" if r["hit_token_limit"] else "stop/EOS"] += 1
            else:
                reasons[r.get("finish_reason") or "unknown"] += 1
        out[dataset] = {
            "requests": len(group),
            "median_tokens": statistics.median(lengths),
            "min_tokens": lengths[0],
            "max_tokens": lengths[-1],
            "finish_reasons": dict(reasons),
        }
    temps = defaultdict(list)
    for r in rows:
        if r.get("gpu_temp_c_end") is not None:
            temps[r["policy"]].append(r["gpu_temp_c_end"])
    thermal = {
        p: {"mean_c": statistics.fmean(v), "max_c": max(v), "min_c": min(v)}
        for p, v in temps.items()
    }
    cpu_measured = any(r.get("cpu_energy_j") is not None for r in rows)
    return {"lengths": out, "thermal": thermal, "cpu_energy_measured": cpu_measured}


def analyze(reports, comparisons=DEFAULT_COMPARISONS, margin_fraction=0.05, samples=4000):
    rows = load_rows(reports)
    policies = {r["policy"] for r in rows}
    comparisons = [(c, b) for c, b in comparisons if c in policies and b in policies]
    result = {"reports": len(reports), "comparisons": [], "host_sensitivity": []}
    for metric in ("energy_j", "energy_j_per_token", "latency_s"):
        for c, b in comparisons:
            result["comparisons"].append(compare(rows, c, b, metric, 0.0, margin_fraction, samples))
    for host_w in HOST_POWERS_W:
        for c, b in comparisons:
            result["host_sensitivity"].append(
                compare(rows, c, b, "energy_j", host_w, margin_fraction, samples)
            )
    if any(r.get("cpu_energy_j") is not None for r in rows):
        for c, b in comparisons:
            result["comparisons"].append(
                compare(rows, c, b, "cpu_plus_gpu_j", 0.0, margin_fraction, samples)
            )
    datasets = sorted({r["dataset"] for r in rows})
    result["per_dataset"] = {
        d: [
            compare([r for r in rows if r["dataset"] == d], c, b, "energy_j", 0.0, margin_fraction,
                    samples)
            for c, b in comparisons
        ]
        for d in datasets
    }
    result["realism_and_thermal"] = length_and_thermal_summary(rows)
    result["primary"] = primary_analysis(rows, samples)
    return result


def _fmt(x, spec="+.3f"):
    return "n/a" if x is None else format(x, spec)


def markdown(result: Dict[str, Any]) -> str:
    lines = [
        "# Review statistics: equivalence, permutation tests, boundary sensitivity",
        "",
        "Differences are baseline minus candidate (positive = candidate saves). Clusters are",
        "prompts (per report). p = exact/MC sign-flip permutation test on cluster means.",
        f"TOST uses a +/- margin of {result.get('margin_fraction', 0.03):.0%} of the baseline mean; "
        "MDE = smallest difference",
        "detectable with 80% power at this sample size.",
        "",
        "## Primary metric (analysis_plan.md section 2): J/token = total energy / total tokens",
        "",
        "Ratio candidate / baseline (< 1 = candidate saves). 95 % CI by prompt bootstrap;",
        f"equivalent = 90 % CI inside 1 +/- {PRIMARY_MARGIN:.0%}; p = bootstrap, Holm over the family.",
        "",
    ]
    titles = {"dynamic": "Dynamic energy (idle subtracted), primary",
              "raw": "Raw GPU board energy",
              "dynamic_no_cap": "Dynamic energy, requests that hit the token cap excluded (H10)"}
    for label, results in result.get("primary", {}).items():
        lines += [f"### {titles.get(label, label)}", "",
                  "| Candidate vs baseline | Prompts | Ratio | Saving | 95% CI | p (Holm) | Verdict |",
                  "|---|---:|---:|---:|---|---:|---|"]
        for r in results:
            if "error" in r:
                continue
            lines.append(f"| `{r['candidate']}` vs `{r['baseline']}` | {r['prompts']} | {r['ratio']:.3f} | "
                         f"{r['saving']:+.1%} | [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}] | "
                         f"{r.get('p_holm', float('nan')):.4f} | {r['verdict']} |")
        lines.append("")
    lines += [
        "## Secondary: per-request differences (mean over prompts)",
        "",
        "| Metric | Candidate vs baseline | Clusters | Mean diff | Saving | 95% CI | Max saving (1-sided 95%) | p | MDE | Verdict |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---|",
    ]
    for c in result["comparisons"]:
        if "error" in c:
            continue
        lines.append(
            f"| {c['metric']} | `{c['candidate']}` vs `{c['baseline']}` | {c['clusters']} | "
            f"{_fmt(c['mean_diff_baseline_minus_candidate'], '+.4f')} | {c['relative_saving']:+.1%} | "
            f"[{_fmt(c['ci95'][0], '+.4f')}, {_fmt(c['ci95'][1], '+.4f')}] | "
            f"{c['max_relative_saving_one_sided_95']:+.1%} | {c['sign_flip_p']:.4f} | "
            f"{_fmt(c['mde_80_power'], '.4f')} | {c['verdict']} |"
        )
    lines += [
        "",
        "## Host-power sensitivity (GPU board + P_host x latency, J/request)",
        "",
        "| P_host (W) | Candidate vs baseline | Saving | 95% CI | Verdict |",
        "|---:|---|---:|---|---|",
    ]
    for c in result["host_sensitivity"]:
        if "error" in c:
            continue
        lines.append(
            f"| {c['host_power_w']:.0f} | `{c['candidate']}` vs `{c['baseline']}` | "
            f"{c['relative_saving']:+.1%} | [{_fmt(c['ci95'][0])}, {_fmt(c['ci95'][1])}] | {c['verdict']} |"
        )
    lines += ["", "## Per-dataset (J/request)", ""]
    for dataset, comps in result["per_dataset"].items():
        lines += [f"### {dataset}", "", "| Candidate vs baseline | Clusters | Saving | 95% CI | p | Verdict |",
                  "|---|---:|---:|---|---:|---|"]
        for c in comps:
            if "error" in c:
                continue
            lines.append(
                f"| `{c['candidate']}` vs `{c['baseline']}` | {c['clusters']} | {c['relative_saving']:+.1%} | "
                f"[{_fmt(c['ci95'][0])}, {_fmt(c['ci95'][1])}] | {c['sign_flip_p']:.4f} | {c['verdict']} |"
            )
        lines.append("")
    rt = result["realism_and_thermal"]
    lines += ["## Output lengths (ordinary decoding)", "",
              "| Dataset | Requests | Median tokens | Min | Max | Finish reasons |", "|---|---:|---:|---:|---:|---|"]
    for d, s in rt["lengths"].items():
        lines.append(f"| {d} | {s['requests']} | {s['median_tokens']} | {s['min_tokens']} | "
                     f"{s['max_tokens']} | {s['finish_reasons']} |")
    if rt["thermal"]:
        lines += ["", "## GPU temperature at request end", "", "| Policy | Mean C | Min C | Max C |",
                  "|---|---:|---:|---:|"]
        for p, t in sorted(rt["thermal"].items()):
            lines.append(f"| {p} | {t['mean_c']:.1f} | {t['min_c']} | {t['max_c']} |")
    lines += ["", f"CPU package energy measured: {rt['cpu_energy_measured']}"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path, help="run.py JSON report(s) to pool")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--margin", type=float, default=0.03,
                        help="TOST margin, fraction of baseline (pre-registered: 0.03)")
    parser.add_argument("--samples", type=int, default=4000)
    args = parser.parse_args()
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in args.reports]
    result = analyze(reports, margin_fraction=args.margin, samples=args.samples)
    result["margin_fraction"] = args.margin
    result["inputs"] = [str(p) for p in args.reports]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    args.output.with_suffix(".md").write_text(markdown(result), encoding="utf-8")
    print(json.dumps({"output": str(args.output)}))


if __name__ == "__main__":
    main()
