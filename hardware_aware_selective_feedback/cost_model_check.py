"""H1 (docs/research_plan.md): does a parameter-count cost model explain measured ratios?

For each speculative configuration (depth d, draft length k) in a development sweep:

    draft  = (d * layer + head) / full_pass        one draft step, in full passes
    ideal  = (k_eff * draft + c_verify) / tokens_per_cycle

with c_verify = 1 (memory-bound: verifying k+1 tokens costs one pass) for the zero-parameter
model. Two one-parameter reworks, each fitted per sweep and scored leave-one-config-out:
c_verify = 1 + beta * k_eff (cost grows with the drafted tokens; written before the check) and
c_verify = 1 + gamma (a constant extra cost per cycle; added after the first check showed the
CPU excess is roughly constant per cycle, so it is post hoc). k_eff is the mean number of drafted
tokens per cycle and tokens_per_cycle the mean committed tokens per cycle, both measured.
The measured ratio is the configuration's J/token over ordinary decoding's J/token in the
same sweep. Pass (fixed beforehand): mean absolute error <= 0.05 and Spearman >= 0.8.

    python -m hardware_aware_selective_feedback.cost_model_check \
        "T4 1B=results/review/t4/p4_sweep.json:llama3.2-1b" ... --output OUT.json
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

# hidden, layers, vocab, intermediate, kv_heads / heads
SHAPES = {
    "llama3.2-1b": (2048, 16, 128256, 8192, 8 / 32),
    "llama2-7b": (4096, 32, 32000, 11008, 1.0),
    "codellama-7b": (4096, 32, 32016, 11008, 1.0),
    "llama3-8b": (4096, 32, 128256, 14336, 8 / 32),
}
MAE_PASS, RHO_PASS = 0.05, 0.8


def unit_costs(arch: str, head_vocab: int = 0):
    h, layers, vocab, inter, kv = SHAPES[arch]
    layer = 2 * h * h + 2 * h * int(h * kv) + 3 * h * inter
    head = (head_vocab or vocab) * h
    full = layers * layer + vocab * h
    return layer / full, head / full, vocab * h / full


def spearman(a: List[float], b: List[float]) -> float:
    def ranks(x):
        order = sorted(range(len(x)), key=x.__getitem__)
        r = [0.0] * len(x)
        for pos, i in enumerate(order):
            r[i] = pos
        return r
    ra, rb = ranks(a), ranks(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra) ** 0.5
    vb = sum((y - mb) ** 2 for y in rb) ** 0.5
    return cov / (va * vb) if va and vb else float("nan")


def rows_for(path: Path, arch: str) -> List[Dict]:
    sweep = json.loads(path.read_text(encoding="utf-8"))
    recs = sweep["sweep_records"]
    layer, head, _ = unit_costs(arch)
    base = next(r for r in recs if r["depth"] == 0)
    b = base["energy_j_per_token"]
    out = []
    for r in recs:
        d, k = r["depth"], r["draft_length"]
        if d == 0 or r.get("energy_j_per_token") is None:
            continue
        reqs = r["requests"]
        tok = sum(q["generated_tokens"] for q in reqs)
        cyc = sum(q["cycles"] for q in reqs)
        drafted = sum(q["drafted_tokens"] for q in reqs)
        if not cyc:
            continue
        k_eff, tpc = drafted / cyc, tok / cyc
        draft = d * layer + head
        out.append({
            "config": f"d{d}_k{k}", "depth": d, "k": k, "k_eff": k_eff, "tokens_per_cycle": tpc,
            "acceptance": sum(q["accepted_drafts"] for q in reqs) / max(1, drafted),
            "draft_cost": draft, "draft_cost_without_head": d * layer,
            "measured": r["energy_j_per_token"] / b,
            "ideal": (k_eff * draft + 1) / tpc,
        })
    return out


FEATURES = {
    "beta": lambda r: r["k_eff"] / r["tokens_per_cycle"],   # per drafted token
    "gamma": lambda r: 1 / r["tokens_per_cycle"],           # per cycle
}


def fit(rows: List[Dict], feature) -> float:
    """Least squares for measured = ideal + coef * feature (closed form)."""
    xs = [feature(r) for r in rows]
    ys = [r["measured"] - r["ideal"] for r in rows]
    den = sum(x * x for x in xs)
    return sum(x * y for x, y in zip(xs, ys)) / den if den else 0.0


def evaluate(rows: List[Dict]) -> Dict:
    coefs = {}
    for name, feature in FEATURES.items():
        coefs[name] = fit(rows, feature)
        for i, r in enumerate(rows):
            rest = rows[:i] + rows[i + 1:]
            r[f"{name}_loo"] = r["ideal"] + (fit(rest, feature) if rest else 0.0) * feature(r)
    m = [r["measured"] for r in rows]

    def score(key):
        p = [r[key] for r in rows]
        mae = sum(abs(x - y) for x, y in zip(p, m)) / len(rows)
        rho = spearman(p, m)
        best_pred = min(rows, key=lambda r: r[key])
        best = min(rows, key=lambda r: r["measured"])
        return {"mae": mae, "spearman": rho, "pass": mae <= MAE_PASS and rho >= RHO_PASS,
                "predicted_best": best_pred["config"], "measured_best": best["config"],
                "regret": best_pred["measured"] / best["measured"] - 1}
    return {"beta_full_fit": coefs["beta"], "gamma_full_fit": coefs["gamma"],
            "zero_param": score("ideal"), "beta_loo": score("beta_loo"), "gamma_loo": score("gamma_loo")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sweeps", nargs="+", help='"Label=path/to/p4_sweep.json:arch"')
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    result, lines = {}, ["# H1: cost model vs measured energy ratios", "",
                         f"Pass: MAE <= {MAE_PASS} and Spearman >= {RHO_PASS}. "
                         "Zero-parameter model: verification costs one pass. One-parameter: "
                         "+beta per drafted token (pre-specified) or +gamma per cycle (post hoc), "
                         "fitted per sweep, scored leave-one-config-out.", ""]
    for spec in args.sweeps:
        label, _, rest = spec.partition("=")
        path, _, arch = rest.rpartition(":")
        rows = rows_for(Path(path), arch)
        ev = evaluate(rows)
        layer, head, _ = unit_costs(arch)
        result[label] = {"sweep": path, "arch": arch, "head_share_of_pass": head,
                         "layer_share_of_pass": layer, **ev, "rows": rows}
        z, o, g = ev["zero_param"], ev["beta_loo"], ev["gamma_loo"]
        lines += [f"## {label} ({arch}; LM head = {head:.1%} of a pass)", "",
                  f"- Zero-parameter: MAE {z['mae']:.3f}, Spearman {z['spearman']:.2f}, "
                  f"pass {z['pass']}; predicted best {z['predicted_best']} vs measured "
                  f"{z['measured_best']} (regret {z['regret']:.1%})",
                  f"- Per drafted token (beta {ev['beta_full_fit']:+.3f}): MAE {o['mae']:.3f}, "
                  f"Spearman {o['spearman']:.2f}, pass {o['pass']}; predicted best "
                  f"{o['predicted_best']} (regret {o['regret']:.1%})",
                  f"- Per-cycle, post hoc (gamma {ev['gamma_full_fit']:+.3f} passes): MAE {g['mae']:.3f}, "
                  f"Spearman {g['spearman']:.2f}, pass {g['pass']}; predicted best "
                  f"{g['predicted_best']} (regret {g['regret']:.1%})", "",
                  "| Config | Acceptance | Tokens/cycle | Draft step (passes) | Ideal | +beta | +gamma | Measured |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for r in sorted(rows, key=lambda r: r["measured"]):
            lines.append(f"| {r['config']} | {r['acceptance']:.2f} | {r['tokens_per_cycle']:.2f} | "
                         f"{r['draft_cost']:.3f} | {r['ideal']:.3f} | {r['beta_loo']:.3f} | {r['gamma_loo']:.3f} | "
                         f"{r['measured']:.3f} |")
        lines.append("")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    args.output.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
