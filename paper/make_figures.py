"""Cross-device figures for paper/main.tex, read from results/review (run from the repo root).

    python paper/make_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "hardware_aware_selective_feedback" / "results" / "review"
OUT = Path(__file__).resolve().parent / "figures"

# Fixed order: colour and marker follow the device, never its rank.
SERIES = [
    ("T4 1B", "Tesla T4, 1B", "#257de0", "o"),
    ("RTX 4060 1B", "RTX 4060 Laptop, 1B", "#f47230", "s"),
    ("Arc iGPU 1B", "Arc iGPU, 1B", "#00b894", "^"),
    ("CPU 1B", "Core Ultra CPU, 1B", "#f2a600", "D"),
    ("T4 Llama2-7B", "Tesla T4, Llama2-7B", "#ee7fac", "v"),
    ("T4 CodeLlama-7B", "Tesla T4, CodeLlama-7B", "#008a17", "P"),
]
INK, GRID = "#333333", "#d9d9d9"

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def cost_model():
    return json.loads((REVIEW / "final" / "cost_model_all.json").read_text(encoding="utf-8"))


def fig_cost_model(cm):
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    style(ax)
    lo, hi = 0.45, 1.15
    ax.plot([lo, hi], [lo, hi], color=INK, linewidth=0.8, linestyle="--", zorder=1)
    for key, label, color, marker in SERIES:
        rows = cm[key]["rows"]
        ax.scatter([r["ideal"] for r in rows], [r["measured"] for r in rows], s=22, color=color,
                   marker=marker, edgecolor="white", linewidth=0.6, label=label, zorder=3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Predicted energy ratio (no fitted parameters)")
    ax.set_ylabel("Measured energy ratio (development sweep)")
    ax.legend(loc="upper left", frameon=False, handletextpad=0.2)
    fig.tight_layout()
    return fig


def fig_break_even(cm):
    fig, ax = plt.subplots(figsize=(3.4, 3.1))
    style(ax)
    ax.axhline(1.0, color=INK, linewidth=0.8)
    ax.axvline(0.0, color=INK, linewidth=0.8, linestyle="--")
    for key, label, color, marker in SERIES:
        rows = cm[key]["rows"]
        ax.scatter([r["acceptance"] - r["draft_cost"] for r in rows], [r["measured"] for r in rows], s=22,
                   color=color, marker=marker, edgecolor="white", linewidth=0.6, label=label, zorder=3)
    ax.set_xlabel(r"Acceptance minus draft cost, $\alpha - c$")
    ax.set_ylabel("Measured energy ratio")
    ax.text(0.015, 1.19, r"saving predicted ($c < \alpha$) $\rightarrow$", fontsize=6.5, color=INK, va="top")
    ax.set_ylim(0.45, 1.2)
    ax.set_xlim(-0.03, 0.52)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), frameon=False, handletextpad=0.2, ncol=2,
              columnspacing=0.8)
    fig.tight_layout()
    return fig


HELDOUT = [  # (label, file, candidate, series key for the colour)
    ("T4, 1B, full head (200)", "t4_improve/heldout_large_analysis.json", "d4_k2", "T4 1B"),
    ("T4, 1B, 8k draft head (200)", "t4_improve/heldout_large_dv_analysis.json", "d4_k2", "T4 1B"),
    ("RTX 4060, 1B (60)", "rtx4060/heldout_lean_analysis.json", "d4_k2", "RTX 4060 1B"),
    ("Arc iGPU, 1B (30)", "final_xpu/heldout_lean_analysis.json", "d4_k2", "Arc iGPU 1B"),
    ("CPU, 1B (30)", "final_cpu/heldout_lean_analysis.json", "d4_k3", "CPU 1B"),
    ("T4, Llama2-7B (60)", "t4_diag/heldout_7b_hf_analysis.json", "d4_k3", "T4 Llama2-7B"),
    ("T4, CodeLlama-7B (60)", "t4_improve/heldout_codellama7b_analysis.json", "d4_k3", "T4 CodeLlama-7B"),
]


def heldout_rows():
    rows = []
    for label, name, cand, key in HELDOUT:
        d = json.loads((REVIEW / name).read_text(encoding="utf-8"))
        pick = {c["view"]: c for c in d["comparisons"] if c["dataset"] == "all" and c["candidate"] == cand}
        rows.append((label, key, pick["all_runs"], pick["no_cap"]))
    return rows


def fig_heldout(rows):
    colors = {k: (c, m) for k, _, c, m in SERIES}
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    style(ax)
    ax.axvline(1.0, color=INK, linewidth=0.8)
    n = len(rows)
    for i, (label, key, all_runs, no_cap) in enumerate(rows):
        y = n - 1 - i
        color, marker = colors[key]
        for c, dy, filled in ((all_runs, 0.15, True), (no_cap, -0.15, False)):
            ax.plot(c["ci95"], [y + dy, y + dy], color=color, linewidth=1.2, solid_capstyle="round")
            ax.scatter([c["ratio"]], [y + dy], s=20, marker=marker, zorder=3, linewidth=0.9,
                       color=color if filled else "white", edgecolor=color)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_xlabel("Energy ratio (95% CI)")
    ax.scatter([], [], s=20, marker="o", color=INK, label="all requests")
    ax.scatter([], [], s=20, marker="o", color="white", edgecolor=INK, label="requests below the token cap")
    ax.legend(loc="lower right", frameon=False, handletextpad=0.2, bbox_to_anchor=(1.0, 1.0), ncol=2)
    fig.tight_layout()
    return fig


def main():
    OUT.mkdir(exist_ok=True)
    cm = cost_model()
    for name, fig in (("fig_cost_model", fig_cost_model(cm)), ("fig_break_even", fig_break_even(cm)),
                      ("fig_heldout", fig_heldout(heldout_rows()))):
        fig.savefig(OUT / f"{name}.pdf")
        fig.savefig(OUT / f"{name}.png", dpi=200)
        plt.close(fig)
    print("figures in", OUT)


if __name__ == "__main__":
    main()
