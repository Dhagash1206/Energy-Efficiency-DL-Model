"""Final-run gate and pooled analyses (docs/final_run.md).

    python -m hardware_aware_selective_feedback.final_check            # what is in, what is missing
    python -m hardware_aware_selective_feedback.final_check --run      # + pooled analyses into results/review/final/

Status lists every input the paper needs, per source (Kaggle T4 runs, laptop iGPU/CPU,
teammates. RTX 3050/4060), as required or optional. The gate "ready for the paper" opens when
every required file exists; missing optional files become stated limitations.

--run (CPU only, seconds) then pools everything that exists:
  * H7 prospective check FIRST: predictions committed in results/review/h1/prediction_h7.json
    (before the results existed) scored against the measured sweeps (regret <= 2 % passes);
  * H1 cost model on every sweep (cost_model_check), H7 transfer between devices (transfer_check);
  * H4a controller bound for every device with a headroom run (controller_bound);
  * cross-device table (cross_device) over the 1B devices with a held-out main run.
Each analysis that fails is reported and the rest still runs.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from hardware_aware_selective_feedback.cost_model_check import rows_for
from hardware_aware_selective_feedback.transfer_check import score

REVIEW = Path(__file__).resolve().parent / "results" / "review"
OUT = REVIEW / "final"

# name -> (folder, arch, label, required files, optional files)
SOURCES = {
    "t4": ("t4", "llama3.2-1b", "Tesla T4",
           ["p4_sweep.json", "phase0.json", "p5_live.json", "review_stats.json", "headroom_run.json",
            "headroom_heldout.json"], []),
    "t4_7b": ("t4_7b", "llama2-7b", "Tesla T4 (Llama2-7B)",
              ["p4_sweep_7b.json", "heldout_7b_analysis.json"], []),
    # E4 rerun of the 7B against the lean ordinary loop; E3 (t4_7b) ran ordinary at low clocks, not used
    "t4_diag": ("t4_diag", "llama2-7b", "Tesla T4 (Llama2-7B, lean baseline)",
                ["p4_sweep_7b_hf.json", "heldout_7b_hf_analysis.json"], []),
    "t4_improve": ("t4_improve", "llama3.2-1b", "Tesla T4 final Kaggle run",
                   ["diag_1b_dv.json", "heldout_large.json", "heldout_large_analysis.json",
                    "p4_sweep_codellama7b.json", "heldout_codellama7b_analysis.json"],
                   ["heldout_large_dv_analysis.json", "diag_llama3_8b_int8.json", "p5_prior_controllers.json",
                    "review_stats_prior.json"]),
    "xpu": ("final_xpu", "llama3.2-1b", "Intel Arc iGPU",
            ["p4_sweep.json", "p5_live.json", "p5_fair.json", "cap512_analysis.json", "heldout_lean_analysis.json"],
            ["diag_dv.json"]),
    "cpu": ("final_cpu", "llama3.2-1b", "Intel Core Ultra CPU",
            ["p4_sweep.json", "heldout_lean_analysis.json", "diag_ordinary.json"], ["diag_dv.json"]),
    "rtx3050": ("rtx3050", "llama3.2-1b", "RTX 3050 Laptop",
                ["decision_commit.txt", "p4_sweep.json", "phase0.json", "heldout_lean_analysis.json"],
                # held-out main, fair and cap may be skipped on a slow laptop (-Quick, skip_<stage>.txt)
                ["p5_live.json", "p5_fair.json", "cap512_analysis.json", "headroom_run.json", "boundary.json",
                 "diag_dv.json"]),
    "rtx4060": ("rtx4060", "llama3.2-1b", "RTX 4060 Laptop",
                ["decision_commit.txt", "p4_sweep.json", "phase0.json", "heldout_lean_analysis.json"],
                # held-out main, fair and cap may be skipped on a slow laptop (-Quick, skip_<stage>.txt)
                ["p5_live.json", "p5_fair.json", "cap512_analysis.json", "headroom_run.json", "boundary.json",
                 "diag_dv.json"]),
}
# Sweeps for the pooled cost-model and transfer analyses: (label, source, file, arch).
SWEEPS = [
    ("T4 1B", "t4", "p4_sweep.json", "llama3.2-1b"),
    ("Arc iGPU 1B", "xpu", "p4_sweep.json", "llama3.2-1b"),
    ("CPU 1B", "cpu", "p4_sweep.json", "llama3.2-1b"),
    ("RTX 3050 1B", "rtx3050", "p4_sweep.json", "llama3.2-1b"),
    ("RTX 4060 1B", "rtx4060", "p4_sweep.json", "llama3.2-1b"),
    ("T4 Llama2-7B", "t4_diag", "p4_sweep_7b_hf.json", "llama2-7b"),
    ("T4 CodeLlama-7B", "t4_improve", "p4_sweep_codellama7b.json", "codellama-7b"),
]
# Prospective predictions (h1/prediction_h7.json key) -> measured sweeps they are scored on.
PREDICTIONS = {
    "rtx_1b_from_t4_igpu_acceptance": [("rtx3050", "p4_sweep.json", "llama3.2-1b"),
                                       ("rtx4060", "p4_sweep.json", "llama3.2-1b")],
    "codellama7b_from_llama2_7b_acceptance": [("t4_improve", "p4_sweep_codellama7b.json", "codellama-7b")],
}


def path(source: str, name: str) -> Path:
    return REVIEW / SOURCES[source][0] / name


def status() -> dict:
    report = {}
    for src, (_, _, label, required, optional) in SOURCES.items():
        report[src] = {"label": label,
                       "missing_required": [f for f in required if not path(src, f).exists()],
                       "missing_optional": [f for f in optional if not path(src, f).exists()],
                       "present": [f for f in required + optional if path(src, f).exists()]}
    return report


def prospective() -> list:
    pred = json.loads((REVIEW / "h1" / "prediction_h7.json").read_text(encoding="utf-8"))
    rows = []
    for key, targets in PREDICTIONS.items():
        for src, name, arch in targets:
            p = path(src, name)
            if not p.exists():
                rows.append({"prediction": key, "target": SOURCES[src][2], "status": "not measured yet"})
                continue
            measured = {r["config"]: r for r in rows_for(p, arch)}
            s = score(pred[key], measured)
            s.update({"prediction": key, "target": SOURCES[src][2],
                      "status": "PASS" if s["regret"] <= 0.02 else "FAIL"})
            rows.append(s)
    return rows


def run_module(name: str, args: list) -> str:
    cmd = [sys.executable, "-m", f"hardware_aware_selective_feedback.{name}"] + [str(a) for a in args]
    res = subprocess.run(cmd, capture_output=True, text=True)
    return "ok" if res.returncode == 0 else f"failed: {(res.stderr or res.stdout).strip().splitlines()[-1:]}"


def pooled() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    done = {}
    sweeps = [f"{label}={path(src, name)}:{arch}" for label, src, name, arch in SWEEPS if path(src, name).exists()]
    done["cost_model_check"] = run_module("cost_model_check", sweeps + ["--output", OUT / "cost_model_all.json"])
    done["transfer_check"] = run_module("transfer_check", sweeps + ["--output", OUT / "transfer_all.json"])
    for src in SOURCES:
        run, held = path(src, "headroom_run.json"), path(src, "headroom_heldout.json")
        if run.exists() and held.exists():
            done[f"controller_bound_{src}"] = run_module("controller_bound", [
                "--headroom-run", run, "--headroom", held, "--output", OUT / f"controller_bound_{src}.json"])
    devices = [f"{SOURCES[s][2]}={REVIEW / SOURCES[s][0]}" for s in ("t4", "rtx3050", "rtx4060", "xpu", "cpu")
               if path(s, "p4_sweep.json").exists()]
    args = []
    for d in devices:
        args += ["--device", d]
    done["cross_device"] = run_module("cross_device", args + ["--output", OUT / "cross_device.json"])
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", action="store_true", help="also run the pooled analyses into results/review/final/")
    args = ap.parse_args()

    st = status()
    ready = all(not v["missing_required"] for v in st.values())
    lines = ["# Final run: inputs for the paper", "",
             f"**Gate: {'READY - start the paper' if ready else 'NOT READY - required inputs missing'}**", "",
             "| Source | Required missing | Optional missing (become limitations) |", "|---|---|---|"]
    for v in st.values():
        lines.append(f"| {v['label']} | {', '.join(v['missing_required']) or 'none'} | "
                     f"{', '.join(v['missing_optional']) or 'none'} |")
    result = {"ready": ready, "status": st}
    if args.run:
        h7 = prospective()
        result["h7_prospective"] = h7
        lines += ["", "## H7 prospective predictions (committed before the results; checked first)", "",
                  "| Prediction | Target | Predicted best | Measured best | Regret | MAE | Spearman | Verdict |",
                  "|---|---|---|---|---:|---:|---:|---|"]
        for r in h7:
            if "regret" in r:
                lines.append(f"| {r['prediction']} | {r['target']} | {r['predicted_best']} | {r['measured_best']} | "
                             f"{r['regret']:.1%} | {r['mae']:.3f} | {r['spearman']:.2f} | {r['status']} |")
            else:
                lines.append(f"| {r['prediction']} | {r['target']} | | | | | | {r['status']} |")
        result["pooled"] = pooled()
        lines += ["", "## Pooled analyses (results/review/final/)", ""]
        lines += [f"- {k}: {v}" for k, v in result["pooled"].items()]
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "final_check.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        (OUT / "final_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
