"""Analyse an exploratory held-out sweep (baseline_selection --split test).

Every speculative configuration in the report is compared with ordinary decoding
(d0_k0) on the pre-registered primary metric (review_analysis.primary_ratio):
dynamic J/token as total energy / total tokens, prompt-cluster bootstrap, all
requests and again without runs that hit the token cap, overall and per dataset.
GSM8K exact match is scored from the stored completions.

    python -m hardware_aware_selective_feedback.explore_analysis REPORT.json --output OUT.json

These runs are exploratory (analysis_plan.md section 6): they are reported as such.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from hardware_aware_selective_feedback.review_analysis import primary_ratio


def rows_from_sweep(report: Dict[str, Any], sp_leading_space: bool = False) -> List[Dict[str, Any]]:
    rows = []
    for rec in report["sweep_records"]:
        name = f"d{rec['depth']}_k{rec['draft_length']}"
        for req in rec["requests"]:
            row = dict(req, policy=name, _cluster=req["prompt_id"])
            if sp_leading_space and "completion" in row:
                row["completion"] = restore_sp_space(row["completion"])
            rows.append(row)
    return rows


def restore_sp_space(completion: str) -> str:
    """Undo the SentencePiece decode of a stored completion (deviation D4).

    Decoding a Llama 2 completion on its own removes exactly one space: the one of a
    leading "▁" piece. A completion that begins with a newline had no such piece.
    For reports written before stopping.visible_text restored the space itself.
    """
    return completion if completion.startswith("\n") or not completion else " " + completion


def test_tasks(split_config: Path) -> Dict[str, Dict[str, Any]]:
    from hardware_aware_selective_feedback import protocol

    cfg = protocol.SplitConfig(**json.loads(split_config.read_text(encoding="utf-8")))
    return {t["id"]: t for t in protocol.load_dataset_splits(cfg)["test_prompts"]}


def gsm8k_answers(tasks: Dict[str, Dict[str, Any]]) -> Dict[str, str]:
    from hardware_aware_selective_feedback.quality import extract_answer

    return {i: extract_answer(t["answer"]) for i, t in tasks.items() if t.get("dataset") == "gsm8k"}


def humaneval_pass(rows, tasks, image: str, timeout: float = 3.0) -> Dict[str, Dict[str, Any]]:
    """pass@1 per configuration (greedy, repeat 0) in the same sandbox as quality.py."""
    import subprocess

    from hardware_aware_selective_feedback.quality import docker_check

    image_id = subprocess.run(["docker", "image", "inspect", image, "--format", "{{.Id}}"],
                              capture_output=True, text=True, check=True).stdout.strip()
    out: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        if r["dataset"] != "humaneval" or "completion" not in r or r.get("repeat", 0) != 0:
            continue
        cell = out.setdefault(r["policy"], {"passed": 0, "tasks": 0})
        cell["tasks"] += 1
        cell["passed"] += bool(docker_check(tasks[r["prompt_id"]], r["completion"], image_id, timeout)["passed"])
    for cell in out.values():
        cell["pass_at_1"] = cell["passed"] / cell["tasks"] if cell["tasks"] else None
    return out


def analyse(report: Dict[str, Any], answers: Dict[str, str] = None,
            humaneval: Dict[str, Dict[str, Any]] = None, sp_leading_space: bool = False) -> Dict[str, Any]:
    rows = rows_from_sweep(report, sp_leading_space)
    tokens = int(report.get("arguments", {}).get("tokens", 0))
    key = next((k for k in ("dynamic_energy_j", "energy_j", "latency_s")
                if all(r.get(k) is not None for r in rows)), "latency_s")
    configs = sorted({r["policy"] for r in rows} - {"d0_k0"})
    datasets = sorted({r["dataset"] for r in rows})
    out: Dict[str, Any] = {"token_cap": tokens, "energy_key": key, "comparisons": [], "by_policy": {}}
    for name in configs:
        for subset in [None] + datasets:
            sub = [r for r in rows if subset is None or r["dataset"] == subset]
            for capped in (False, True):
                res = primary_ratio(sub, name, "d0_k0", energy_key=key, exclude_capped=capped)
                res.update(dataset=subset or "all", view="no_cap" if capped else "all_runs")
                out["comparisons"].append(res)
    from hardware_aware_selective_feedback.quality import extract_answer

    for name in ["d0_k0"] + configs:
        group = [r for r in rows if r["policy"] == name]
        info: Dict[str, Any] = {
            "requests": len(group),
            "capped": sum(bool(r.get("hit_token_limit")) for r in group),
            "greedy_mismatches": sum(not r.get("greedy_match", True) for r in group),
            "j_per_token": sum(r[key] for r in group) / max(1, sum(r["generated_tokens"] for r in group)),
        }
        by_ds = defaultdict(list)
        for r in group:
            by_ds[r["dataset"]].append(r)
        info["capped_by_dataset"] = {d: sum(bool(r.get("hit_token_limit")) for r in g) for d, g in by_ds.items()}
        info["mean_tokens_by_dataset"] = {d: sum(r["generated_tokens"] for r in g) / len(g) for d, g in by_ds.items()}
        if answers:
            scored = [r for r in group if r["dataset"] == "gsm8k" and "completion" in r]
            if scored:
                correct = sum(extract_answer(r["completion"]) == answers.get(r["prompt_id"]) for r in scored)
                info["gsm8k_accuracy"] = correct / len(scored)
                info["gsm8k_scored"] = len(scored)
        if humaneval and name in humaneval:
            info["humaneval_pass_at_1"] = humaneval[name]["pass_at_1"]
            info["humaneval_scored"] = humaneval[name]["tasks"]
        out["by_policy"][name] = info
    return out


def markdown(result: Dict[str, Any], title: str) -> str:
    lines = [f"# {title}", "",
             f"Exploratory. Token cap {result['token_cap']}; energy = `{result['energy_key']}`. "
             "Ratio = J/token of the configuration / J/token of ordinary decoding (below 1 = saves energy); "
             "95 % CI from a prompt bootstrap.", "",
             "| Config | Dataset | View | Ratio | 95 % CI | Verdict |", "|---|---|---|---:|---|---|"]
    for c in result["comparisons"]:
        if "error" in c:
            lines.append(f"| {c['candidate']} | {c['dataset']} | {c['view']} | n/a | | {c['error']} |")
            continue
        lo, hi = c["ci95"]
        lines.append(f"| {c['candidate']} | {c['dataset']} | {c['view']} | {c['ratio']:.3f} | "
                     f"{lo:.3f}–{hi:.3f} | {c['verdict']} |")
    lines += ["", "| Policy | Requests | Capped | Mismatches | J/token | GSM8K accuracy | HumanEval pass@1 | Mean tokens |",
              "|---|---:|---:|---:|---:|---:|---:|---|"]
    for name, i in result["by_policy"].items():
        acc = f"{i['gsm8k_accuracy']:.3f} ({i['gsm8k_scored']})" if "gsm8k_accuracy" in i else "n/a"
        he = (f"{i['humaneval_pass_at_1']:.3f} ({i['humaneval_scored']})"
              if i.get("humaneval_pass_at_1") is not None else "n/a")
        mt = ", ".join(f"{d} {v:.0f}" for d, v in i["mean_tokens_by_dataset"].items())
        lines.append(f"| {name} | {i['requests']} | {i['capped']} | {i['greedy_mismatches']} | "
                     f"{i['j_per_token']:.4f} | {acc} | {he} | {mt} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--title", default="Exploratory held-out comparison")
    parser.add_argument("--docker-image", default=None,
                        help="Score HumanEval pass@1 in this local Docker image (e.g. python:3.12-slim).")
    parser.add_argument("--sp-leading-space", action="store_true",
                        help="Restore the space SentencePiece (Llama 2) decoding dropped from stored "
                        "completions (deviation D4); for 7B reports written before the fix.")
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    answers = humaneval = None
    split = report.get("arguments", {}).get("split_config")
    try:
        tasks = test_tasks(Path(split)) if split else {}
        answers = gsm8k_answers(tasks)
        if args.docker_image:
            humaneval = humaneval_pass(rows_from_sweep(report, args.sp_leading_space), tasks,
                                       args.docker_image)
    except Exception as exc:  # scoring is optional; energy results do not depend on it
        print(f"Quality scoring skipped: {exc}")
    result = analyse(report, answers, humaneval, args.sp_leading_space)
    result["sp_leading_space_restored"] = args.sp_leading_space
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    args.output.with_suffix(".md").write_text(markdown(result, args.title), encoding="utf-8")
    print(markdown(result, args.title))


if __name__ == "__main__":
    main()
