"""Join the CPU clock log with measurement timestamps (scripts/cpu_clock_logger.ps1).

On the CPU and the iGPU the energy counter covers the whole package, so if the cores ran at a
different clock for one configuration than for another, part of the energy difference would be
the clock, not the decoder. This reads every cpu_clock_*.csv in a results folder and every JSON
record there that has t_start_unix / t_end_unix (measurement.py adds them), gives each record the
mean effective clock over its measurement window (each sample covers the preceding interval;
samples weighted by overlap), and reports per configuration:

  mean effective MHz, its spread across records, and the gap between configurations
  (a gap above 5 % flags a comparison the clock could bias).

It also reports the clock distribution over the whole log (median, 5th/95th percentile, share of
samples below 90 % of the median while the package was busy).

    python -m hardware_aware_selective_feedback.clock_log results/review/final_cpu
"""

import argparse
import csv
import json
import statistics
from pathlib import Path

GAP_FLAG = 0.05


def read_log(folder: Path, interval: float = 1.0):
    samples = []
    for f in sorted(folder.glob("cpu_clock_*.csv")):
        with f.open(encoding="utf-8") as h:
            for r in csv.DictReader(h):
                try:
                    t, mhz, util = float(r["t_unix"]), float(r["effective_mhz"]), float(r["utility_pct"])
                except (KeyError, ValueError):
                    continue
                samples.append((t - interval, t, mhz, util))
    samples.sort()
    return samples


def window_clock(samples, t0: float, t1: float):
    """Overlap-weighted mean effective MHz over [t0, t1]; None if no sample overlaps."""
    num = den = 0.0
    for a, b, mhz, _ in samples:
        if b <= t0:
            continue
        if a >= t1:
            break
        w = min(b, t1) - max(a, t0)
        if w > 0:
            num += w * mhz
            den += w
    return num / den if den else None


_LABELS = ("config", "impl", "policy", "action", "depth", "draft_length")


def find_records(obj, path="", context=None):
    """Yield every dict with numeric t_start_unix and t_end_unix, with the JSON path it sits at.

    Idle-calibration samples are skipped (they are not decoding requests). A record without its own
    configuration label inherits the labels of the nearest enclosing dict (held-out reports keep
    depth and draft length on the sweep record, not on each request)."""
    context = dict(context or {})
    if isinstance(obj, dict):
        context.update({k: obj[k] for k in _LABELS if k in obj})
        if isinstance(obj.get("t_start_unix"), (int, float)) and isinstance(obj.get("t_end_unix"), (int, float)):
            yield path, {**context, **obj}
        for k, v in obj.items():
            if k not in ("tokens", "idle_calibration"):
                yield from find_records(v, f"{path}.{k}" if path else k, context)
    elif isinstance(obj, list):
        for v in obj:
            yield from find_records(v, path, context)


def config_key(rec: dict) -> str:
    if "config" in rec:
        return f"{rec.get('impl', '')}:{rec['config']}".lstrip(":")
    if rec.get("policy"):
        return str(rec["policy"])
    if rec.get("depth") is not None:
        return f"d{rec['depth']}_k{rec.get('draft_length', 0)}"
    return rec.get("action") or "record"


def analyse(folder: Path) -> dict:
    samples = read_log(folder)
    out = {"folder": str(folder), "samples": len(samples)}
    if not samples:
        out["note"] = "no cpu_clock_*.csv in this folder"
        return out
    clocks = [s[2] for s in samples]
    med = statistics.median(clocks)
    q = statistics.quantiles(clocks, n=20)
    busy = [s[2] for s in samples if s[3] >= 50]
    out["log"] = {"median_mhz": med, "p5_mhz": q[0], "p95_mhz": q[-1],
                  "busy_samples": len(busy),
                  "busy_share_below_90pct_median": (sum(c < 0.9 * med for c in busy) / len(busy)) if busy else None}
    files = {}
    for f in sorted(folder.glob("*.json")):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        groups = {}
        for _, rec in find_records(data):
            mhz = window_clock(samples, rec["t_start_unix"], rec["t_end_unix"])
            if mhz is not None:
                groups.setdefault(config_key(rec), []).append(mhz)
        if groups:
            per = {k: {"records": len(v), "mean_mhz": statistics.fmean(v),
                       "cv": statistics.pstdev(v) / statistics.fmean(v) if len(v) > 1 else 0.0}
                   for k, v in sorted(groups.items())}
            # Calibration groups are listed but not compared: they are not the policies under test.
            means = [g["mean_mhz"] for k, g in per.items() if "calibration" not in k] or \
                [g["mean_mhz"] for g in per.values()]
            gap = (max(means) - min(means)) / min(means) if len(means) > 1 else 0.0
            files[f.name] = {"configs": per, "max_gap_between_configs": gap, "flag": gap > GAP_FLAG}
    out["files"] = files
    return out


def to_markdown(r: dict) -> str:
    lines = [f"# CPU clock during the measurements: {r['folder']}", ""]
    if not r.get("log"):
        return "\n".join(lines + [r.get("note", "no data"), ""])
    g = r["log"]
    below = g["busy_share_below_90pct_median"]
    lines += [f"{r['samples']} one-second samples. Effective clock median {g['median_mhz']:.0f} MHz "
              f"(5th-95th percentile {g['p5_mhz']:.0f}-{g['p95_mhz']:.0f}); while busy, "
              f"{'n/a' if below is None else f'{below:.1%}'} of samples below 90 % of the median.", ""]
    if not r["files"]:
        lines += ["No measurement record with t_start_unix / t_end_unix overlaps the log.", ""]
    for name, f in r["files"].items():
        lines += [f"## {name}: largest gap between configurations {f['max_gap_between_configs']:.1%}"
                  + (" (above 5 %: the clock could bias this comparison)" if f["flag"] else ""), "",
                  "| Configuration | Records | Mean effective MHz | CV across records |", "|---|---:|---:|---:|"]
        lines += [f"| {k} | {v['records']} | {v['mean_mhz']:.0f} | {v['cv']:.1%} |" for k, v in f["configs"].items()]
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    r = analyse(args.folder)
    (args.folder / "clock_summary.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
    md = to_markdown(r)
    (args.folder / "clock_summary.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
