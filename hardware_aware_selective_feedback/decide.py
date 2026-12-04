"""Calibrate-then-decide: turn a micro calibration into a committed decision.

Implements analysis_plan.md section 5:
  * fit the five-parameter energy model on the micro calibration (micro_calibrate.predict);
  * the predicted best configuration must be admissible on the calibration prompts
    (strict rule, or margin-explained with --margins);
  * bootstrap the calibration prompts; abstain (ordinary decoding) if the 95 % CI of
    the predicted saving of the chosen configuration against ordinary decoding includes 0.

    python -m hardware_aware_selective_feedback.decide \
        --micro OUT/micro_raw.json --device-label "Intel Arc iGPU" --output OUT/decision.json

The decision file is committed to git before the device's sweep runs.
"""

import argparse
import copy
import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from hardware_aware_selective_feedback import micro_calibrate, phase0

ORDINARY = phase0.ORDINARY


def resample(report: Dict[str, Any], prompts: List[str]) -> Dict[str, Any]:
    """Copy of a sweep-format report whose requests follow a resampled prompt list."""
    out = copy.copy(report)
    records = []
    for record in report.get("sweep_records", []):
        by_prompt: Dict[str, List[Dict[str, Any]]] = {}
        for req in record.get("requests", []):
            by_prompt.setdefault(str(req["prompt_id"]), []).append(req)
        new = dict(record)
        new["requests"] = [req for p in prompts for req in by_prompt.get(p, [])]
        records.append(new)
    out["sweep_records"] = records
    return out


def saving(prediction: Dict[str, Any], config: str) -> Optional[float]:
    values = prediction["predicted_j_per_token"]
    if config not in values or ORDINARY not in values or not values[ORDINARY]:
        return None
    return 1.0 - values[config] / values[ORDINARY]


def decide(
    micro: Dict[str, Any],
    explained: Optional[Set[Tuple[str, str]]] = None,
    bootstraps: int = 500,
    seed: int = 0,
    layers: int = 16,
) -> Dict[str, Any]:
    explained = explained or set()
    table = phase0.per_prompt_totals(micro)
    prompts = sorted({p for cells in table.values() for p in cells})
    prediction = micro_calibrate.predict(micro, layers)
    ranked = sorted(prediction["predicted_j_per_token"].items(), key=lambda kv: kv[1])

    # The design configs were measured, so their exactness is known; grid configs
    # outside the design were not run and cannot be checked, so they inherit the
    # admissibility of the measured config with the same depth (any length).
    def is_admissible(config: str) -> bool:
        if config == ORDINARY:
            return True
        if config in table:
            return phase0.admissible("margin", config, table[config], prompts, explained)
        depth = config.split("_k")[0]
        same_depth = [c for c in table if c.startswith(depth + "_k")]
        return bool(same_depth) and all(
            phase0.admissible("margin", c, table[c], prompts, explained) for c in same_depth
        )

    candidate = next((c for c, _ in ranked if is_admissible(c)), ORDINARY)
    excluded = [c for c, _ in ranked if not is_admissible(c)]

    rng = random.Random(seed)
    savings = []
    for _ in range(bootstraps):
        sample = [rng.choice(prompts) for _ in prompts]
        try:
            value = saving(micro_calibrate.predict(resample(micro, sample), layers), candidate)
        except Exception:  # a resample can make the fit singular; skip it
            continue
        if value is not None:
            savings.append(value)

    ci = None
    if candidate != ORDINARY and len(savings) >= bootstraps // 2:
        ci = [phase0.percentile(savings, 0.025), phase0.percentile(savings, 0.975)]
    if candidate == ORDINARY:
        decision, reason = ORDINARY, "ordinary decoding is predicted cheapest among admissible configs"
    elif ci is None:
        decision, reason = ORDINARY, "abstain: the bootstrap fit was unstable"
    elif ci[0] <= 0.0:
        decision, reason = ORDINARY, f"abstain: 95% CI of the saving {ci} includes 0"
    else:
        decision, reason = candidate, f"predicted saving {saving(prediction, candidate):.3f}, 95% CI {ci}"

    return {
        "decision": decision,
        "reason": reason,
        "candidate": candidate,
        "candidate_predicted_saving": saving(prediction, candidate),
        "saving_ci95": ci,
        "bootstraps_used": len(savings),
        "excluded_inadmissible": excluded,
        "calibration_prompts": prompts,
        "calibration_energy_j": prediction["calibration_energy_j"],
        "calibration_time_s": prediction["calibration_time_s"],
        "prediction": prediction,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--micro", type=Path, required=True, help="micro_raw.json (sweep format)")
    parser.add_argument("--margins", type=Path)
    parser.add_argument("--margin-threshold", type=float, default=0.5)
    parser.add_argument("--bootstraps", type=int, default=500)
    parser.add_argument("--device-label", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    raw = args.micro.read_bytes()
    result = decide(json.loads(raw), phase0.load_margins(args.margins, args.margin_threshold),
                    args.bootstraps)
    result.update({
        "device": args.device_label,
        "micro_report": str(args.micro),
        "micro_report_sha256": hashlib.sha256(raw).hexdigest(),
        "decided_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rule": "analysis_plan.md section 5",
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("device", "decision", "reason")}))


if __name__ == "__main__":
    main()
