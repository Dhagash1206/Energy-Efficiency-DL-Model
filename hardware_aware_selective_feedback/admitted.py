"""Small lookups for the run scripts (no GPU).

    python -m hardware_aware_selective_feedback.admitted admitted phase0.json
        -> d4_k1,d4_k2,...  configurations admitted under the margin rule on the
           development sweep (every mismatch explained by an FP32 near-tie); the
           value for run.py --admitted-configs.
    python -m hardware_aware_selective_feedback.admitted frozen frozen_primary.json
        -> d4_k3            the frozen fixed configuration
    python -m hardware_aware_selective_feedback.admitted decision decision.json
        -> d4_k2            the calibrate-then-decide choice (d0_k0 when it abstained)
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List


def admitted(phase0: Dict[str, Any]) -> List[str]:
    names = {c["config"] for c in phase0["configs"]} - {"d0_k0"}
    bad = {m["config"] for m in phase0.get("mismatch_table", []) if not m.get("explained_by_margin")}
    return sorted(names - bad)


def frozen(manifest: Dict[str, Any]) -> str:
    a = manifest["chosen_fixed_action"]
    return f"d{a['depth']}_k{a['draft_length']}"


def decision(record: Dict[str, Any]) -> str:
    choice = record.get("decision") or "d0_k0"
    return choice if choice.startswith("d") and "_k" in choice else "d0_k0"


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] not in ("admitted", "frozen", "decision"):
        raise SystemExit(__doc__)
    data = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    if sys.argv[1] == "admitted":
        print(",".join(admitted(data)))
    elif sys.argv[1] == "frozen":
        print(frozen(data))
    else:
        print(decision(data))


if __name__ == "__main__":
    main()
