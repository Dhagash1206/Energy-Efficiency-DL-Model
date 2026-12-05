import json
import shutil
from pathlib import Path

from hardware_aware_selective_feedback import final_check

REAL = Path(final_check.__file__).resolve().parent / "results" / "review"


def test_gate_closed_until_required_files_exist(tmp_path, monkeypatch):
    monkeypatch.setattr(final_check, "REVIEW", tmp_path)
    st = final_check.status()
    assert st["rtx3050"]["missing_required"]
    for src, (folder, _, _, required, _) in final_check.SOURCES.items():
        (tmp_path / folder).mkdir(parents=True, exist_ok=True)
        for f in required:
            (tmp_path / folder / f).write_text("{}", encoding="utf-8")
    assert all(not v["missing_required"] for v in final_check.status().values())


def test_prospective_scores_committed_prediction(tmp_path, monkeypatch):
    monkeypatch.setattr(final_check, "REVIEW", tmp_path)
    (tmp_path / "h1").mkdir()
    shutil.copy(REAL / "h1" / "prediction_h7.json", tmp_path / "h1" / "prediction_h7.json")
    (tmp_path / "rtx3050").mkdir()
    # Stand-in measurement: the T4 sweep, whose best (d4_k3) is within 0.3 % of the predicted d4_k2.
    shutil.copy(REAL / "t4" / "p4_sweep.json", tmp_path / "rtx3050" / "p4_sweep.json")
    rows = final_check.prospective()
    rtx = [r for r in rows if r["target"] == "RTX 3050 Laptop"][0]
    assert rtx["predicted_best"] == "d4_k2"
    assert rtx["status"] in ("PASS", "FAIL") and rtx["regret"] >= 0
    assert [r for r in rows if r["target"] == "RTX 4050 Laptop"][0]["status"] == "not measured yet"
    json.dumps(rows)
