"""scripts/batch_screen.py: discovery, CSV columns, summaries, blurred photos and exit codes."""
import csv
import importlib.util
import json
import os

import cv2

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "batch_screen.py")
spec = importlib.util.spec_from_file_location("batch_screen", SCRIPT)
bs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bs)


def _folder(tmp_path, lesion):
    src = tmp_path / "photos"
    (src / "clinic_b").mkdir(parents=True)
    cv2.imwrite(str(src / "a_lesion.png"), lesion)
    cv2.imwrite(str(src / "b_blurred.jpg"), cv2.GaussianBlur(lesion, (51, 51), 25))
    cv2.imwrite(str(src / "clinic_b" / "c_lesion.png"), lesion)
    (src / "notes.txt").write_text("not a photo")
    return src


def test_find_images_flat_and_recursive(tmp_path, lesion):
    src = _folder(tmp_path, lesion)
    assert bs.find_images(str(src)) == ["a_lesion.png", "b_blurred.jpg"]
    assert bs.find_images(str(src), recursive=True) == ["a_lesion.png", "b_blurred.jpg",
                                                         os.path.join("clinic_b", "c_lesion.png")]


def test_full_run_writes_three_files(tmp_path, lesion):
    src, out = _folder(tmp_path, lesion), tmp_path / "out"
    assert bs.main_cli([str(src), "--out", str(out), "-r", "--gradcam"]) == 0
    rows = list(csv.DictReader(open(out / "screening.csv", encoding="utf-8")))
    assert len(rows) == 3 and list(rows[0].keys()) == bs.COLUMNS
    blurred = next(r for r in rows if r["image"] == "b_blurred.jpg")
    assert blurred["quality"] == "FAIL" and blurred["referral"] == "RETAKE" and blurred["p_SCC"] == ""
    for r in rows:
        if r["quality"] != "FAIL":
            assert abs(sum(float(r[f"p_{c}"]) for c in bs.CLASSES) - 1) < 1e-3
            assert r["referral"] in ("HIGH", "UNCERTAIN", "LOW") and r["reasons"]
    summ = json.load(open(out / "summary.json", encoding="utf-8"))
    assert summ["summary"]["photos"] == 3 and sum(summ["summary"]["referral_levels"].values()) == 3
    assert summ["referral_thresholds"]["scc"] == 0.20
    s_rows = list(csv.DictReader(open(out / "summary.csv", encoding="utf-8")))
    assert {r["value"] for r in s_rows if r["group"] == "referral"} == set(bs.LEVELS)
    assert len(list((out / "gradcam").glob("*_gradcam.jpg"))) == sum(r["quality"] != "FAIL" for r in rows)


def test_limit_and_unreadable_file(tmp_path, lesion):
    src = _folder(tmp_path, lesion)
    (src / "0_broken.png").write_bytes(b"not an image")
    out = tmp_path / "out"
    assert bs.main_cli([str(src), "--out", str(out), "--limit", "1"]) == 0
    rows = list(csv.DictReader(open(out / "screening.csv", encoding="utf-8")))
    assert len(rows) == 1 and rows[0]["quality"] == "UNREADABLE" and rows[0]["referral"] == "RETAKE"


def test_summary_counts():
    rows = [{"referral": "HIGH", "top_class": "SCC", "seconds": 0.2},
            {"referral": "RETAKE", "top_class": "", "seconds": 0.0},
            {"referral": "LOW", "top_class": "NEV", "seconds": 0.4}]
    s = bs.summarise(rows)
    assert s["referral_levels"] == {"HIGH": 1, "UNCERTAIN": 0, "LOW": 1, "RETAKE": 1}
    assert s["top_classes"]["SCC"] == 1 and s["top_classes"]["BCC"] == 0
    assert s["mean_seconds_per_photo"] == 0.2


def test_bad_folder_and_empty_folder(tmp_path):
    assert bs.main_cli([str(tmp_path / "missing")]) == 1
    (tmp_path / "empty").mkdir()
    assert bs.main_cli([str(tmp_path / "empty")]) == 1


def test_demo_mode_exits_with_2(tmp_path, lesion, monkeypatch):
    src = _folder(tmp_path, lesion)
    monkeypatch.setattr(bs.main, "get_classifier", lambda: bs.main.DemoClassifier())
    monkeypatch.delenv("DERMA_ALLOW_UNTRAINED", raising=False)
    assert bs.main_cli([str(src), "--out", str(tmp_path / "o")]) == 2
