"""The demo workflow script (scripts/screen_demo_images.py): file-name labels, summary and demo-mode exit."""
import importlib.util
import os

import cv2

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "screen_demo_images.py")
spec = importlib.util.spec_from_file_location("screen_demo_images", SCRIPT)
sdi = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sdi)


def test_label_comes_from_the_second_name_token():
    assert sdi.label_from_name("02_SCC_correct_referred_fold0_PAT_882_1677_789.png") == "SCC"
    assert sdi.label_from_name("17_quality_blurred_from_PAT_882_1677_789.png") == ""
    assert sdi.label_from_name("plain.png") == ""


def test_summary_counts_scc_referrals():
    rows = [{"label": "SCC", "referral": "HIGH", "top_class": "BCC"},
            {"label": "SCC", "referral": "RETAKE", "top_class": ""},
            {"label": "NEV", "referral": "LOW", "top_class": "NEV"},
            {"label": "", "referral": "UNCERTAIN", "top_class": "NEV"}]
    s = sdi.summarise(rows)
    assert s["scc_photos"] == 2 and s["scc_photos_referred_high"] == 1
    assert s["scc_photos_rejected_by_quality_gate"] == 1
    assert s["top_class_matches_label"] == 1 and s["photos_with_label_and_prediction"] == 2
    assert s["referral_levels"] == {"HIGH": 1, "RETAKE": 1, "LOW": 1, "UNCERTAIN": 1}


def test_screen_one_writes_a_row_and_gradcam(tmp_path, lesion):
    from app.main import get_classifier
    p = tmp_path / "01_SCC_sample.png"
    cv2.imwrite(str(p), lesion)
    row = sdi.screen_one(get_classifier(), str(p), str(tmp_path))
    assert row["label"] == "SCC" and row["quality"] in ("PASS", "WARN", "FAIL")
    if row["quality"] != "FAIL":
        assert row["referral"] in ("LOW", "UNCERTAIN", "HIGH")
        assert (tmp_path / "01_SCC_sample_gradcam.jpg").exists()


def test_missing_folder_returns_error(tmp_path):
    assert sdi.main_cli(["--images", str(tmp_path / "nope"), "--out", str(tmp_path)]) == 1
