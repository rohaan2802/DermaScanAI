"""Checks for the upgraded web front end (camera, crop, PWA, i18n, accessibility, PDF)."""
import json
import os
import re
import shutil
import subprocess
from html.parser import HTMLParser

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import quality
from app.main import app

WEB = os.path.join(os.path.dirname(__file__), "..", "..", "frontend")
JS = ["i18n.js", "camera.js", "crop.js", "store.js", "pdf.js", "app.js"]
client = TestClient(app)
NODE = shutil.which("node")


def _read(name):
    with open(os.path.join(WEB, name), encoding="utf-8") as f:
        return f.read()


def _node(script):
    out = subprocess.run([NODE, "-e", script], capture_output=True, text=True, cwd=WEB, timeout=60)
    assert out.returncode == 0, out.stderr
    return out.stdout


def test_all_scripts_are_served_and_ids_exist():
    html = _read("index.html")
    ids = set(re.findall(r'id="([^"]+)"', html))
    for name in JS:
        assert client.get("/static/" + name).status_code == 200, name
        assert re.search(r'<script src="/static/' + re.escape(name) + r'(\?v=\w+)?"></script>', html), name
        used = set(re.findall(r"\$\('([^']+)'\)", _read(name)))
        assert used <= ids, (name, used - ids)


def test_manifest_is_served_and_icons_exist():
    r = client.get("/manifest.webmanifest")
    assert r.status_code == 200 and "manifest+json" in r.headers["content-type"]
    m = r.json()
    assert m["start_url"] == "/" and m["display"] == "standalone"
    sizes = set()
    for icon in m["icons"]:
        ir = client.get(icon["src"])
        assert ir.status_code == 200 and ir.headers["content-type"] == "image/png", icon["src"]
        img = cv2.imdecode(np.frombuffer(ir.content, np.uint8), cv2.IMREAD_COLOR)
        assert f"{img.shape[1]}x{img.shape[0]}" == icon["sizes"]
        sizes.add(icon["sizes"])
    assert {"192x192", "512x512"} <= sizes


def test_service_worker_scope_and_no_api_caching():
    r = client.get("/sw.js")
    assert r.status_code == 200 and "javascript" in r.headers["content-type"]
    assert r.headers["service-worker-allowed"] == "/"
    assert "no-cache" in r.headers["cache-control"]
    sw = r.text
    assert "startsWith('/api/')" in sw  # API responses are never cached
    for path in re.findall(r"'(/[^']*)'", sw.split("];")[0]):
        assert client.get(path).status_code == 200, path  # every shell file exists


def test_every_translation_key_exists_in_both_languages():
    src = _read("i18n.js")
    data = json.loads(src[src.index("{"): src.rindex("}") + 1])
    assert set(data["en"]) == set(data["ur"])
    assert all(v.strip() for lang in data.values() for v in lang.values())
    used = set(re.findall(r'data-i18n="([^"]+)"', _read("index.html")))
    used |= set(re.findall(r"\bt\('([a-z_A-Z]+)'\)", _read("app.js")))
    assert used <= set(data["en"]), used - set(data["en"])


class _Controls(HTMLParser):
    """Collects buttons, inputs and selects with whatever gives them an accessible name."""

    def __init__(self):
        super().__init__()
        self.items, self.labels_for, self.stack = [], set(), []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "label":
            if a.get("for"):
                self.labels_for.add(a["for"])
            self.stack.append("label")
        if tag in ("button", "input", "select", "textarea"):
            self.items.append({"tag": tag, "a": a, "text": "", "in_label": "label" in self.stack})
            if tag == "button":
                self.stack.append(self.items[-1])

    def handle_endtag(self, tag):
        if tag in ("label", "button") and self.stack:
            self.stack.pop()

    def handle_data(self, data):
        for s in self.stack:
            if isinstance(s, dict):
                s["text"] += data.strip()


def test_every_control_has_an_accessible_name():
    p = _Controls()
    p.feed(_read("index.html"))
    missing = []
    for it in p.items:
        a = it["a"]
        named = a.get("aria-label") or a.get("aria-labelledby") or it["text"] or it["in_label"] or a.get("id") in p.labels_for
        if not named:
            missing.append((it["tag"], a.get("id")))
    assert not missing, missing


def test_about_panel_uses_only_the_report_metrics():
    html = _read("index.html")
    about = html[html.index('<dialog id="about"'): html.index("</dialog>")]
    for v in ("0.680", "0.797", "0.917", "0.349", "0.849", "97.4%", "95.4%", "73.1%", "81.2%", "39 of 39", "217 of 218", "143 of 146"):
        assert v in about, v
    assert "not-skin" in about and "does not diagnose" in about


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_live_quality_estimate_matches_the_server_measure(tmp_path):
    rng = np.random.default_rng(0)
    g = cv2.GaussianBlur(rng.integers(0, 255, (256, 256)).astype(np.uint8), (5, 5), 1.2)
    want_sharp = float(cv2.Laplacian(g, cv2.CV_64F).var())
    want_mean = float(g.mean())
    src = tmp_path / "g.json"
    src.write_text(json.dumps(g.astype(float).ravel().tolist()))
    got = json.loads(_node("const c=require('./camera.js');const g=Float32Array.from(JSON.parse(require('fs').readFileSync("
                           + json.dumps(str(src)) + ",'utf8')));"
                           "console.log(JSON.stringify([c.laplacianVar(g,256,256),c.mean(g)]))"))
    assert abs(got[0] - want_sharp) / want_sharp < 1e-3
    assert abs(got[1] - want_mean) < 1e-3
    # same tiers as backend/app/quality.py
    t = quality.THRESH
    js = json.loads(_node("const c=require('./camera.js');console.log(JSON.stringify(c.THRESH))"))
    assert js == {k: t[k] for k in ("sharpness", "brightness_low", "brightness_high")}


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_crop_region_stays_inside_the_image():
    out = json.loads(_node("const c=require('./crop.js');console.log(JSON.stringify(["
                           "c.region(1000,600,1,0,0),c.region(1000,600,3,990,590),c.region(1000,600,2,500,300)]))"))
    full, corner, mid = out
    assert full["side"] == 600 and full["x"] >= 0 and full["x"] + full["side"] <= 1000
    assert corner["side"] == 200 and corner["x"] == 800 and corner["y"] == 400
    assert mid["side"] == 300 and mid["x"] == 350 and mid["y"] == 150


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_client_pdf_report_is_a_valid_pdf(tmp_path):
    pypdf = pytest.importorskip("pypdf")
    jpg = cv2.imencode(".jpg", np.full((60, 80, 3), 128, np.uint8))[1].tobytes()
    (tmp_path / "i.jpg").write_bytes(jpg)
    pdf = tmp_path / "r.pdf"
    _node("const p=require('./pdf.js');const fs=require('fs');const b=new Uint8Array(fs.readFileSync(" + json.dumps(str(tmp_path / "i.jpg")) + "));"
          "const out=p.buildReport({date:'2026-10-20',level:'HIGH',title:'High priority',message:'Please see a dermatologist soon.',"
          "reasons:['SCC probability 64% is above the 20% referral threshold'],probs:{SCC:.64,BCC:.2,ACK:.1,NEV:.03,MEL:.02,SEK:.01},top:'SCC',"
          "quality:{overall:'PASS',checks:{sharpness:{value:12,status:'PASS'}}},flags:['age 60+'],site:'Face',steps:['Book a visit'],"
          "disclaimer:'It does not diagnose.',images:[{label:'Photo',bytes:b,w:80,h:60}]});fs.writeFileSync(" + json.dumps(str(pdf)) + ",Buffer.from(out));")
    r = pypdf.PdfReader(str(pdf), strict=True)
    text = r.pages[0].extract_text()
    assert "HIGH" in text and "SCC" in text and "does not diagnose" in text
    assert len(r.pages[0].images) == 1


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_lesion_comparison_and_grouping():
    out = json.loads(_node(
        "const s=require('./store.js');const a={at:0,level:'LOW',probs:{SCC:.1,NEV:.9},lesion:'arm'};"
        "const b={at:86400000*30,level:'HIGH',probs:{SCC:.4,NEV:.6},lesion:'arm'};const c=s.compare(a,b);"
        "const g=s.groupByLesion([a,b,{at:1,lesion:''}]);console.log(JSON.stringify({c:c,g:[...g.keys()]}))"))
    assert out["c"]["days"] == 30 and out["c"]["levelChanged"] and out["c"]["to"] == "HIGH"
    assert out["c"]["rows"][0]["cls"] in ("SCC", "NEV") and abs(abs(out["c"]["rows"][0]["delta"]) - 0.3) < 1e-9
    assert out["g"] == ["arm", ""]


def test_screen_returns_enhanced_image_but_never_stores_images(lesion):
    from tests.conftest import encode
    r = client.post("/api/screen", files={"image": ("a.png", encode(lesion), "image/png")}, data={"save": "true"})
    j = r.json()
    assert j["enhanced_image"].startswith("data:image/jpeg") and j["gradcam"].startswith("data:image/jpeg")
    stored = client.get(f"/api/reports/{j['report_id']}").json()
    assert "enhanced_image" not in stored and "gradcam" not in stored
    client.delete(f"/api/reports/{j['report_id']}")


def test_two_photo_buttons_and_no_stale_cache():
    from fastapi.testclient import TestClient
    from app.main import app
    c = TestClient(app)
    r = c.get("/")
    html = r.text
    assert r.headers.get("cache-control") == "no-cache"
    # two separate, clearly labelled source buttons
    assert 'id="tab-camera"' in html and 'id="tab-upload"' in html
    assert ">Take photo<" in html and ">Upload photo<" in html
    # every script and the stylesheet carry the same version, and the service worker caches that version
    import re
    refs = re.findall(r'/static/[\w\-/]+\.(?:js|css)\?v=(\w+)', html)
    assert len(refs) == 7 and len(set(refs)) == 1
    sw = c.get("/sw.js").text
    assert "dermascanai-shell-v1'" not in sw and "dermascanai-shell-v7" in sw and refs[0] in sw
    assert c.get("/static/app.js").headers.get("cache-control") == "no-cache"
    js = c.get("/static/app.js").text
    assert "closest('label, button, input')" in js  # a click on the label inside the drop zone opens the picker once
    # small screens and Urdu: buttons and labels may wrap, the language button grows with its label, Urdu gets a taller line height
    css = _read("style.css")
    assert re.search(r"\.icon-btn\.txt-btn\s*\{[^}]*width:\s*auto", css)               # "English" is not cut to 40 px
    assert re.search(r"\.src-btn\s*\{[^}]*white-space:\s*normal", css)                  # upload / camera buttons wrap
    assert re.search(r"\.src-actions\s*\{[^}]*repeat\(auto-fit", css)                   # and stack instead of overflowing
    assert re.search(r"body\.lang-ur\s*\{[^}]*line-height:\s*2", css)                   # tall Nastaliq glyphs
    assert re.search(r"\.btn,[^{]*\{[^}]*white-space:\s*normal[^}]*overflow-wrap:\s*anywhere", css)
    assert not re.search(r"\.btn[^{]*\{[^}]*(?<!min-)width:\s*\d+px", css.split("Dec 2026: small screens")[1])  # no fixed widths in the new block


def test_demo_samples_section():
    """Demo samples (6): the section exists, the saved outputs are real model outputs, and the files are served."""
    from fastapi.testclient import TestClient
    from app.main import app
    c = TestClient(app)
    html = c.get("/").text
    assert 'id="demo-samples"' in html and 'id="demo-list"' in html
    assert 'data-i18n="demo_title"' in html
    r = c.get("/static/demo/samples.json")
    assert r.status_code == 200
    data = r.json()
    samples = data["samples"]
    assert len(samples) == 6
    levels = {s["referral"]["level"] for s in samples}
    assert {"HIGH", "UNCERTAIN", "LOW", "RETAKE"} <= levels
    assert len({s.get("top_class") for s in samples} - {None}) >= 3  # several different top classes; one of each referral level
    total = 0
    demo_dir = os.path.join(WEB, "demo")
    for s in samples:
        assert s["title"]["en"].strip() and s["title"]["ur"].strip()
        assert s["quality"]["overall"] in {"PASS", "WARN", "FAIL"}
        assert s["referral"]["message"].strip()
        if s["referral"]["level"] == "RETAKE":
            assert "top_class" not in s and "gradcam" not in s  # the model does not run on a failed photo
        else:
            assert s["top_class"] in s["probabilities"]
            assert abs(sum(s["probabilities"].values()) - 1) < 0.01
        for key in ("image", "gradcam"):
            if key in s:
                assert s[key].startswith("/static/demo/")
                assert c.get(s[key]).status_code == 200
    for name in os.listdir(demo_dir):
        total += os.path.getsize(os.path.join(demo_dir, name))
    assert total < 3 * 1024 * 1024
    # "Try this sample" runs the live /api/screen pipeline and does not save a report
    js = _read("app.js")
    assert "async function trySample" in js and "runScreening({ save: false, sample: s })" in js


def test_back_to_top_button():
    """Back to top: present, labelled in English and Urdu, themed, RTL-aware, reduced-motion aware."""
    html = _read("index.html")
    assert 'id="to-top"' in html and 'class="to-top"' in html
    assert 'aria-label="Back to top"' in html
    i18n = json.loads((lambda s: s[s.index("{"): s.rindex("}") + 1])(_read("i18n.js")))
    assert i18n["en"]["back_to_top"] == "Back to top" and i18n["ur"]["back_to_top"].strip()
    js = _read("app.js")
    assert "window.scrollY > 400" in js
    assert "behavior: reduceMotion() ? 'auto' : 'smooth'" in js
    assert "t('back_to_top')" in js  # the label follows the language
    css = _read("style.css")
    block = css.split("/* ---- Dec 2026: back to top button ---- */")[1]
    assert re.search(r"\.to-top\s*\{[^}]*position:\s*fixed[^}]*border-radius:\s*50%", block)
    assert re.search(r"body\.lang-ur \.to-top\s*\{[^}]*left:", block)          # Urdu: bottom-left
    assert "safe-area-inset-bottom" in block
    assert re.search(r"\.to-top\s*\{[^}]*width:\s*44px", block)                # 44 px on mobile
    assert re.search(r"min-width:\s*900px\)\s*\{\s*\.to-top\s*\{[^}]*width:\s*48px", block)  # 48 px on desktop
    assert "background: var(--tt-fill)" in block                              # follows light/dark theme variables
    sw = _read("sw.js")
    assert "dermascanai-shell-v7" in sw


def test_back_to_top_is_visible_animated_and_has_progress_ring():
    html = _read("index.html")
    assert 'class="to-top-ring"' in html and 'id="to-top-progress"' in html and 'class="to-top-arrow"' in html
    css = _read("style.css")
    block = css.split("/* ---- Dec 2026: back to top button ---- */")[1]
    assert "--tt-fill: #1d4ed8" in block and "border: 2px solid rgba(255, 255, 255, .92)" in block   # solid accent + 2 px light ring
    assert "stroke: #fff; stroke-width: 3" in block                                                   # thick white arrow
    assert "box-shadow: 0 6px 18px" in block                                                           # soft shadow
    assert "@keyframes tt-bounce" in block and "scale(1.08)" in block and "scale(.94)" in block        # hover bounce, lift, press
    assert "translateY(14px)" in block                                                                # slide up on appear
    reduced = block.split("@media (prefers-reduced-motion: reduce)")[1]
    assert "animation: none" in reduced and "transform: none" in reduced
    js = _read("app.js")
    assert "strokeDashoffset" in js and "RING_LEN" in js                                              # ring shows scroll %
    assert "dermascanai-shell-v7" in _read("sw.js")
