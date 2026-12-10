"""Browser check of the upgraded UI (Playwright + Chrome). Writes screenshots to OUT.

Start the app first (uvicorn app.main:app --port 8000), then:
    pip install playwright && python tools/ui_smoke.py
INSECURE must be a non-localhost http address of the same server (tests the camera fallback).
"""
import os, time
from playwright.sync_api import sync_playwright

BASE = os.environ.get("BASE", "http://localhost:8000")
INSECURE = os.environ.get("INSECURE", "http://172.30.0.2:8000")
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IMG = os.environ.get("IMG", os.path.join(_ROOT, "demo_images"))  # the 21-image demo set (app\\demo_images)
OUT = os.environ.get("OUT", os.path.join(_ROOT, "docs", "demo", "ui_screenshots"))
CH = os.environ.get("CHROME") or None
log = []
errors = []

def ok(msg):
    log.append("PASS " + msg); print("PASS", msg, flush=True)


def check(cond, msg):
    if cond:
        ok(msg)
    else:
        log.append("FAIL " + msg); print("FAIL", msg, flush=True)

def watch(page, tag):
    page.on("console", lambda m: m.type == "error" and errors.append(f"{tag}: {m.text}"))
    page.on("pageerror", lambda e: errors.append(f"{tag}: pageerror {e}"))

def shot(page, name, full=False):
    time.sleep(0.5)
    page.screenshot(path=f"{OUT}/{name}.png", full_page=full)

def img(n):
    return next(os.path.join(IMG, f) for f in sorted(os.listdir(IMG)) if f.startswith(n + "_"))

with sync_playwright() as p:
    # 1. desktop, fake camera granted
    b = p.chromium.launch(executable_path=CH, args=["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"])
    ctx = b.new_context(viewport={"width": 1366, "height": 900}, color_scheme="light",
                          accept_downloads=True, permissions=["camera", "clipboard-read", "clipboard-write"])
    pg = ctx.new_page(); watch(pg, "desktop")
    pg.goto(BASE); pg.wait_for_selector("#model.ok", timeout=30000)
    check("Model ready" in pg.inner_text("#model-text"), "health pill shows model ready")
    shot(pg, "01_desktop_light_start")
    check(pg.inner_text("#tab-camera").strip() == "Take photo" and pg.inner_text("#tab-upload").strip() == "Upload photo",
          "two separate buttons: Take photo and Upload photo")
    pg.click("#tab-camera"); pg.wait_for_selector("#cam-meters:not([hidden])", timeout=15000); ok("Take photo starts the live camera")
    pg.wait_for_function("document.getElementById('m-light-s').textContent !== '-'", timeout=10000)
    check(pg.get_attribute("#m-light", "aria-valuenow") not in (None, "0"), "live light meter updates")
    shot(pg, "02_desktop_camera_live")
    sw_hidden = pg.is_hidden("#cam-switch")
    if not sw_hidden:
        pg.click("#cam-switch"); time.sleep(1); ok("camera switch clicked without error")
    else:
        ok("one fake camera: switch button hidden (expected for a single camera)")
    pg.click("#cam-capture"); pg.wait_for_selector("#cam-still:not([hidden])")
    check(pg.is_visible("#cam-retake") and pg.is_visible("#cam-use"), "capture shows Retake and Use this photo")
    shot(pg, "03_desktop_camera_captured")
    pg.click("#cam-retake"); pg.wait_for_selector("#cam-capture:not([hidden])", timeout=10000); ok("retake restarts the live camera")
    pg.click("#cam-capture"); pg.wait_for_selector("#cam-use:not([hidden])"); pg.click("#cam-use")
    pg.wait_for_selector("#quality .q-head .badge", timeout=20000)
    check(pg.is_visible("#preview-box"), "captured photo goes to the preview and server quality check")

    # 2. upload a real demo image, crop
    with pg.expect_file_chooser(timeout=5000) as fc:
        pg.click("#tab-upload")
    check(not fc.value.is_multiple(), "Upload photo opens the file picker")
    for sel, what in (("#drop .drop-title", "drop zone"), ("#panel-upload label[for='photo']", "Choose file")):
        with pg.expect_file_chooser(timeout=5000):
            pg.click(sel)
        ok(what + " opens the file picker")
    pg.set_input_files("#photo", img("02"))
    pg.wait_for_selector("#quality .q-head .badge", timeout=20000)
    check(pg.inner_text("#quality .q-head .badge") == "PASS", "demo image 02 passes the quality check")
    pg.click("#crop-open"); pg.wait_for_selector("#crop-box:not([hidden])")
    pg.fill("#crop-zoom", "2.5"); pg.dispatch_event("#crop-zoom", "input")
    pg.focus("#crop-canvas"); pg.keyboard.press("ArrowLeft"); pg.keyboard.press("ArrowUp")
    check("Crop:" in pg.inner_text("#crop-info"), "crop shows the output size")
    shot(pg, "04_desktop_crop")
    pg.click("#crop-apply"); pg.wait_for_function("document.getElementById('file-name').textContent.includes('cropped')")
    pg.wait_for_selector("#quality .q-head .badge", timeout=20000); ok("cropped photo re-checked by the server")
    # back to the unmodified photo for the verified demo result
    pg.click("#clear"); pg.set_input_files("#photo", img("02"))
    pg.wait_for_selector("#run:not([disabled])", timeout=20000)
    pg.click('#bodymap .v-front .part[data-region="FACE"]', position={'x': 7, 'y': 14})
    check(pg.input_value("#region") == "FACE", "body map click sets the body-site dropdown")
    pg.select_option("#region", "FOREARM")
    check(pg.get_attribute('#bodymap .part[data-region="FOREARM"]', "class").endswith("on"), "dropdown highlights the body map")
    pg.fill("#age", "64"); pg.fill("#lesion", "left forearm spot")
    pg.click("#run"); pg.wait_for_selector("#result-body .level-card", timeout=60000)
    lvl = pg.inner_text("#result-body .level-name")
    check(lvl == "HIGH", f"image 02 gives HIGH as in the verified demo set (got {lvl})")
    check(pg.is_visible("#result-body .next a[href*='dermatologist']"), "referral guidance with dermatologist search link")
    time.sleep(1)
    shot(pg, "05_desktop_result_heatmap", full=True)
    pg.fill("#heat-op", "30"); pg.dispatch_event("#heat-op", "input")
    op = pg.eval_on_selector("#result-body .overlay", "e => e.style.opacity")
    check(op == "0.3", "Grad-CAM opacity slider changes the overlay")
    pg.click("#result-body .seg button:first-child"); pg.wait_for_selector("#result-body .side")
    time.sleep(1.2); pg.locator("#result-body .imgview").scroll_into_view_if_needed(); shot(pg, "06_desktop_side_by_side")
    with pg.expect_download() as d:
        pg.click("#result-body .actions-bar button:first-child")
    path = f"{OUT}/report_from_ui.pdf"; d.value.save_as(path)
    from pypdf import PdfReader
    txt = PdfReader(path, strict=True).pages[0].extract_text()
    check("HIGH" in txt and "Forearm" in txt and "does not diagnose" in txt, "downloaded PDF contains level, site and disclaimer")
    pg.click("#result-body .actions-bar button[aria-label^='Copy']")
    clip = pg.evaluate("navigator.clipboard.readText()")
    check("not a diagnosis" in clip and "HIGH" in clip, "copy puts a summary on the clipboard")
    # second scan of the same lesion -> compare
    pg.click("#clear"); pg.set_input_files("#photo", img("08")); pg.wait_for_selector("#run:not([disabled])", timeout=20000)
    pg.fill("#lesion", "left forearm spot"); pg.click("#run")
    pg.wait_for_function("(e => e && e.textContent === 'LOW')(document.querySelector('#result-body .level-name'))", timeout=60000)
    ok("image 08 gives LOW")
    pg.wait_for_function("document.querySelectorAll('#local-list .scan').length >= 2")
    boxes = pg.query_selector_all("#local-list .scan input")
    boxes[0].check(); boxes[1].check()
    check(pg.is_enabled("#compare"), "compare enabled with two scans selected")
    pg.click("#compare"); pg.wait_for_selector("#compare-out table")
    check("days apart" in pg.inner_text("#compare-out"), "comparison shows time and probability change")
    pg.reload(); pg.wait_for_selector("#local-list .scan")
    check(len(pg.query_selector_all("#local-list .scan")) >= 2, "local scans survive a reload (IndexedDB)")
    pg.query_selector_all("#local-list .scan input")[0].check(); pg.query_selector_all("#local-list .scan input")[1].check(); pg.click("#compare")
    pg.locator("#compare-out").scroll_into_view_if_needed(); shot(pg, "07_desktop_compare")
    # about, urdu, larger text, dark
    pg.click("#about-btn"); pg.wait_for_selector("#about[open]"); time.sleep(0.6); shot(pg, "08_desktop_about")
    pg.keyboard.press("Escape"); check(pg.evaluate("!document.getElementById('about').open"), "Escape closes the About dialog")
    pg.click("#lang")
    check(pg.evaluate("document.documentElement.lang") == "ur" and "کیمرا" in pg.inner_text("#tab-camera"), "Urdu toggle translates key labels")
    pg.evaluate("window.scrollTo(0,0)"); shot(pg, "09_desktop_urdu")
    pg.click("#lang"); pg.click("#text-size"); check(pg.evaluate("document.documentElement.classList.contains('large-text')"), "larger text toggle")
    pg.click("#text-size"); pg.click("#theme"); check(pg.get_attribute("html", "data-theme") == "dark", "dark theme toggle")
    pg.evaluate("window.scrollTo(0,0)"); time.sleep(0.6); shot(pg, "10_desktop_dark")
    # keyboard: tab order reaches the camera tab and body map
    pg.reload(); pg.wait_for_selector("#model.ok", timeout=30000)
    pg.keyboard.press("Tab"); pg.keyboard.press("Tab")
    focused = [pg.evaluate("document.activeElement.id || document.activeElement.className")]
    for _ in range(12):
        pg.keyboard.press("Tab"); focused.append(pg.evaluate("document.activeElement.id || document.activeElement.getAttribute('aria-label') || ''"))
    check("tab-camera" in focused and "cam-start" in focused, "keyboard Tab reaches the camera controls")
    pg.focus('#bodymap .v-front .part[data-region="NOSE"]'); pg.keyboard.press("Enter")
    check(pg.input_value("#region") == "NOSE", "body map works with the keyboard")
    # offline shell
    pg.evaluate("navigator.serviceWorker.ready"); pg.reload(); time.sleep(1)
    ctx.set_offline(True); pg.reload(); pg.wait_for_selector("#tab-camera")
    check(pg.is_visible("#tab-camera"), "offline: the app shell still loads from the service worker")
    time.sleep(1); shot(pg, "11_desktop_offline_shell")
    ctx.set_offline(False)
    ctx.close()

    # 2. mobile width
    m = b.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True, has_touch=True, permissions=["camera"])
    mp = m.new_page(); watch(mp, "mobile")
    mp.goto(BASE); mp.wait_for_selector("#model.ok", timeout=30000)
    check(mp.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), "mobile: no horizontal scroll")
    shot(mp, "12_mobile_start")
    mp.click("#tab-camera"); mp.wait_for_selector("#cam-meters:not([hidden])", timeout=15000); time.sleep(1)
    shot(mp, "13_mobile_camera_live")
    mp.click("#cam-stop"); mp.click("#tab-upload")
    mp.set_input_files("#photo", img("07")); mp.wait_for_selector("#run:not([disabled])", timeout=20000)
    mp.locator(".site").scroll_into_view_if_needed(); shot(mp, "14_mobile_bodymap")
    mp.click("#run"); mp.wait_for_selector("#result-body .level-card", timeout=60000); time.sleep(1)
    check(mp.inner_text("#result-body .level-name") == "HIGH", "mobile: image 07 (AK) gives HIGH")
    check(mp.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), "mobile result: no horizontal scroll")
    shot(mp, "15_mobile_result", full=True)
    mp.click("#theme"); check(mp.get_attribute("html", "data-theme") == "dark", "mobile dark theme")
    mp.evaluate("window.scrollTo(0,0)"); shot(mp, "16_mobile_dark")
    m.close(); b.close()

    # 3. permission denied -> fallback
    b2 = p.chromium.launch(executable_path=CH, args=["--use-fake-device-for-media-stream", "--deny-permission-prompts"])
    c2 = b2.new_context(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
    d2 = c2.new_page(); watch(d2, "denied")
    d2.goto(BASE); d2.click("#cam-start"); d2.wait_for_selector("#cam-fallback:not([hidden])", timeout=15000)
    t = d2.inner_text("#cam-fallback-text")
    check("denied" in t or "could not" in t.lower(), f"permission denied shows the fallback ({t[:60]})")
    check(d2.is_visible("#cam-fallback label[for='photo']"), "fallback offers Choose file")
    d2.set_input_files("#photo", img("09")); d2.wait_for_selector("#run:not([disabled])", timeout=20000); ok("file input works after denial")
    shot(d2, "17_mobile_permission_denied_fallback")
    c2.close()
    # 4. insecure origin (not https / localhost)
    c3 = b2.new_context(viewport={"width": 390, "height": 844})
    d3 = c3.new_page(); watch(d3, "insecure")
    d3.goto(INSECURE); d3.wait_for_selector("#model.ok", timeout=30000)
    check(d3.get_attribute("#tab-upload", "aria-pressed") == "true", "insecure origin opens on the Upload tab")
    with d3.expect_file_chooser(timeout=5000) as fc3:
        d3.click("#tab-camera")
    d3.wait_for_selector("#cam-fallback:not([hidden])")
    check(fc3.value is not None, "insecure origin: Take photo opens the native camera / file picker instead")
    check(d3.is_hidden("#cam-start"), "Start camera hidden where the live camera cannot work")
    check("secure" in d3.inner_text("#cam-fallback-text"), "http on a LAN address: secure-context fallback, Upload tab selected")
    shot(d3, "18_mobile_insecure_fallback")
    c3.close(); b2.close()

errs = [e for e in errors if "favicon" not in e and "ERR_INTERNET_DISCONNECTED" not in e]
check(not errs, "no console errors" + ("" if not errs else ": " + " | ".join(errs[:5])))
open(f"{OUT}/e2e_log.txt", "w").write("\n".join(log) + "\n")
print(sum(x.startswith("PASS") for x in log), "passed,", sum(x.startswith("FAIL") for x in log), "failed")
