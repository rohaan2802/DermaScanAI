"""Take the UI screenshots used by make_doc_figures.py (Playwright + Chromium, 2x pixel density).

Start the web app first (run_app.sh / run_app.bat, with the trained model installed), then:
    pip install playwright && python -m playwright install chromium
    python scripts/capture_ui_figures.py --base http://127.0.0.1:8000 --out captures

Real demo photos (01, 02, 08, 17) go through the running server; nothing is mocked. The camera shot
uses Chromium's fake capture device fed with demo photo 02 (needs ffmpeg), because a headless
browser has no real camera. Each screenshot is taken of the page region that matters (element
screenshots), so the figures can show it large.
"""
import argparse
import os
import subprocess
import tempfile
import time

from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(description="UI screenshots for the README figures")
ap.add_argument("--out", default="captures")
ap.add_argument("--base", default=os.environ.get("BASE", "http://127.0.0.1:8000"))
ap.add_argument("--chrome", default=os.environ.get("CHROME") or None, help="optional Chromium executable")
a = ap.parse_args()
BASE, OUT, CH = a.base, a.out, a.chrome
IMG = os.path.join(ROOT, "web_app", "demo_images")
os.makedirs(OUT, exist_ok=True)


def img(n):
    return next(os.path.join(IMG, f) for f in sorted(os.listdir(IMG)) if f.startswith(n + "_"))


def el_shot(pg, sel, name):
    # sticky bars would be painted over tall element screenshots, so they are made static first
    pg.add_style_tag(content=".topbar,.grid>.col:last-child{position:static!important}")
    time.sleep(0.7)
    pg.locator(sel).first.screenshot(path=f"{OUT}/{name}.png")


def view_shot(pg, name):
    time.sleep(0.7)
    pg.screenshot(path=f"{OUT}/{name}.png")


def ready(pg):
    pg.goto(BASE)
    pg.wait_for_selector("#model.ok", timeout=60000)


def screen(pg, n, age=None, region=None):
    if pg.is_visible("#clear"):
        pg.click("#clear")
    pg.click("#tab-upload")
    pg.set_input_files("#photo", img(n))
    pg.wait_for_selector("#run:not([disabled])", timeout=30000)
    if age:
        pg.fill("#age", str(age))
    if region:
        pg.select_option("#region", region)
    pg.click("#run")
    pg.wait_for_selector("#result-body .level-card", timeout=60000)


PHOTO_CARD = "section:has(#h-photo)"
y4m = os.path.join(tempfile.mkdtemp(), "lesion.y4m")
subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-loop", "1", "-i", img("02"), "-t", "3", "-vf",
                "scale=640:480:force_original_aspect_ratio=increase,crop=640:480", "-pix_fmt", "yuv420p", y4m], check=True)

with sync_playwright() as p:
    b = p.chromium.launch(executable_path=CH, args=["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
                                                    f"--use-file-for-fake-video-capture={y4m}"])
    ctx = b.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=2, color_scheme="light",
                        permissions=["camera"], accept_downloads=True)
    pg = ctx.new_page()
    ready(pg)
    view_shot(pg, "ui_start")
    # live camera with the fake device
    pg.click("#tab-camera")  # starts the live camera straight away
    pg.wait_for_function("document.getElementById('cam-video').readyState >= 2", timeout=20000)
    time.sleep(2.0)
    el_shot(pg, PHOTO_CARD, "ui_camera")
    if pg.is_visible("#cam-stop"):
        pg.click("#cam-stop")
    # quality gate on the blurred photo
    pg.click("#tab-upload")
    pg.set_input_files("#photo", img("17"))
    pg.wait_for_selector("#quality .q-head .badge", timeout=30000)
    el_shot(pg, PHOTO_CARD, "ui_quality_fail")
    pg.click("#clear")
    # crop tool
    pg.set_input_files("#photo", img("02"))
    pg.wait_for_selector("#quality .q-head .badge", timeout=30000)
    pg.click("#crop-open")
    pg.wait_for_selector("#crop-box:not([hidden])")
    pg.fill("#crop-zoom", "2.0")
    pg.dispatch_event("#crop-zoom", "input")
    el_shot(pg, "#crop-box", "ui_crop")
    pg.keyboard.press("Escape")
    ready(pg)
    # HIGH result for the SCC photo
    screen(pg, "02", age=64, region="FOREARM")
    el_shot(pg, "#result", "ui_result_high")
    el_shot(pg, "#result-body .imgview", "ui_gradcam")
    pg.click("#result-body .seg button:first-child")
    pg.wait_for_selector("#result-body .side")
    el_shot(pg, "#result-body .imgview", "ui_side_by_side")
    # PDF report
    with pg.expect_download() as dl:
        pg.click("#result-body .actions-bar button:first-child")
    dl.value.save_as(f"{OUT}/report.pdf")
    subprocess.run(["pdftoppm", "-png", "-r", "200", "-f", "1", "-l", "1", "-singlefile",
                    f"{OUT}/report.pdf", f"{OUT}/ui_pdf"], check=True)
    # LOW result for the naevus photo
    screen(pg, "08")
    el_shot(pg, "#result", "ui_result_low")
    # history (server and this device)
    pg.click("#refresh")
    time.sleep(1)
    el_shot(pg, "section:has(#h-history)", "ui_history_server")
    el_shot(pg, "section:has(#h-local)", "ui_history_local")
    pg.click("#lang")
    pg.evaluate("window.scrollTo(0,0)")
    view_shot(pg, "ui_urdu")
    pg.click("#lang")
    pg.click("#theme")
    pg.evaluate("window.scrollTo(0,0)")
    view_shot(pg, "ui_dark")
    ctx.close()
    m = b.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True, has_touch=True,
                      color_scheme="light")
    pg = m.new_page()
    ready(pg)
    view_shot(pg, "m_start")
    screen(pg, "01")
    pg.locator("#result-body .level-card").scroll_into_view_if_needed()
    view_shot(pg, "m_result")
    pg.locator("#result-body .imgview").scroll_into_view_if_needed()
    view_shot(pg, "m_gradcam")
    b.close()
print("saved screenshots to", OUT)
