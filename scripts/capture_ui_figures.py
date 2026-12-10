"""Take the UI screenshots used by make_doc_figures.py (Playwright + Chromium).

Start the web app first (run_app.sh or run_app.bat), then:
    pip install playwright && python -m playwright install chromium
    BASE=http://127.0.0.1:8000 python scripts/capture_ui_figures.py --out captures

Screens real demo photos (01, 02, 08, 17) through the running server; nothing is mocked.
"""
import argparse
import os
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


def shot(pg, name):
    time.sleep(0.8)
    pg.screenshot(path=f"{OUT}/{name}.png")


def screen(pg, n, age=None, region=None):
    if pg.is_visible("#clear"):
        pg.click("#clear")
    pg.set_input_files("#photo", img(n))
    pg.wait_for_selector("#run:not([disabled])", timeout=30000)
    if age:
        pg.fill("#age", str(age))
    if region:
        pg.select_option("#region", region)
    pg.click("#run")
    pg.wait_for_selector("#result-body .level-card", timeout=60000)


with sync_playwright() as p:
    b=p.chromium.launch(executable_path=CH)
    ctx=b.new_context(viewport={"width":1440,"height":900},color_scheme="light")
    pg=ctx.new_page(); pg.goto(BASE); pg.wait_for_selector("#model.ok",timeout=30000)
    shot(pg,"ui_start_light")
    # quality fail
    pg.set_input_files("#photo", img("17")); pg.wait_for_selector("#quality .q-head .badge",timeout=30000)
    pg.locator("#quality").scroll_into_view_if_needed(); pg.evaluate("window.scrollBy(0,-120)"); shot(pg,"ui_quality_fail")
    pg.click("#clear")
    # crop
    pg.set_input_files("#photo", img("02")); pg.wait_for_selector("#quality .q-head .badge",timeout=30000)
    pg.click("#crop-open"); pg.wait_for_selector("#crop-box:not([hidden])"); pg.fill("#crop-zoom","2.0"); pg.dispatch_event("#crop-zoom","input")
    pg.locator("#crop-box").scroll_into_view_if_needed(); shot(pg,"ui_crop")
    pg.keyboard.press("Escape"); pg.reload(); pg.wait_for_selector("#model.ok",timeout=30000)
    screen(pg,"02",age=64,region="FOREARM")
    pg.locator("#result-body .level-card").scroll_into_view_if_needed(); pg.evaluate("window.scrollBy(0,-90)"); shot(pg,"ui_result_high")
    pg.locator("#result-body .imgview").scroll_into_view_if_needed(); pg.evaluate("window.scrollBy(0,-90)"); shot(pg,"ui_result_gradcam")
    pg.click("#result-body .seg button:first-child"); pg.wait_for_selector("#result-body .side"); time.sleep(1)
    pg.locator("#result-body .imgview").scroll_into_view_if_needed(); pg.evaluate("window.scrollBy(0,-90)"); shot(pg,"ui_side_by_side")
    screen(pg,"08")
    pg.locator("#result-body .level-card").scroll_into_view_if_needed(); pg.evaluate("window.scrollBy(0,-90)"); shot(pg,"ui_result_low")
    pg.click("#lang"); pg.evaluate("window.scrollTo(0,0)"); shot(pg,"ui_urdu"); pg.click("#lang")
    pg.click("#theme"); pg.evaluate("window.scrollTo(0,0)"); shot(pg,"ui_dark")
    ctx.close()
    m=b.new_context(viewport={"width":390,"height":844},device_scale_factor=2,is_mobile=True,has_touch=True,color_scheme="light")
    pg=m.new_page(); pg.goto(BASE); pg.wait_for_selector("#model.ok",timeout=30000); shot(pg,"m_start")
    screen(pg,"01"); pg.locator("#result-body .level-card").scroll_into_view_if_needed(); shot(pg,"m_result")
    pg.locator("#result-body .imgview").scroll_into_view_if_needed(); shot(pg,"m_gradcam")
    b.close()
print("saved screenshots to", OUT)
