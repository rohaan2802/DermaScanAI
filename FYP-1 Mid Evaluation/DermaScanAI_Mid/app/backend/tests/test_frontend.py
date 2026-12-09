import os
import re

from fastapi.testclient import TestClient

from app.main import app

WEB = os.path.join(os.path.dirname(__file__), "..", "..", "frontend")
client = TestClient(app)


def test_index_and_static_files_are_served():
    r = client.get("/")
    assert r.status_code == 200 and "DermaScanAI" in r.text
    for name in ("app.js", "style.css"):
        assert client.get("/static/" + name).status_code == 200


def test_every_id_used_by_the_script_exists_in_the_page():
    html = open(os.path.join(WEB, "index.html"), encoding="utf-8").read()
    js = open(os.path.join(WEB, "app.js"), encoding="utf-8").read()
    ids = set(re.findall(r'id="([^"]+)"', html))
    used = set(re.findall(r"\$\('([^']+)'\)", js))
    assert used <= ids, used - ids


def test_page_only_calls_existing_endpoints():
    js = open(os.path.join(WEB, "app.js"), encoding="utf-8").read()
    routes = {r.path for r in app.routes}
    for path in set(re.findall(r"'(/api/[a-z]+)'", js)):
        assert path in routes, path
