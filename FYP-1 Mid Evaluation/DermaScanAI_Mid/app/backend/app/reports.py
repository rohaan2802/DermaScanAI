"""De-identified screening history in SQLite. No names, IDs or images are stored."""
import json
import os
import sqlite3
import time
import uuid

DB = os.environ.get("DERMA_DB", os.path.join(os.path.dirname(__file__), "..", "reports.db"))


def _conn():
    c = sqlite3.connect(DB)
    c.execute("CREATE TABLE IF NOT EXISTS reports (id TEXT PRIMARY KEY, created REAL, level TEXT, body TEXT)")
    return c


def save(report):
    rid = uuid.uuid4().hex[:12]
    with _conn() as c:
        c.execute("INSERT INTO reports VALUES (?,?,?,?)", (rid, time.time(), report["referral"]["level"], json.dumps(report)))
    return rid


def list_reports(limit=50):
    with _conn() as c:
        rows = c.execute("SELECT id, created, level FROM reports ORDER BY created DESC LIMIT ?", (limit,)).fetchall()
    return [{"id": r[0], "created": r[1], "level": r[2]} for r in rows]


def get(rid):
    with _conn() as c:
        r = c.execute("SELECT body FROM reports WHERE id=?", (rid,)).fetchone()
    return json.loads(r[0]) if r else None


def delete(rid):
    with _conn() as c:
        return c.execute("DELETE FROM reports WHERE id=?", (rid,)).rowcount > 0
