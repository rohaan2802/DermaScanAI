"""Local, de-identified report history (Storage layer; FR-09, NFR-04).

Each screening is saved as one JSON file plus a small thumbnail. No name,
contact detail or patient ID is ever stored -- the report ID comes from the
timestamp. save() refuses records containing identifying keys, so a future
form field cannot leak into storage by accident. Storage is local only;
encryption at rest is planned (docs/requirements.md, NFR-04), not implemented.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from dermascan import paths

# Keys that must never be stored, anywhere in the record.
FORBIDDEN_KEYS = {"full_name", "patient_name", "email", "phone", "cnic", "address",
                  "patient_id", "lesion_id", "img_id", "dob", "date_of_birth"}
# "name" is also forbidden, but only where a person's name could appear: the
# top level and the user-entered details. Elsewhere it is ordinary vocabulary
# (a quality check is called "Sharpness").
PERSON_SECTIONS = {"", "details"}


class IdentifyingDataError(ValueError):
    """Raised when a report would store personally identifying data."""


def _find_forbidden(obj, path="") -> list:
    found = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            here = f"{path}.{key}" if path else str(key)
            k = str(key).lower()
            if k in FORBIDDEN_KEYS or (k == "name" and path in PERSON_SECTIONS):
                found.append(here)
            found += _find_forbidden(value, here)
    elif isinstance(obj, (list, tuple)):
        for i, value in enumerate(obj):
            found += _find_forbidden(value, f"{path}[{i}]")
    return found


def save(record: dict, image_bgr: np.ndarray, folder: Path | None = None,
         now: datetime | None = None) -> str:
    """Persist a report and its thumbnail; returns the new report ID."""
    bad = _find_forbidden(record)
    if bad:
        raise IdentifyingDataError(f"Refusing to store identifying fields: {bad}")

    folder = Path(folder) if folder else paths.reports_dir()
    folder.mkdir(parents=True, exist_ok=True)
    now = now or datetime.now()
    base = "DSA-" + now.strftime("%Y%m%d-%H%M%S")
    report_id, suffix = base, 1
    while (folder / f"{report_id}.json").exists():   # same-second screenings
        suffix += 1
        report_id = f"{base}-{suffix}"

    thumb = image_bgr
    h, w = thumb.shape[:2]
    scale = 256 / max(h, w)
    if scale < 1:
        thumb = cv2.resize(thumb, (max(int(w * scale), 1), max(int(h * scale), 1)),
                           interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if ok:
        buf.tofile(str(folder / f"{report_id}.jpg"))

    record = dict(record, id=report_id, created=now.isoformat(timespec="seconds"))
    with open(folder / f"{report_id}.json", "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=1)
    return report_id


def list_reports(folder: Path | None = None) -> list:
    """All saved reports, newest first. Unreadable files are skipped."""
    folder = Path(folder) if folder else paths.reports_dir()
    if not folder.is_dir():
        return []
    out = []
    for path in folder.glob("DSA-*.json"):
        try:
            with open(path, encoding="utf-8") as fh:
                out.append(json.load(fh))
        except (OSError, json.JSONDecodeError):
            continue
    return sorted(out, key=lambda r: (r.get("created", ""), r.get("id", "")), reverse=True)


def clear_reports(folder: Path | None = None) -> int:
    """Delete every local DSA-*.json report and matching .jpg thumbnail. Returns count removed."""
    folder = Path(folder) if folder else paths.reports_dir()
    if not folder.is_dir():
        return 0
    removed = 0
    for path in list(folder.glob("DSA-*.json")):
        stem = path.stem
        try:
            path.unlink(missing_ok=True)
            removed += 1
        except OSError:
            continue
        thumb = folder / f"{stem}.jpg"
        try:
            thumb.unlink(missing_ok=True)
        except OSError:
            pass
    return removed


def thumbnail_path(report_id: str, folder: Path | None = None) -> Path:
    folder = Path(folder) if folder else paths.reports_dir()
    return folder / f"{report_id}.jpg"
