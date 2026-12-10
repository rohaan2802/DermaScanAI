"""Patient details: form schema and encoding for the metadata model (FR-05, FR-06).

The same `encode()` is used to build training features from PAD-UFES-20 and
to encode what a user types into the app, so the model always sees data in
exactly the format it was trained on.

Which fields reach the model, and why
-------------------------------------
PAD-UFES-20 only recorded sex, Fitzpatrick skin type, lesion diameter and the
lifestyle questions for lesions that were sent for biopsy. Every cancer was
biopsied; most benign lesions were not. So those fields are missing for
61-80% of ACK/NEV/SEK samples and for 0% of BCC/SCC/MEL samples, and a model
given them learns "field missing = not cancer" -- a perfect score on the
dataset and useless on a real user, who simply skipped the question.

The model therefore uses only fields recorded for *every* lesion:

    age, body region, and six yes/no symptoms (itch, grew, hurt, changed,
    bled, raised)

The symptoms are also the clinically useful ones for SCC vs actinic
keratosis. In PAD-UFES-20, SCC vs ACK: grew 66% vs 19%, raised 78% vs 28%,
changed 24% vs 4%, bled 31% vs 12%, hurt 22% vs 7%.

Sex, skin type and diameter are still collected (optional) and stored with
the report, so results can be broken down by subgroup (FR-11), but they are
never model inputs. tests/test_metadata.py enforces this.

"Unknown" answers (iteration 2)
-------------------------------
Even the fields we keep carry a recording pattern. "Has it grown?" and "Has it
changed?" were answered "unknown" for 39% of SCC and 32% of BCC photos but for
under 1% of AK photos. With "unknown" as its own input, the model learns
"growth unknown, so more likely cancer" -- a fact about how the clinic took
histories, not about the lesion, and a push toward cancer for any user who
simply does not know.

Age and body region have the opposite problem: they were recorded for every
photo, so their "unknown" inputs were never seen in training. A skipped age
was read as age 0, which made cancers look less likely (on held-out patients,
10 of 218 cancers were told "low risk" with the age left blank, against 1 with
it filled in).

`fill_unknown()` handles both the same way: an unknown answer becomes the
average answer among the training photos (mean age, region frequencies, the
"yes" rate of each symptom; stored in the model as `unknown_fill`), and the
"unknown" inputs are dropped. A blank answer then reads as an average patient
and carries no signal of its own. `encode()` is unchanged, so the form,
reports and tests keep one encoding.
"""

from __future__ import annotations

import math

import numpy as np

YES, NO, UNKNOWN = "Yes", "No", "Unknown"
ANSWERS = (YES, NO, UNKNOWN)

# The 14 body regions that occur in PAD-UFES-20 (its paper lists 15
# macro-regions; "shin" never appears in the data).
REGIONS = ["Face", "Nose", "Ear", "Lip", "Scalp", "Neck", "Chest", "Abdomen",
           "Back", "Arm", "Forearm", "Hand", "Thigh", "Foot"]

SYMPTOMS = [
    ("itch", "Itches"),
    ("grew", "Has grown recently"),
    ("hurt", "Hurts"),
    ("changed", "Has changed recently"),
    ("bleed", "Has bled"),
    ("elevation", "Is raised above the skin"),
]

# Collected for subgroup reporting only -- never passed to the model.
SEXES = ["Male", "Female"]
FITZPATRICK = ["I", "II", "III", "IV", "V", "VI"]

AGE_SCALE = 100.0
MAX_AGE = 120


def _feature_names() -> list:
    names = ["age_scaled", "age_unknown"]
    names += [f"region={r}" for r in REGIONS] + ["region_unknown"]
    for key, _ in SYMPTOMS:
        names += [f"{key}=yes", f"{key}_unknown"]
    return names


FEATURE_NAMES = _feature_names()
N_FEATURES = len(FEATURE_NAMES)            # 2 + 15 + 12 = 29

FILLED_FEATURE_NAMES = [n for n in FEATURE_NAMES if not n.endswith("_unknown")]   # 21


def _fill_groups() -> list:
    """(unknown flag, the features it stands in for), for fill_unknown()."""
    groups = [("age_unknown", ["age_scaled"]),
              ("region_unknown", [f"region={r}" for r in REGIONS])]
    groups += [(f"{key}_unknown", [f"{key}=yes"]) for key, _ in SYMPTOMS]
    return groups


FILL_GROUPS = _fill_groups()


def empty_form() -> dict:
    return {
        "age": None,
        "region": UNKNOWN,
        "symptoms": {key: UNKNOWN for key, _ in SYMPTOMS},
        # report-only
        "sex": UNKNOWN,
        "fitzpatrick": UNKNOWN,
        "diameter_mm": None,
    }


def validate(form: dict) -> list:
    """Return a list of human-readable problems; empty means the form is valid."""
    problems = []
    age = form.get("age")
    if age is not None:
        if isinstance(age, bool) or not isinstance(age, (int, float)) or math.isnan(age):
            problems.append("Age must be a number of years.")
        elif not 0 <= age <= MAX_AGE:
            problems.append(f"Age must be between 0 and {MAX_AGE}.")
    if form.get("region", UNKNOWN) not in REGIONS + [UNKNOWN]:
        problems.append(f"Unknown body region: {form.get('region')!r}.")
    symptoms = form.get("symptoms", {})
    for key, label in SYMPTOMS:
        if symptoms.get(key, UNKNOWN) not in ANSWERS:
            problems.append(f"'{label}' must be Yes, No or Unknown.")
    unknown_keys = set(symptoms) - {k for k, _ in SYMPTOMS}
    if unknown_keys:
        problems.append(f"Unexpected symptom fields: {sorted(unknown_keys)}.")
    if form.get("sex", UNKNOWN) not in SEXES + [UNKNOWN]:
        problems.append("Sex must be Male, Female or Unknown.")
    if form.get("fitzpatrick", UNKNOWN) not in FITZPATRICK + [UNKNOWN]:
        problems.append("Skin type must be Fitzpatrick I-VI or Unknown.")
    d = form.get("diameter_mm")
    if d is not None and (not isinstance(d, (int, float)) or not 0 < d <= 200):
        problems.append("Diameter must be between 0 and 200 mm.")
    return problems


def encode(form: dict) -> tuple:
    """Form -> (float32 vector of length N_FEATURES, names, number of missing answers).

    Unanswered questions get an explicit "unknown" flag instead of a guessed
    value, so the model can tell "not answered" apart from "no".
    """
    problems = validate(form)
    if problems:
        raise ValueError("; ".join(problems))

    vec, missing = [], 0
    age = form.get("age")
    if age is None:
        vec += [0.0, 1.0]
        missing += 1
    else:
        vec += [float(age) / AGE_SCALE, 0.0]

    region = form.get("region", UNKNOWN)
    vec += [1.0 if region == r else 0.0 for r in REGIONS]
    vec.append(1.0 if region == UNKNOWN else 0.0)
    missing += region == UNKNOWN

    symptoms = form.get("symptoms", {})
    for key, _ in SYMPTOMS:
        answer = symptoms.get(key, UNKNOWN)
        vec += [1.0 if answer == YES else 0.0, 1.0 if answer == UNKNOWN else 0.0]
        missing += answer == UNKNOWN

    out = np.asarray(vec, dtype=np.float32)
    assert out.shape == (N_FEATURES,)
    return out, list(FEATURE_NAMES), int(missing)


def fill_values(encoded) -> dict:
    """Feature name -> average answer among rows where it was answered.

    `encoded` is an (n, N_FEATURES) matrix from encode(): mean age, the share
    of each body region, the "yes" rate of each symptom. Computed on training
    rows only, then stored with the model as `unknown_fill`.
    """
    m = np.atleast_2d(np.asarray(encoded, np.float64))
    if m.shape[1] != N_FEATURES:
        raise ValueError(f"Expected {N_FEATURES} columns, got {m.shape[1]}")
    out = {}
    for flag, cols in FILL_GROUPS:
        answered = m[:, FEATURE_NAMES.index(flag)] == 0
        for c in cols:
            v = m[answered, FEATURE_NAMES.index(c)]
            out[c] = float(v.mean()) if v.size else 0.0
    return out


def fill_unknown(encoded, fill: dict) -> np.ndarray:
    """encode() output -> FILLED_FEATURE_NAMES order: each unknown answer is
    replaced by its training average and the "unknown" inputs are dropped.

    Accepts one vector (N_FEATURES,) or a matrix (n, N_FEATURES).
    """
    x = np.asarray(encoded, np.float64)
    single = x.ndim == 1
    m = np.atleast_2d(x).copy()
    if m.shape[1] != N_FEATURES:
        raise ValueError(f"Expected {N_FEATURES} values, got {m.shape[1]}")
    check_fill(fill)
    for flag, cols in FILL_GROUPS:
        unknown = m[:, FEATURE_NAMES.index(flag)] == 1
        for c in cols:
            m[unknown, FEATURE_NAMES.index(c)] = float(fill[c])
    out = m[:, [FEATURE_NAMES.index(n) for n in FILLED_FEATURE_NAMES]]
    return out[0] if single else out


def check_fill(fill: dict) -> None:
    """ValueError unless `fill` has a plausible value for every filled feature."""
    missing = [n for n in FILLED_FEATURE_NAMES if n not in fill]
    if missing:
        raise ValueError(f"Fill values missing for: {', '.join(missing)}")
    top = {"age_scaled": MAX_AGE / AGE_SCALE}
    bad = [n for n in FILLED_FEATURE_NAMES
           if not 0.0 <= float(fill[n]) <= top.get(n, 1.0)]
    if bad:
        raise ValueError(f"Fill values out of range for: {', '.join(bad)}")


# ---------------------------------------------------------------------------
# Converters from the two data sources into the same form
# ---------------------------------------------------------------------------

def _pad_answer(value) -> str:
    text = str(value).strip().upper()
    if text in ("TRUE", "1", "1.0"):
        return YES
    if text in ("FALSE", "0", "0.0"):
        return NO
    return UNKNOWN                              # "UNK", NaN, blank


def from_pad_row(row) -> dict:
    """One row of PAD-UFES-20 metadata.csv (dict or pandas Series) -> form."""
    form = empty_form()
    age = row.get("age")
    if age is not None and not (isinstance(age, float) and math.isnan(age)):
        form["age"] = int(age)
    region = str(row.get("region", "")).strip().title()
    if region in REGIONS:
        form["region"] = region
    form["symptoms"] = {key: _pad_answer(row.get(key)) for key, _ in SYMPTOMS}

    sex = str(row.get("gender", "")).strip().title()
    if sex in SEXES:
        form["sex"] = sex
    fitz = row.get("fitspatrick")
    try:
        form["fitzpatrick"] = FITZPATRICK[int(float(fitz)) - 1]
    except (TypeError, ValueError, IndexError):
        pass
    diameters = [row.get("diameter_1"), row.get("diameter_2")]
    diameters = [float(d) for d in diameters
                 if d is not None and str(d) != "nan" and 0 < float(d) <= 200]
    if diameters:
        form["diameter_mm"] = max(diameters)
    return form


# ISIC gives only coarse sites for PAD-UFES-20 images; the finest available
# level is mapped to the nearest PAD region. Used to pre-fill demo samples.
_ISIC_SITE_TO_REGION = {
    "ear": "Ear", "nose": "Nose", "lip": "Lip", "scalp": "Scalp", "neck": "Neck",
    "face": "Face", "head": "Face", "head and neck": "Face",
    "chest": "Chest", "abdomen": "Abdomen", "back": "Back",
    "posterior trunk": "Back", "anterior trunk": "Chest", "trunk": "Back",
    "upper arm": "Arm", "upper extremity": "Arm", "forearm": "Forearm",
    "hand": "Hand", "thigh": "Thigh", "lower extremity": "Thigh", "foot": "Foot",
}


def from_sample(record: dict) -> dict:
    """A samples/samples_index.json record (ISIC fields) -> form."""
    form = empty_form()
    if record.get("age") is not None:
        form["age"] = int(record["age"])
    if record.get("region") in REGIONS:
        form["region"] = record["region"]
    for key in ("site_3", "site_detail", "site"):
        if form["region"] != UNKNOWN:
            break
        region = _ISIC_SITE_TO_REGION.get(str(record.get(key) or "").strip().lower())
        if region:
            form["region"] = region
            break
    sex = str(record.get("sex") or "").title()
    if sex in SEXES:
        form["sex"] = sex
    if record.get("fitzpatrick") in FITZPATRICK:
        form["fitzpatrick"] = record["fitzpatrick"]
    symptoms = record.get("symptoms") or {}
    for key, _ in SYMPTOMS:
        if symptoms.get(key) in ANSWERS:
            form["symptoms"][key] = symptoms[key]
    d = record.get("diameter_mm")
    if isinstance(d, (int, float)) and 0 < d <= 200:
        form["diameter_mm"] = float(d)
    return form


def summary(form: dict) -> str:
    """One readable line for reports and the history screen."""
    age = form.get("age")
    parts = [f"{age} y" if age is not None else "age not given",
             form.get("region", UNKNOWN).lower()]
    yes = [label.lower() for key, label in SYMPTOMS
           if form.get("symptoms", {}).get(key) == YES]
    if yes:
        parts.append("; ".join(yes))
    return ", ".join(parts)
