"""Patient details encoding (FR-05) and the leakage guard (NFR-06)."""

import numpy as np
import pytest

from dermascan import metadata as md


def filled_form(**over):
    form = md.empty_form()
    form.update(age=70, region="Face")
    form["symptoms"].update(grew=md.YES, bleed=md.NO)
    form.update(over)
    return form


def test_vector_has_fixed_length_and_names():
    vec, names, _ = md.encode(md.empty_form())
    assert vec.shape == (md.N_FEATURES,) == (len(names),)
    assert md.N_FEATURES == 29
    assert vec.dtype == np.float32


def test_unanswered_questions_are_flagged_not_guessed():
    vec, names, missing = md.encode(md.empty_form())
    d = dict(zip(names, vec, strict=True))
    assert d["age_unknown"] == 1 and d["age_scaled"] == 0
    assert d["region_unknown"] == 1
    assert all(d[f"{k}_unknown"] == 1 for k, _ in md.SYMPTOMS)
    assert missing == 2 + len(md.SYMPTOMS)


def test_unknown_is_different_from_no():
    """'Not answered' and 'No' must produce different model inputs."""
    no = md.empty_form()
    no["symptoms"]["bleed"] = md.NO
    unknown = md.empty_form()
    assert not np.array_equal(md.encode(no)[0], md.encode(unknown)[0])


def test_answers_are_encoded():
    d = dict(zip(md.FEATURE_NAMES, md.encode(filled_form())[0], strict=True))
    assert d["age_scaled"] == pytest.approx(0.70)
    assert d["region=Face"] == 1
    assert d["grew=yes"] == 1 and d["grew_unknown"] == 0
    assert d["bleed=yes"] == 0 and d["bleed_unknown"] == 0


@pytest.mark.parametrize("field,value", [
    ("sex", "Female"), ("sex", "Male"), ("fitzpatrick", "V"), ("diameter_mm", 25.0),
])
def test_report_only_fields_never_reach_the_model(field, value):
    """NFR-06: in PAD-UFES-20 these fields are only recorded for biopsied (mostly
    cancerous) lesions, so feeding them in would leak the label."""
    base = md.encode(filled_form())[0]
    changed = md.encode(filled_form(**{field: value}))[0]
    assert np.array_equal(base, changed)


def test_no_feature_name_mentions_a_leaky_field():
    leaky = ("sex", "gender", "fitz", "diameter", "smoke", "drink", "biops")
    assert not [n for n in md.FEATURE_NAMES if any(x in n.lower() for x in leaky)]


@pytest.mark.parametrize("form,message", [
    ({"age": -1}, "between"),
    ({"age": 150}, "between"),
    ({"age": "seventy"}, "number"),
    ({"region": "Moon"}, "region"),
    ({"symptoms": {"grew": "Maybe"}}, "Yes, No or Unknown"),
    ({"symptoms": {"sneezes": "Yes"}}, "Unexpected"),
    ({"diameter_mm": 0}, "Diameter"),
])
def test_invalid_input_is_rejected_with_a_reason(form, message):
    full = md.empty_form()
    full.update({k: v for k, v in form.items() if k != "symptoms"})
    full["symptoms"].update(form.get("symptoms", {}))
    with pytest.raises(ValueError, match=message):
        md.encode(full)


def test_pad_row_conversion():
    row = {"age": 69, "region": "FACE", "gender": "MALE", "fitspatrick": 2.0,
           "diameter_1": 12.0, "diameter_2": 20.0, "itch": "True", "grew": "UNK",
           "hurt": "False", "changed": float("nan"), "bleed": True, "elevation": "False"}
    form = md.from_pad_row(row)
    assert form["age"] == 69 and form["region"] == "Face"
    assert form["symptoms"] == {"itch": md.YES, "grew": md.UNKNOWN, "hurt": md.NO,
                                "changed": md.UNKNOWN, "bleed": md.YES, "elevation": md.NO}
    assert form["sex"] == "Male" and form["fitzpatrick"] == "II"
    assert form["diameter_mm"] == 20.0


def test_pad_row_with_missing_fields_is_still_valid():
    form = md.from_pad_row({"age": 8, "region": "ARM", "gender": float("nan"),
                            "fitspatrick": float("nan")})
    assert md.validate(form) == []
    assert form["sex"] == md.UNKNOWN


def test_demo_samples_prefill_a_valid_form(sample_index):
    for record in sample_index:
        assert md.validate(md.from_sample(record)) == []


# -- iteration 2: "unknown" answers ---------------------------------------------

def fill_for_tests():
    """Plausible training averages: age 60, Face most common, symptom rates."""
    fill = {f"region={r}": 0.0 for r in md.REGIONS}
    fill.update({"region=Face": 0.6, "region=Arm": 0.4, "age_scaled": 0.6})
    fill.update({"itch=yes": 0.5, "grew=yes": 0.25, "hurt=yes": 0.1, "changed=yes": 0.2,
                 "bleed=yes": 0.3, "elevation=yes": 0.6})
    return fill


FILL = fill_for_tests()


def test_filled_encoding_drops_every_unknown_input():
    assert len(md.FILLED_FEATURE_NAMES) == md.N_FEATURES - 8 == 21
    assert not [n for n in md.FILLED_FEATURE_NAMES if "unknown" in n]


def test_unknown_answers_become_training_averages_and_known_answers_stay():
    form = filled_form()                         # age 70, Face, grew Yes, bleed No, rest unknown
    out = dict(zip(md.FILLED_FEATURE_NAMES, md.fill_unknown(md.encode(form)[0], FILL),
                   strict=True))
    assert out["age_scaled"] == pytest.approx(0.7) and out["region=Face"] == 1.0
    assert out["grew=yes"] == 1.0 and out["bleed=yes"] == 0.0
    assert out["itch=yes"] == FILL["itch=yes"] and out["elevation=yes"] == FILL["elevation=yes"]


def test_a_blank_form_reads_as_an_average_patient():
    """The point of the fill: a skipped question carries no signal of its own.
    In particular a skipped age is no longer read as age 0."""
    blank = dict(zip(md.FILLED_FEATURE_NAMES,
                     md.fill_unknown(md.encode(md.empty_form())[0], FILL), strict=True))
    assert blank == pytest.approx({n: FILL[n] for n in md.FILLED_FEATURE_NAMES})
    assert blank["age_scaled"] == pytest.approx(0.6)


def test_fill_works_on_a_matrix_and_matches_row_by_row():
    rows = np.stack([md.encode(filled_form())[0], md.encode(md.empty_form())[0]])
    m = md.fill_unknown(rows, FILL)
    assert m.shape == (2, 21)
    np.testing.assert_array_equal(m[1], md.fill_unknown(rows[1], FILL))


def test_fill_values_ignore_unanswered_rows():
    yes, no, unk = (filled_form(age=a, symptoms={**md.empty_form()["symptoms"], "grew": g})
                    for a, g in ((40, md.YES), (80, md.NO), (None, md.UNKNOWN)))
    rows = np.stack([md.encode(f)[0] for f in (yes, no, unk, unk, unk)])
    fill = md.fill_values(rows)
    assert fill["grew=yes"] == 0.5               # 1 yes of 2 answered; unknowns not counted
    assert fill["age_scaled"] == pytest.approx(0.6)   # mean of 40 and 80, blanks not counted
    assert fill["region=Face"] == 1.0
    assert fill["itch=yes"] == 0.0               # never answered -> 0, not NaN
    md.check_fill(fill)


@pytest.mark.parametrize("bad", [{**FILL, "grew=yes": 1.5}, {**FILL, "age_scaled": -0.1},
                                 {k: v for k, v in FILL.items() if k != "hurt=yes"}])
def test_bad_fill_values_are_rejected(bad):
    with pytest.raises(ValueError):
        md.fill_unknown(md.encode(md.empty_form())[0], bad)


def test_fill_rejects_a_vector_of_the_wrong_length():
    with pytest.raises(ValueError):
        md.fill_unknown(np.zeros(21), FILL)
