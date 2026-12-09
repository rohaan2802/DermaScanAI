"""Referral rules (FR-07): every rule, its boundary, and the safety guarantees."""

import pytest

from dermascan import screening as s

T = 0.25   # SCC alert threshold used in these tests


def probs(**p):
    """Build a 6-class distribution; unspecified classes share what is left."""
    classes = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
    rest = [c for c in classes if c not in p]
    left = max(1.0 - sum(p.values()), 0.0)
    out = {c: p.get(c, left / len(rest) if rest else 0.0) for c in classes}
    total = sum(out.values())
    return {c: v / total for c, v in out.items()}


def test_rule1_scc_alert_fires_at_threshold():
    d = s.decide(probs(SCC=T, ACK=0.70), T)
    assert (d.level, d.rule) == (s.HIGH, 1)


def test_rule1_scc_alert_overrides_a_confident_ak():
    """The exact POC failure: SCC that looks like AK must not be called AK."""
    d = s.decide(probs(ACK=0.72, SCC=0.26), T)
    assert d.level == s.HIGH and "squamous" in d.headline.lower()


def test_just_below_threshold_ak_is_still_referred():
    d = s.decide(probs(ACK=0.75, SCC=T - 0.01), T)
    assert (d.level, d.rule) == (s.REVIEW, 4)


@pytest.mark.parametrize("cancer", ["BCC", "MEL"])
def test_rule2_other_cancers_are_high(cancer):
    d = s.decide(probs(**{cancer: 0.55, "SCC": 0.01}), T)
    assert (d.level, d.rule) == (s.HIGH, 2)


def test_rule3_cancer_spread_across_classes_is_high():
    d = s.decide(probs(NEV=0.45, BCC=0.2, MEL=0.2, SCC=0.1, ACK=0.05, SEK=0.0), T)
    assert (d.level, d.rule) == (s.HIGH, 3)


def test_rule5_unsure_benign_is_reviewed():
    d = s.decide(probs(NEV=0.45, SEK=0.40, SCC=0.02, BCC=0.02, MEL=0.01, ACK=0.10), T)
    assert (d.level, d.rule) == (s.REVIEW, 5)


def test_rule6_confident_benign_with_cancer_risk_is_reviewed():
    d = s.decide(probs(NEV=0.70, BCC=0.12, MEL=0.08, SCC=0.02, ACK=0.04, SEK=0.04), T)
    assert (d.level, d.rule) == (s.REVIEW, 6)


def test_rule7_confident_benign_is_low():
    d = s.decide(probs(NEV=0.92, SCC=0.01, BCC=0.01, MEL=0.01, ACK=0.02, SEK=0.03), T)
    assert (d.level, d.rule) == (s.LOW, 7)


@pytest.mark.parametrize("seed", range(200))
def test_never_low_risk_when_scc_alert_fires(seed):
    """Safety property: across random outputs, an SCC alert is never 'Low risk'."""
    import numpy as np
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.ones(6) * 0.5)
    pr = dict(zip(["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"], p, strict=True))
    d = s.decide(pr, T)
    if pr["SCC"] >= T:
        assert d.level == s.HIGH
    if d.level == s.LOW:
        assert pr["BCC"] + pr["MEL"] + pr["SCC"] < s.RECALL_FIRST
        assert max(pr, key=pr.get) in ("NEV", "SEK")


def test_every_decision_explains_itself():
    d = s.decide(probs(SCC=0.6), T)
    assert d.reasons and d.advice
    assert "not a diagnosis" in s.ADVICE[s.HIGH]


@pytest.mark.parametrize("bad,thr", [({}, T), ({"SCC": 0.5}, T), (probs(SCC=0.5), 0.0),
                                     (probs(SCC=0.5), 1.0)])
def test_invalid_inputs_raise(bad, thr):
    with pytest.raises(ValueError):
        s.decide(bad, thr)
