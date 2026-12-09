from app import referral

BASE = {"ACK": 0.05, "BCC": 0.05, "MEL": 0.02, "NEV": 0.8, "SCC": 0.03, "SEK": 0.05}


def p(**kw):
    d = dict(BASE); d.update(kw); return d


def test_failed_quality_means_retake():
    assert referral.decide(BASE, "FAIL")["level"] == "RETAKE"


def test_confident_benign_is_low():
    assert referral.decide(BASE, "PASS")["level"] == "LOW"


def test_scc_above_threshold_is_high_even_if_not_top():
    assert referral.decide(p(SCC=0.25, NEV=0.55), "PASS")["level"] == "HIGH"


def test_ack_top_is_always_referred():
    assert referral.decide(p(ACK=0.7, NEV=0.15), "PASS")["level"] == "HIGH"


def test_low_confidence_is_uncertain():
    probs = {"ACK": 0.1, "BCC": 0.1, "MEL": 0.05, "NEV": 0.35, "SCC": 0.1, "SEK": 0.3}
    assert referral.decide(probs, "PASS")["level"] == "UNCERTAIN"


def test_warn_quality_never_gives_low():
    assert referral.decide(BASE, "WARN")["level"] == "UNCERTAIN"
