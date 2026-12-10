"""Referral rules. The system never diagnoses; it only decides how strongly to
recommend a dermatologist visit. Rules are recall-first for SCC."""
from typing import Dict

CANCER = {"SCC", "BCC", "MEL"}
PRECURSOR = "ACK"         # actinic keratosis can turn into SCC, so it is always referred
SCC_THRESHOLD = 0.20      # tuned on CV for SCC recall (see report section 6)
CANCER_THRESHOLD = 0.40
CONF_GATE = 0.50


def decide(probs: Dict[str, float], quality_overall: str) -> dict:
    """Map class probabilities and the quality verdict to RETAKE, HIGH, UNCERTAIN or LOW with reasons.

    Order matters: a failed photo is never scored, any SCC/cancer/precursor signal wins over low confidence,
    and only a confident, good-quality, low-risk photo is rated LOW.
    """
    if quality_overall == "FAIL":
        return {"level": "RETAKE", "message": "Photo not usable. Please retake it.", "reasons": ["quality gate failed"]}
    top = max(probs, key=probs.get)
    p_cancer = sum(probs[c] for c in CANCER)
    reasons = []
    if probs["SCC"] >= SCC_THRESHOLD:
        reasons.append(f"SCC probability {probs['SCC']:.0%} is above the {SCC_THRESHOLD:.0%} referral threshold")
    if p_cancer >= CANCER_THRESHOLD:
        reasons.append(f"combined cancer probability {p_cancer:.0%}")
    if top == PRECURSOR:
        reasons.append("looks like actinic keratosis, an SCC precursor that a doctor should examine")
    if reasons:
        return {"level": "HIGH", "message": "Please see a dermatologist soon. A doctor will decide if a biopsy is needed.", "reasons": reasons}
    if probs[top] < CONF_GATE or quality_overall == "WARN":
        return {"level": "UNCERTAIN", "message": "The system is not confident. Please get the lesion checked by a doctor.",
                "reasons": [f"top probability {probs[top]:.0%} below {CONF_GATE:.0%}" if probs[top] < CONF_GATE else "photo quality only borderline"]}
    return {"level": "LOW", "message": "No high-risk pattern found. Keep watching the lesion and see a doctor if it changes, bleeds or grows.",
            "reasons": [f"most likely {top} ({probs[top]:.0%})"]}
