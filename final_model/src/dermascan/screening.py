"""Referral rules: turn class probabilities into the advice the user sees (FR-07).

This is where "no false reassurance" lives. Rules are checked in order and
the first that applies wins. They are written out in one place so they can be
read, questioned and changed in front of a panel.

  1. SCC alert       P(SCC) >= the model's tuned threshold        -> HIGH
                     The threshold is tuned on cross-validation so that at
                     least 90% of SCCs trigger it (training/train.py), and is
                     stored inside the model file.
  2. Other cancer    top class is BCC or melanoma                  -> HIGH
  3. Cancer overall  P(SCC) + P(BCC) + P(MEL) >= 0.50              -> HIGH
  4. Precursor       top class is actinic keratosis                -> REVIEW
                     AK can become SCC and is treated anyway, so it is never
                     called low risk.
  5. Unsure          top-class probability < 0.60                  -> REVIEW
  6. Recall-first    any cancer probability >= 0.20                -> REVIEW
  7. Otherwise                                                     -> LOW

Changed since the proposal POC: the stand-in model had no SCC class, so every
AK-like result had to be escalated to HIGH (rule "SCC spectrum"). With SCC as
its own class, SCC gets its own alert (rule 1) and AK is a referral (rule 4).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from dermascan.model import CANCER, CLASS_INFO

LOW = "Low risk"
REVIEW = "Needs review"
HIGH = "High risk"
LEVELS = (LOW, REVIEW, HIGH)

CANCER_OVERALL = 0.50
CONF_GATE = 0.60
RECALL_FIRST = 0.20

ADVICE = {
    LOW: "No warning signs found. Keep an eye on it: photograph it again in a "
         "month, and see a doctor if it grows, bleeds, itches or changes.",
    REVIEW: "Please have this checked by a doctor or dermatologist. It is not "
            "urgent, but the system cannot rule out a problem.",
    HIGH: "Please see a dermatologist soon. This is a screening result, not a "
          "diagnosis - only a clinician can confirm what this lesion is.",
}


@dataclass
class Decision:
    level: str
    headline: str
    advice: str
    top_class: str
    confidence: float
    scc: float
    cancer: float
    rule: int
    reasons: list = field(default_factory=list)


def decide(probs: dict, scc_threshold: float) -> Decision:
    """Apply the rules to {class code: probability} from model.HeadModel.predict()."""
    if not probs or abs(sum(probs.values()) - 1.0) > 1e-3:
        raise ValueError("probabilities must be non-empty and sum to 1")
    if not 0.0 < scc_threshold < 1.0:
        raise ValueError("scc_threshold must be between 0 and 1")

    top = max(probs, key=probs.get)
    conf = probs[top]
    scc = probs.get("SCC", 0.0)
    cancer = sum(probs.get(c, 0.0) for c in CANCER)
    top_name = CLASS_INFO.get(top, {}).get("name", top)
    reasons = [f"Most likely: {top_name} ({conf:.0%})",
               f"SCC probability {scc:.0%} (alert threshold {scc_threshold:.0%})",
               f"All cancers combined {cancer:.0%}"]

    def made(level, headline, rule, why):
        return Decision(level=level, headline=headline, advice=ADVICE[level],
                        top_class=top, confidence=conf, scc=scc, cancer=cancer,
                        rule=rule, reasons=reasons + [why])

    if scc >= scc_threshold:
        return made(HIGH, "Possible squamous cell carcinoma", 1,
                    "SCC probability reached the alert threshold, which is set so "
                    "that at least 90% of SCCs in validation triggered it.")
    if top in ("BCC", "MEL"):
        return made(HIGH, f"Possible {top_name.lower()}", 2,
                    "The most likely class is a skin cancer.")
    if cancer >= CANCER_OVERALL:
        return made(HIGH, "Possible skin cancer", 3,
                    f"Cancer classes together reach {cancer:.0%} "
                    f"(threshold {CANCER_OVERALL:.0%}).")
    if top == "ACK":
        return made(REVIEW, "Possible actinic keratosis (pre-cancerous)", 4,
                    "Actinic keratosis can develop into SCC, so it is always "
                    "referred, never called low risk.")
    if conf < CONF_GATE:
        return made(REVIEW, "The model is not confident", 5,
                    f"Top-class probability is below the {CONF_GATE:.0%} gate.")
    if cancer >= RECALL_FIRST:
        return made(REVIEW, "Benign-looking, but cancer not ruled out", 6,
                    f"Cancer probability is at or above {RECALL_FIRST:.0%}; a false "
                    "alarm is safer than a missed cancer.")
    return made(LOW, "No warning signs found", 7,
                "Benign class, confident prediction, low cancer probability.")
