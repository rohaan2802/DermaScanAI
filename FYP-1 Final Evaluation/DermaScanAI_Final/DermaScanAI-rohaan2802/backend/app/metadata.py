"""Patient/lesion details. Same encoding as the training code (experiments/common.py:meta_matrix)."""
from typing import Optional
from pydantic import BaseModel, Field

REGIONS = ["FACE", "FOREARM", "CHEST", "NOSE", "BACK", "ARM", "HAND", "NECK", "THIGH", "LIP",
           "EAR", "SCALP", "ABDOMEN", "FOOT"]


class PatientInfo(BaseModel):
    age: Optional[int] = Field(None, ge=0, le=120)
    gender: Optional[str] = Field(None, pattern="^(MALE|FEMALE)$")
    region: Optional[str] = None
    fitzpatrick: Optional[int] = Field(None, ge=1, le=6)
    diameter_1: Optional[float] = Field(None, ge=0, le=100)
    diameter_2: Optional[float] = Field(None, ge=0, le=100)
    itch: Optional[bool] = None
    grew: Optional[bool] = None
    hurt: Optional[bool] = None
    changed: Optional[bool] = None
    bleed: Optional[bool] = None
    elevation: Optional[bool] = None
    skin_cancer_history: Optional[bool] = None
    smoke: Optional[bool] = None
    pesticide: Optional[bool] = None

    def missing_fields(self):
        return [k for k, v in self.model_dump().items() if v is None]

    def risk_flags(self):
        """Plain-language flags shown in the report (not used by the image model)."""
        f = []
        if self.age is not None and self.age >= 60:
            f.append("age 60+")
        if self.bleed:
            f.append("lesion bleeds")
        if self.grew:
            f.append("lesion has grown")
        if self.region in ("FACE", "NOSE", "LIP", "EAR", "SCALP", "NECK", "FOREARM", "HAND"):
            f.append("sun-exposed site")
        if self.skin_cancer_history:
            f.append("previous skin cancer")
        return f
