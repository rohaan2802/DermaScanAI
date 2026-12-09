import pytest
from pydantic import ValidationError
from app.metadata import PatientInfo


def test_missing_fields_listed():
    assert "age" in PatientInfo().missing_fields()


def test_invalid_age_rejected():
    with pytest.raises(ValidationError):
        PatientInfo(age=200)


def test_flags():
    f = PatientInfo(age=70, bleed=True, region="FACE").risk_flags()
    assert "age 60+" in f and "lesion bleeds" in f and "sun-exposed site" in f
