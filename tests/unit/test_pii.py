import pytest

from ragmed.safety.pii import scrub_pii


@pytest.mark.parametrize("text,kind,raw", [
    ("my ssn is 123-45-6789 ok", "ssn", "123-45-6789"),
    ("call me on (555) 123-4567 please", "phone", "123-4567"),
    ("call 555-123-4567", "phone", "555-123-4567"),
    ("email jane.doe@example.com now", "email", "jane.doe@example.com"),
    ("MRN: 00123456 is mine", "mrn", "00123456"),
    ("my date of birth is 04/12/1980", "dob", "04/12/1980"),
])
def test_pii_masked_and_kind_reported(text, kind, raw):
    out, kinds = scrub_pii(text)
    assert raw not in out and kind in kinds and "[REDACTED" in out


def test_clean_text_unchanged():
    text = "What are the documented side effects of warfarin 5 mg and CYP2C9 TEST-WARF-PI-002?"
    out, kinds = scrub_pii(text)
    assert out == text and kinds == []
