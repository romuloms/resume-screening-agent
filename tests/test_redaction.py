import pytest

from screening_agent.redaction import redact_contact_info


def test_removes_email_phone_and_profile_urls(sample_resume):
    text, count = redact_contact_info(sample_resume)
    assert "jane.doe@example.com" not in text
    assert "555" not in text
    assert "linkedin.com/in/janedoe" not in text
    assert count == 3


def test_keeps_dates_and_numbers_that_are_not_phones():
    text, count = redact_contact_info("Cut latency from 2021-03 to 2022-01 by 40% for 500 users.")
    assert count == 0
    assert "2021-03" in text


@pytest.mark.parametrize(
    "dates",
    [
        "2019-2023",
        "2019 - 2023",
        "01/2019 - 03/2023",
        "01.2019 - 03.2023",
        "2019-01 - 2023-03",
        "2019-01-15",
        "15/01/2019 - 20/03/2023",
    ],
)
def test_keeps_date_ranges(dates):
    line = f"Data Analyst, Acme ({dates})"
    assert redact_contact_info(line) == (line, 0)


@pytest.mark.parametrize(
    "phone",
    [
        "(11) 98765-4321",
        "+55 11 98765-4321",
        "11 3221-4567",
        "3221-4567",
        "2019-4567",
        "555-010-2023",
    ],
)
def test_still_removes_phones(phone):
    text, count = redact_contact_info(f"Phone: {phone}")
    assert "[PHONE]" in text
    assert not any(c.isdigit() for c in text)
    assert count == 1
