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
