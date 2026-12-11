from datetime import date

import pytest

from screening_agent.experience import total_experience_months


def test_overlapping_periods_count_once():
    periods = [("2020-01", "2020-12"), ("2020-07", "2021-06")]
    assert total_experience_months(periods) == 18


def test_present_uses_today():
    assert total_experience_months([("2025-01", "present")], today=date(2025, 12, 1)) == 12


def test_rejects_inverted_period():
    with pytest.raises(ValueError):
        total_experience_months([("2022-05", "2021-01")])
