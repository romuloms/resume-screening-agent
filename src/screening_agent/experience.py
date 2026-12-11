"""Deterministic date arithmetic. LLMs are unreliable at adding up months across
overlapping jobs, so the agent calls this instead of doing the math itself."""

from datetime import date

PRESENT = {"present", "current", "now", "today"}


def _parse_month(value: str, today: date) -> tuple[int, int]:
    value = value.strip().lower()
    if value in PRESENT:
        return today.year, today.month
    year, _, month = value.partition("-")
    return int(year), int(month or 1)


def total_experience_months(periods: list[tuple[str, str]], today: date | None = None) -> int:
    """Total months covered by the periods, counting overlapping months only once.

    Each period is (start, end) as "YYYY-MM"; end may be "present". Both ends are inclusive.
    """
    today = today or date.today()
    months: set[int] = set()
    for start, end in periods:
        sy, sm = _parse_month(start, today)
        ey, em = _parse_month(end, today)
        first, last = sy * 12 + sm - 1, ey * 12 + em - 1
        if last < first:
            raise ValueError(f"Period ends before it starts: {start} -> {end}")
        months.update(range(first, last + 1))
    return len(months)
