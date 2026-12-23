"""Turn free text into real calendar dates."""

import re
from datetime import datetime

from . import vlm
from .config import MAX_YEAR, MIN_PHOTO_YEAR


# Fuzzy date patterns — map vague decade/era language to YYYY:MM:DD.
# Word boundaries (\b) prevent matches inside larger tokens like "Photo_2024sample".
FUZZY_DATE_PATTERNS = [
    (r'\bearly\s+(\d{4})s\b',  lambda m: f"{m.group(1)}:01:01 12:00:00"),
    (r'\bmid[- ](\d{4})s\b',   lambda m: f"{str(int(m.group(1))+5)}:01:01 12:00:00"),
    (r'\blate\s+(\d{4})s\b',   lambda m: f"{str(int(m.group(1))+7)}:01:01 12:00:00"),
    (r'\bcirca\s+(\d{4})\b',   lambda m: f"{m.group(1)}:01:01 12:00:00"),
    (r'\bc\.\s*(\d{4})\b',     lambda m: f"{m.group(1)}:01:01 12:00:00"),
    (r'\b(\d{4})s\b',          lambda m: f"{m.group(1)}:01:01 12:00:00"),
]
_MONTHS = {
    name: number for number, names in enumerate((
        ("january", "jan"), ("february", "feb"), ("march", "mar"), ("april", "apr"),
        ("may",), ("june", "jun"), ("july", "jul"), ("august", "aug"),
        ("september", "sept", "sep"), ("october", "oct"), ("november", "nov"),
        ("december", "dec"),
    ), 1) for name in names
}
_MONTH_RE = "|".join(sorted(_MONTHS, key=len, reverse=True))


def _plausible_year(year):
    """Return ``True`` if a photo could have been taken in *year*."""
    return MIN_PHOTO_YEAR <= int(year) <= min(MAX_YEAR, datetime.now().year)


def _exif_date(year, month=1, day=1):
    """Return an EXIF date string, or ``None`` if the date cannot exist."""
    if not _plausible_year(year):
        return None
    try:
        d = datetime(int(year), int(month), int(day))
    except ValueError:
        return None
    return f"{d.year:04d}:{d.month:02d}:{d.day:02d} 12:00:00"


def _parse_calendar_date(text):
    """Parse a date that names at least a year and a month.

    Returns ``(date_str, is_exact)``.  *is_exact* is ``False`` when only the
    month, or only the year, could be trusted.
    """
    # 1975:06:14, 1975-6-14 — with impossible parts dropped, not invented.
    m = re.search(r'(?<!\d)(\d{4})([:/.-])(\d{1,2})\2(\d{1,2})(?!\d)', text)
    if m:
        year, _, month, day = m.groups()
        exact = _exif_date(year, month, day)
        return exact or _exif_date(year, month) or _exif_date(year), bool(exact)

    # 06/14/1975 or 14.6.1975 — if day and month could be swapped, keep the year.
    m = re.search(r'(?<!\d)(\d{1,2})([:/.-])(\d{1,2})\2(\d{4})(?!\d)', text)
    if m:
        a, _, b, year = m.groups()
        options = {d for d in (_exif_date(year, a, b), _exif_date(year, b, a)) if d}
        if len(options) == 1:
            return options.pop(), True
        return _exif_date(year), False

    # 14 June 1975 — tried first, or the day would be lost to "June 1975".
    m = re.search(rf'\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH_RE})\b\.?,?\s*(\d{{4}})\b', text, re.I)
    if m:
        day, name, year = m.groups()
    else:
        # June 14, 1975 / Jun 1975
        m = re.search(rf'\b({_MONTH_RE})\b\.?(?:\s+(\d{{1,2}})(?:st|nd|rd|th)?\b)?,?\s*(\d{{4}})\b', text, re.I)
        if m:
            name, day, year = m.groups()
    if m:
        month = _MONTHS[name.lower()]
        exact = _exif_date(year, month, day) if day else None
        return exact or _exif_date(year, month), bool(exact)

    # 1975:06 or 6/1975.  "1992-93" is a range, so month 93 falls through.
    m = re.search(r'(?<!\d)(\d{4})[:/.-](\d{1,2})(?!\d)', text)
    if m and _exif_date(m.group(1), m.group(2)):
        return _exif_date(m.group(1), m.group(2)), False
    m = re.search(r'(?<![\d:/.-])(\d{1,2})[:/.-](\d{4})(?!\d)', text)
    if m and _exif_date(m.group(2), m.group(1)):
        return _exif_date(m.group(2), m.group(1)), False

    return None, False


def parse_fuzzy_date(text, use_model=True):
    """Extract a normalised EXIF date string from vague or ambiguous text.

    Parameters
    ----------
    text : str or None
        Raw date string from a VLM response or handwritten note.
    use_model : bool, optional
        Allow the VLM to interpret text that contains digits but matches no
        known pattern.  Turn this off for text that may not be a date at all.

    Returns
    -------
    date_str : str or None
        EXIF-format date ``"YYYY:MM:DD HH:MM:SS"`` on success, else ``None``.
        Always a real calendar date in a plausible year.
    raw_text : str or None
        The original text when it was vaguer than *date_str* suggests, so
        callers can store it for reference.  ``None`` for an exact date or a
        bare year.

    Notes
    -----
    Resolution order: calendar dates with a month, fuzzy patterns from
    :data:`FUZZY_DATE_PATTERNS`, a bare four-digit year, then the VLM.
    Text without any digit ("none", "unknown") never reaches the VLM, which
    would otherwise be pushed into inventing a year.
    """
    if not text or not re.search(r'\d', text):
        return None, None

    date_str, is_exact = _parse_calendar_date(text)
    if date_str:
        return date_str, None if is_exact else text.strip()

    # Check these before the bare year so that "circa 1985" keeps its raw text.
    for pattern, formatter in FUZZY_DATE_PATTERNS:
        m = re.search(pattern, text, re.IGNORECASE)
        if m and _plausible_year(formatter(m)[:4]):
            return formatter(m), text.strip()

    for year in re.findall(r'\b(\d{4})\b', text):
        if _plausible_year(year):
            return _exif_date(year), None

    normalized = normalize_date_with_model(text) if use_model else None
    if normalized and _plausible_year(normalized[:4]):
        return normalized, text.strip()

    return None, None


def normalize_date_with_model(raw_text):
    """Ask the VLM to extract a single year from an ambiguous date string."""
    try:
        year_str = vlm.chat(
            f"Extract the most likely single year from this date string: '{raw_text}'. "
            "Reply with ONLY a 4-digit year, nothing else. "
            "If it's a range like '1992-93' or '1992-1993', return the start year. "
            "If it does not contain a year, reply 'none'.",
            max_tokens=10,
        )
        m = re.search(r'\b(\d{4})\b', year_str)
        if m:
            return f"{m.group(1)}:01:01 12:00:00"
    except vlm.ModelError:
        pass
    return None


def parse_time_of_day(text):
    """Convert a natural-language time string to a 24-hour integer hour."""
    if not text:
        return None
    text = text.lower().strip()

    m = re.search(r'(\d{1,2})(?::(\d{2}))?\s*(am|pm)', text)
    if m:
        hour = int(m.group(1))
        ampm = m.group(3)
        # Reject hours outside the valid 12-hour clock range (1–12).
        # Silently clamping an impossible value like "13pm" to 23 would write
        # wrong EXIF data; returning None is safer and keeps the field unset.
        if not (1 <= hour <= 12):
            return None
        if ampm == 'pm' and hour != 12:
            hour += 12
        elif ampm == 'am' and hour == 12:
            hour = 0
        return hour  # guaranteed 0–23; no clamp needed after range check above

    m = re.search(r'\b(\d{1,2}):(\d{2})\b', text)
    if m:
        return min(int(m.group(1)), 23)

    if any(w in text for w in ['dawn', 'sunrise', 'early morning']):
        return 6
    if any(w in text for w in ['late afternoon', 'golden hour']):
        return 17
    if 'afternoon' in text:
        return 14
    if any(w in text for w in ['sunset', 'dusk', 'evening']):
        return 19
    if any(w in text for w in ['midday', 'noon', 'lunch']):
        return 12
    if 'morning' in text:
        return 9
    if 'night' in text:
        return 21
    return None
