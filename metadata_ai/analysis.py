"""Work out what one photo shows and when it was taken."""

import logging
import os
import re
from dataclasses import dataclass
from typing import Optional

from iptcinfo3 import IPTCInfo

from . import dates, geo, images, ui, vlm
from .config import RAW_EXTENSIONS
from .ui import console, esc

# iptcinfo3 can be very noisy.
logging.getLogger('iptcinfo').setLevel(logging.ERROR)


# Folder name patterns that carry no useful context for the VLM.
_FOLDER_NOISE_PATTERNS = [
    r'^new\s*folder',
    r'^scans?(\s|_|-)*batch',
    r'^untitled',
    r'^folder\s*\d+$',
    r'^img\s*\d*$',
    r'^batch\s*\d*$',
    r'^temp(orary)?$',
    r'^export(ed)?$',
    r'^unsorted$',
]

# Time-of-day words filtered out of VLM keyword lists — already captured in
# the dedicated TIME field, no need to duplicate them as tags.
TIME_WORDS = {
    "morning", "midday", "noon", "afternoon", "evening",
    "night", "dawn", "dusk", "sunrise", "sunset", "golden hour",
}

# Era/age words that are meaningless noise for a collection that is entirely
# composed of old photos.  The VLM correctly observes that a photo looks
# vintage — but tagging every image "vintage" or "retro" adds zero search
# value and pollutes the keyword cloud.  Strip them in post-processing AND
# instruct the VLM not to generate them in the first place.
KEYWORD_NOISE = {
    "vintage", "retro", "old", "old photo", "old photograph",
    "antique", "aged", "classic", "nostalgic", "nostalgia",
    "historical", "historic", "history", "old-fashioned", "old fashioned",
    "film", "film photo", "analog", "analogue", "grainy", "grain",
    "faded", "sepia", "black and white", "black & white", "monochrome",
    "photo", "photograph", "photography", "image", "picture",
    "scan", "scanned", "digitized", "digitised",
    "person", "people", "human", "man", "woman", "individual",
    "unknown", "unidentified",
}

# Location hedge phrases — indicate the VLM is guessing rather than identifying.
_LOCATION_HEDGE_PHRASES = (
    "no identifiable", "no clear", "cannot identify", "unable to",
    "no location", "no specific", "there are no", "i cannot", "i can't",
    "unsorted", "folder", "unknown", "region", "likely",
)


def get_iptc_metadata(path):
    """Extract existing IPTC keywords from an image file."""
    try:
        info = IPTCInfo(path, force=True)
        return [k.decode('utf-8') for k in info['keywords']] if info['keywords'] else []
    except Exception:
        return []


def is_meaningful_folder_name(name):
    """Return ``True`` if the folder name carries useful context for the VLM."""
    if not name or len(name) < 2:
        return False
    lower = name.lower().strip()
    for pattern in _FOLDER_NOISE_PATTERNS:
        if re.search(pattern, lower):
            return False

    if re.search(r'\b(18|19|20)\d{2}\b', name):
        return True

    if re.search(r'\b\d{1,2}[-/]\d{1,2}([-/]\d{2,4})?\b', name):
        return True

    if re.search(
        r'\b(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec|'
        r'january|february|march|april|june|july|august|september|'
        r'october|november|december)[\s.,-]+\d{2,4}\b',
        lower,
    ):
        return True

    words = [w for w in re.findall(r'[A-Za-z]+', name) if len(w) >= 3]
    return len(words) >= 2


@dataclass
class PhotoAnalysis:
    """Collects everything extracted about one photo before the write step.

    Attributes
    ----------
    found_date : str or None
        EXIF-format date ``"YYYY:MM:DD HH:MM:SS"``, or ``None``.
    raw_date_text : str or None
        Original fuzzy string (e.g. ``"1970s"``) kept for sidecar reference.
    confidence : int
        Date confidence on a 1-10 scale.  Defaults to 10 (certainty level
        of back-of-photo or IPTC dates); reduced to the VLM's self-reported
        score when step 3 is the source.
    comment : str or None
        Handwritten or printed text found on the back of the photo.
    scene : str or None
        One-sentence VLM scene description.
    setting : str or None
        ``"indoor"`` or ``"outdoor"``.
    flash : str or None
        ``"yes"`` or ``"no"``.
    tags : str or None
        Comma-separated keyword string.
    gps : tuple or None
        ``(latitude, longitude)`` decimal degrees, or ``None``.
    time_hour : int or None
        Hour of day (0-23) parsed from the VLM's time estimate, or ``None``.

    Notes
    -----
    Each field is independently optional.  A photo with a clear date from
    the back but no VLM description still yields a valid ``PhotoAnalysis``
    with most fields as ``None``.
    """

    found_date:    Optional[str]   = None
    raw_date_text: Optional[str]   = None
    confidence:    int             = 10
    comment:       Optional[str]   = None
    scene:         Optional[str]   = None
    setting:       Optional[str]   = None
    flash:         Optional[str]   = None
    tags:          Optional[str]   = None
    gps:           Optional[tuple] = None
    time_hour:     Optional[int]   = None


def try_back_of_photo(folder, files, i, processed_files, describe):
    """Phase 1: Check whether ``files[i+1]`` is the back side of ``files[i]``.

    Parameters
    ----------
    folder : str
        Absolute path to the folder containing *files*.
    files : list of str
        Sorted filename list for the current folder.
    i : int
        Index of the current (front) photo in *files*.
    processed_files : set of str
        Mutable set of filenames already consumed.  The next file is added
        here when confirmed as a back.
    describe : callable
        Returns the :func:`ask_description` fields for a path.  The answer
        is remembered, so the check costs nothing extra when the next file
        turns out to be a photo: its description is already done.

    Returns
    -------
    found_date : str or None
        EXIF-format date extracted from the back, or ``None``.
    raw_date_text : str or None
        Original fuzzy date string, or ``None``.
    comment : str or None
        Handwritten comment text found on the back, or ``None``.

    Notes
    -----
    Raw files are never scans of a photo's back, so they are not checked.
    Tesseract OCR is used as a fallback when the VLM returns no date.
    """
    console.print(f"   [dim]1) Back-of-photo check…[/dim]")
    if i + 1 >= len(files):
        console.print(f"      [dim]No next image to check.[/dim]")
        return None, None, None

    next_file = files[i + 1]
    next_path = os.path.join(folder, next_file)

    if next_file.lower().endswith(RAW_EXTENSIONS + ('.dng',)):
        console.print(f"      [dim]Next image is a camera file, not a back.[/dim]")
        return None, None, None

    back = describe(next_path)
    if back["is_back"].lower() != "yes":
        console.print(f"      [dim]No back detected.[/dim]")
        return None, None, None

    console.print(f"      [green]Back confirmed:[/green] {esc(next_file)}")
    processed_files.add(next_file)

    raw_date_str = back["back_date"]

    ocr_context = images.run_tesseract(next_path)
    if ocr_context and not raw_date_str:
        console.print(f"      [dim]Tesseract OCR found text — re-checking for date…[/dim]")
        ocr_prompt   = (
            f"This is the back of a photo. OCR extracted: {ocr_context}\n"
            "Extract any date from this text in YYYY:MM:DD format, or 'circa 1950s', etc. "
            "If no date, return 'none'."
        )
        raw_date_str = ui.run_interruptible(vlm.ask_vlm, next_path, ocr_prompt).strip()

    found_date, raw_date_text = dates.parse_fuzzy_date(raw_date_str)
    if found_date:
        fuzzy_note = f" [dim](fuzzy: {esc(raw_date_text)})[/dim]" if raw_date_text else ""
        console.print(f"      [dim]Date from back:[/dim] [bold]{found_date}[/bold]{fuzzy_note}")
    else:
        console.print(f"      [dim]No date on back — falling through to VLM guess.[/dim]")

    comment_out = back["back_text"] or None
    if comment_out:
        console.print(f"      [dim]Comment:[/dim] {esc(comment_out)}")
    else:
        console.print(f"      [dim]No comment on back.[/dim]")

    return found_date, raw_date_text, comment_out


def _try_iptc_date(path):
    """Phase 2: Scan existing IPTC keywords for a parseable date."""
    console.print(f"   [dim]2) IPTC keyword check…[/dim]")
    iptc_keywords = get_iptc_metadata(path)
    if not iptc_keywords:
        console.print(f"      [dim]No IPTC keywords found.[/dim]")
        return None, None

    for keyword in iptc_keywords:
        if not re.search(r'\d', keyword):
            continue
        found_date, raw_date_text = dates.parse_fuzzy_date(keyword, use_model=False)
        if not found_date:
            continue
        fuzzy_note = f" [dim](fuzzy: {esc(raw_date_text)})[/dim]" if raw_date_text else ""
        console.print(
            f"      [dim]Date from IPTC '[/dim][bold]{esc(keyword)}[/bold][dim]':[/dim] "
            f"[bold]{found_date}[/bold]{fuzzy_note}"
        )
        return found_date, raw_date_text

    console.print(f"      [dim]No date found in IPTC keywords.[/dim]")
    return None, None


def _estimate_date(image_path, folder_hint, cutoff_year, confidence_threshold):
    """Phase 3a: Ask the VLM for a focused date estimate.

    Parameters
    ----------
    image_path : str
        Absolute path to the photo.
    folder_hint : str
        Context sentence about the folder name, or an empty string.
    cutoff_year : int
        Upper year bound communicated to the VLM in the prompt.
    confidence_threshold : int
        Threshold used only to colour-code the confidence display.

    Returns
    -------
    found_date : str or None
        Validated EXIF-format date, or ``None``.
    raw_date_text : str or None
        Original fuzzy string, or ``None``.
    confidence : int
        VLM self-reported confidence (1-10); 0 when no response or no date.

    Notes
    -----
    A separate date-only call (rather than combining date + description into
    one prompt) measurably improves confidence calibration.
    """
    date_prompt = (
        "Analyze the fashion, hairstyles, technology, and setting in this photo to estimate when it was taken. "
        f"{folder_hint}"
        "Estimate the date as specifically as possible — could be YYYY:MM:DD, YYYY:MM, YYYY, "
        "a decade like '1970s', or 'circa 1965'. "
        f"The date must be before {cutoff_year}. "
    )
    console.print(f"      [dim]Dating…[/dim]")
    reply = ui.run_interruptible(vlm.ask_fields, date_prompt, {
        "date":       ("your estimate, or 'unknown'", vlm.TEXT),
        "confidence": ("how sure you are of the date, from 1 to 10", vlm.INTEGER),
    }, image_path, max_tokens=200)
    raw_guess  = reply["date"]
    if not raw_guess:
        console.print(f"      [yellow]⚠ VLM gave no date estimate.[/yellow]")
        return None, None, 0
    confidence = vlm.read_confidence(reply["confidence"], default=5)
    found_date, raw_date_text = dates.parse_fuzzy_date(raw_guess)

    if not found_date:
        console.print(
            f"      [dim]VLM could not determine a date. "
            f"Raw: '[/dim]{esc(raw_guess)}[dim]' ({confidence}/10)[/dim]"
        )
        return None, None, confidence

    fuzzy_note = f" [dim]— fuzzy: {esc(raw_date_text)}[/dim]" if raw_date_text else ""
    conf_color = "green" if confidence >= confidence_threshold else "yellow" if confidence >= 5 else "red"
    console.print(
        f"      [dim]Date:[/dim]       [bold]{found_date}[/bold]  "
        f"[[{conf_color}]{confidence}/10[/{conf_color}]]{fuzzy_note}"
    )
    return found_date, raw_date_text, confidence


# Asked together so that one request per file covers both the back-of-photo
# check and the description.
BACK_FIELDS = {
    "is_back": (
        "'yes' if this image is the BACK (reverse side) of a printed photograph — blank paper, "
        "handwriting, stamps or photo lab printing, with no photographic scene; otherwise 'no'",
        vlm.one_of("yes", "no"),
    ),
    "back_date": (
        "only for a back: the date written on it, as YYYY:MM:DD or for example 'June 1957' "
        "or 'circa 1950s'; otherwise 'none'", vlm.TEXT,
    ),
    "back_text": (
        "only for a back: any other handwritten or printed text, excluding dates, "
        "translated to English; otherwise 'none'", vlm.TEXT,
    ),
}
SCENE_FIELDS = {
    "time": ("time of day, such as 'morning', 'midday', 'afternoon', 'evening' or '3pm'", vlm.TEXT),
    "scene": ("one sentence describing the scene", vlm.TEXT),
    "setting": ("'indoor' or 'outdoor', or 'unknown'", vlm.one_of("indoor", "outdoor", "unknown")),
    "flash": ("'yes' or 'no' — whether flash appears to have fired, or 'unknown'", vlm.one_of("yes", "no", "unknown")),
}
LOCATION_FIELDS = {
    "location": (
        "name a specific city, landmark, or building ONLY if you can identify it "
        "from a visible sign, recognisable landmark, or distinctive architecture — "
        "do NOT guess from general landscape appearance such as mountains or forest; "
        "if uncertain write 'none'", vlm.TEXT,
    ),
    "location_confidence": (
        "1-10, how certain you are of the location: 9-10 unmistakable landmark or sign visible; "
        "6-8 strong architectural or environmental cues; 1-5 mostly guessing", vlm.INTEGER,
    ),
}
KEYWORD_FIELDS = {
    "keywords": (
        "5 descriptive keywords, comma separated — focus on SUBJECTS, ACTIVITIES, and SETTINGS; "
        "do NOT use era/style words like vintage, retro, old, antique, nostalgic, historic, film, "
        "analog, grainy, faded, sepia, or photograph", vlm.TEXT_LIST,
    ),
}


def ask_description(image_path, folder_hint_loc, enable_geo):
    """Ask the VLM whether an image is a photo back, and to describe it.

    Returns the raw reply fields.  ``location`` and ``location_confidence``
    are only requested when *enable_geo* is ``True``.
    """
    fields = {
        **BACK_FIELDS, **SCENE_FIELDS,
        **(LOCATION_FIELDS if enable_geo else {}), **KEYWORD_FIELDS,
    }
    prompt = (
        f"{folder_hint_loc if enable_geo else ''}"
        "Look very carefully at this image. First decide whether it is a photo or the back of one, "
        "then describe it. For a back, answer 'none' or 'unknown' to everything about the scene."
    )
    return vlm.ask_fields(prompt, fields, image_path, max_tokens=800)


def _interpret_description(reply):
    """Phase 3b: Turn the reply fields into clean metadata, and show it.

    Parameters
    ----------
    reply : dict
        Fields returned by :func:`ask_description`.

    Returns
    -------
    dict
        Keys: ``time_hour``, ``raw_time``, ``scene``, ``setting``,
        ``flash``, ``tags``, ``geo_inline``, ``geo_confidence``.
    """
    if not any(reply.values()):
        console.print(f"      [yellow]⚠ VLM returned no description.[/yellow]")

    time_hour   = dates.parse_time_of_day(reply["time"])
    raw_time    = reply["time"] if time_hour is not None else None
    vlm_scene   = reply["scene"] or None
    setting     = reply["setting"].lower()
    vlm_setting = next((v for v in ("indoor", "outdoor") if setting.startswith(v)), None)
    flash       = reply["flash"].lower()
    vlm_flash   = next((v for v in ("yes", "no") if flash.startswith(v)), None)

    keywords = [k.strip().lower() for k in reply["keywords"].split(',')]
    keywords = [k for k in keywords if k and k not in TIME_WORDS and k not in KEYWORD_NOISE]
    tags_out = ', '.join(dict.fromkeys(keywords)) or None

    geo_inline     = reply.get("location") or None
    geo_confidence = vlm.read_confidence(reply.get("location_confidence", ""), default=0)

    if raw_time:    console.print(f"      [dim]Time:[/dim]       {esc(raw_time)}")
    if vlm_scene:   console.print(f"      [dim]Scene:[/dim]      {esc(vlm_scene)}")
    if vlm_setting: console.print(f"      [dim]Setting:[/dim]    {vlm_setting}")
    if vlm_flash:   console.print(f"      [dim]Flash:[/dim]      {vlm_flash}")
    if tags_out:    console.print(f"      [dim]Keywords:[/dim]   [dim]{esc(tags_out)}[/dim]")

    return {
        'time_hour':      time_hour,
        'raw_time':       raw_time,
        'scene':          vlm_scene,
        'setting':        vlm_setting,
        'flash':          vlm_flash,
        'tags':           tags_out,
        'geo_inline':     geo_inline,
        'geo_confidence': geo_confidence,
    }


def _resolve_location(geo_resp_inline, geo_confidence, folder_name, threshold):
    """Phase 4: Validate the VLM's location guess and geocode it.

    Parameters
    ----------
    geo_resp_inline : str or None
        Raw location string from the VLM description call.
    geo_confidence : int
        VLM self-reported location confidence (1-10).
    folder_name : str
        Bare folder name used to reject responses that merely echo the folder.
    threshold : int
        Minimum confidence required to attempt geocoding.

    Returns
    -------
    tuple or None
        ``(latitude, longitude)`` on success; ``None`` when either gate
        fails or Nominatim does not recognise the place.

    Notes
    -----
    Two gates are applied in order:

    1. **Basic validity** — response must be non-empty, not a hedge phrase,
       and not simply the folder name repeated.
    2. **Confidence gate** — ``geo_confidence`` must meet *threshold*.
       Responses below threshold are logged and discarded.

    When Nominatim fails on the full string, a simplified version (text
    before the first comma) is tried once before giving up.
    """
    console.print(f"   [dim]4) Location check…[/dim]")
    geo_resp = geo_resp_inline or ""
    geo_resp = re.sub(r'\s*\(.*?\)', '', geo_resp).strip()
    loc_conf = geo_confidence

    is_valid = (
        geo_resp.lower() not in ("", "none")
        and len(geo_resp) < 80
        and geo_resp.lower() != folder_name.lower()
        and not any(phrase in geo_resp.lower() for phrase in _LOCATION_HEDGE_PHRASES)
    )

    if is_valid and loc_conf < threshold:
        console.print(
            f"      [dim]Location skipped:[/dim] [yellow]{esc(geo_resp)}[/yellow] "
            f"[dim](confidence {loc_conf}/10 < {threshold} — landscape guess)[/dim]"
        )
        return None

    if not is_valid:
        if geo_resp and geo_resp.lower() not in ("", "none"):
            console.print(f"      [dim]Location rejected:[/dim] [dim]{esc(geo_resp)}[/dim]")
        else:
            console.print(f"      [dim]No location identified.[/dim]")
        return None

    console.print(f"      [dim]Location:[/dim]   {esc(geo_resp)} [dim]({loc_conf}/10)[/dim]")
    coords = geo.geolocate(geo_resp)
    if coords:
        console.print(f"      [dim]GPS:[/dim]        {coords[0]:.4f}, {coords[1]:.4f}")
        return coords

    simplified = geo_resp.split(',')[0].strip()
    if simplified and simplified.lower() != geo_resp.lower():
        console.print(f"      [dim]Retrying with:[/dim] '{esc(simplified)}'")
        coords = geo.geolocate(simplified)
        if coords:
            console.print(f"      [dim]GPS:[/dim]        {coords[0]:.4f}, {coords[1]:.4f}")
            return coords

    console.print(f"      [dim]Could not resolve GPS — skipping.[/dim]")
    return None


def folder_hint(folder_name, subject):
    """Return the prompt sentence offering *folder_name* as a clue, or ``""``."""
    if not is_meaningful_folder_name(folder_name):
        return ""
    return (
        f"The folder containing this photo is named '{folder_name}' — "
        f"treat this as high-confidence information for the {subject}. "
    )


def analyze_photo(
    folder, files, i, processed_files, describe, cutoff_year, confidence_threshold,
    enable_geo, geo_confidence_threshold,
):
    """Run steps 1-4 on ``files[i]``; return ``(PhotoAnalysis, place name or None)``.

    Raises :class:`ModelError` if any model request fails, so a photo is
    either analysed completely or left for a later run.
    """
    current_path = os.path.join(folder, files[i])
    folder_name  = os.path.basename(folder)
    analysis     = PhotoAnalysis()

    # Step 1: back-of-photo check
    found_date, raw_date_text, comment = try_back_of_photo(
        folder, files, i, processed_files, describe,
    )
    if found_date:
        analysis.found_date    = found_date
        analysis.raw_date_text = raw_date_text
    if comment:
        analysis.comment = comment

    # Step 2: IPTC keyword date
    if not analysis.found_date:
        found_date, raw_date_text = _try_iptc_date(current_path)
        if found_date:
            analysis.found_date    = found_date
            analysis.raw_date_text = raw_date_text

    # Step 3: VLM analysis
    console.print(f"   [dim]3) Analyzing image…[/dim]")
    if not analysis.found_date:
        found_date, raw_date_text, confidence = _estimate_date(
            current_path, folder_hint(folder_name, "date"), cutoff_year, confidence_threshold,
        )
        if found_date:
            analysis.found_date    = found_date
            analysis.raw_date_text = raw_date_text
            analysis.confidence    = confidence

    console.print(f"      [dim]Describing…[/dim]")
    desc               = _interpret_description(describe(current_path))
    analysis.time_hour = desc['time_hour']
    analysis.scene     = desc['scene']
    analysis.setting   = desc['setting']
    analysis.flash     = desc['flash']
    analysis.tags      = desc['tags']

    if analysis.found_date:
        applied_hour        = analysis.time_hour if analysis.time_hour is not None else 12
        analysis.found_date = analysis.found_date[:11] + f"{applied_hour:02d}:00:00"
        time_note           = f" [dim](~{esc(desc['raw_time'])})[/dim]" if desc['raw_time'] else ""
        console.print(
            f"      [dim]Timestamp:[/dim]  [bold]{analysis.found_date}[/bold]{time_note}"
        )

    # Step 4: location resolution
    if enable_geo:
        analysis.gps = _resolve_location(
            desc['geo_inline'], desc['geo_confidence'],
            folder_name, geo_confidence_threshold,
        )

    place = desc['geo_inline']
    return analysis, place if place and place.lower() != 'none' else None
