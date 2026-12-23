"""Read and write photo metadata without losing what is there."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from contextlib import contextmanager

from PIL import Image

from .config import EMBED_EXTENSIONS, RAW_EXTENSIONS
from .tools import resolve_binary, xml_escape
from .ui import console, esc


def apply_metadata(
    path,
    date_str,
    tags=None,
    comment=None,
    raw_date=None,
    gps=None,
    xmp_only=False,
    scene=None,
    setting=None,
    flash=None,
    overwrite_date=False,
    log=None,
):
    """Write metadata to a photo file, choosing the appropriate backend.

    Parameters
    ----------
    path : str
        Absolute path to the image file.
    date_str : str or None
        EXIF-format date (``"YYYY:MM:DD HH:MM:SS"``) or ``None`` to skip the
        date field while still writing other metadata.
    tags : str or None, optional
        Comma-separated keyword string.
    comment : str or None, optional
        Handwritten or VLM-generated comment text.
    raw_date : str or None, optional
        Original fuzzy date string (``"1970s"``) stored in the description.
    gps : tuple or None, optional
        ``(latitude, longitude)`` decimal degrees, or ``None``.
    xmp_only : bool, optional
        When ``True``, write an XMP sidecar only and skip ExifTool merge.
    scene : str or None, optional
        One-sentence VLM scene description.
    setting : str or None, optional
        ``"indoor"`` or ``"outdoor"``.
    flash : str or None, optional
        ``"yes"`` or ``"no"``.
    overwrite_date : bool, optional
        Replace a date the photo already carries.  A backup of the original
        file is kept when that happens.  Default ``False``.
    log : optional
        A :meth:`Store.change_log <metadata_ai.store.Store.change_log>`, to
        make the write undoable.

    Returns
    -------
    bool
        ``True`` if the metadata is now stored in the file or its sidecar.

    Notes
    -----
    DNG and raw files always receive XMP sidecars; other formats are updated
    in place by ExifTool.  Existing metadata is preserved: keywords are added
    to, and caption, GPS, flash and date are only filled in when missing.
    """
    ext     = os.path.splitext(path)[1].lower()
    sidecar = xmp_only or ext in ('.dng',) + RAW_EXTENSIONS
    if not sidecar and ext not in EMBED_EXTENSIONS:
        console.print(f"   [yellow]⚠ Unsupported format for metadata writing: {esc(ext)}[/yellow]")
        return False

    fields = dict(
        date_str=date_str, tags=tags, comment=comment, raw_date=raw_date,
        gps=gps, scene=scene, setting=setting, flash=flash,
    )
    try:
        if sidecar:
            _write_sidecar(path, fields, overwrite_date, log)
        else:
            _write_embedded(path, fields, overwrite_date, log)
        return True
    except Exception as e:
        console.print(f"   [red]✗ Metadata Error for {esc(os.path.basename(path))}: {esc(e)}[/red]")
        return False


def sidecar_path(path):
    """Return the XMP sidecar path for *path* (same stem, ``.xmp``)."""
    return os.path.splitext(path)[0] + ".xmp"


def _as_list(value):
    """Normalise an ExifTool JSON value to a list of non-empty strings."""
    if value is None:
        return []
    values = value if isinstance(value, list) else [value]
    return [str(v).strip() for v in values if str(v).strip()]


def _read_existing(paths):
    """Read the metadata already present in *paths* (a photo and/or sidecar).

    Returns a dict with ``date``, ``keywords``, ``description``, ``gps`` and
    ``flash``.  Raises ``RuntimeError`` when ExifTool is installed but its
    output cannot be read, so callers never mistake "unknown" for "empty".
    """
    found = {"date": None, "keywords": [], "description": None, "gps": False, "flash": False}
    paths = [p for p in paths if os.path.exists(p)]
    if not paths:
        return found

    if shutil.which("exiftool") is None:
        # Enough to protect real camera dates when only Pillow is available.
        for p in paths:
            try:
                with Image.open(p) as img:
                    value = img.getexif().get_ifd(0x8769).get(0x9003)
            except Exception:
                continue
            if _is_real_date(value):
                found["date"] = str(value)
                break
        return found

    for p in paths:
        result = subprocess.run(
            [
                resolve_binary("exiftool"), "-json", "-n",
                "-DateTimeOriginal", "-Subject", "-Keywords",
                "-Description", "-ImageDescription", "-Caption-Abstract",
                "-GPSLatitude", "-Flash", "-FlashFired", p,
            ],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        try:
            tags = json.loads(result.stdout)[0]
        except (ValueError, IndexError):
            raise RuntimeError(f"could not read existing metadata: {result.stderr.strip()}")

        if not found["date"] and _is_real_date(tags.get("DateTimeOriginal")):
            found["date"] = str(tags["DateTimeOriginal"])
        found["keywords"] += _as_list(tags.get("Subject")) + _as_list(tags.get("Keywords"))
        for key in ("Description", "ImageDescription", "Caption-Abstract"):
            if not found["description"]:
                found["description"] = " ".join(_as_list(tags.get(key))) or None
        found["gps"]   = found["gps"] or "GPSLatitude" in tags
        found["flash"] = found["flash"] or "Flash" in tags or "FlashFired" in tags
    return found


def _is_real_date(value):
    """Return ``True`` unless *value* is empty or a ``0000:00:00`` placeholder."""
    m = re.match(r'\s*(\d{4})', str(value or ""))
    return bool(m and int(m.group(1)) > 0)


def _keep_existing(fields, existing, overwrite_date):
    """Return *fields* reduced to what can be written without losing *existing*.

    Keywords become the union of old and new.  Caption, GPS, flash and date
    are only filled when absent; *overwrite_date* lifts that for the date.
    """
    fields = dict(fields)

    if existing["date"] and not overwrite_date:
        fields["date_str"] = None

    new_tags = [t.strip() for t in (fields["tags"] or "").split(",") if t.strip()]
    merged, seen = [], set()
    for kw in existing["keywords"] + new_tags:
        if kw.lower() not in seen:
            seen.add(kw.lower())
            merged.append(kw)
    fields["tags"] = merged if new_tags else None

    if existing["description"]:
        fields.update(scene=None, comment=None, setting=None, raw_date=None)
    if existing["gps"]:
        fields["gps"] = None
    if existing["flash"]:
        fields["flash"] = None
    return fields


# The tags each kind of write can touch, as ExifTool arguments.
TRACKED_TAGS = {
    "photo": (
        "-DateTimeOriginal", "-XMP-dc:Subject", "-XMP-dc:Description",
        "-GPS:all", "-XMP-exif:GPSLatitude", "-XMP-exif:GPSLongitude",
        "-EXIF:Flash", "-XMP-exif:FlashFired",
    ),
    "video": ("-ItemList:all", "-Keys:all"),
}


def file_hash(path):
    """Return the SHA-256 of a small file."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def tracked_tags(path, kind):
    """Return the current values of the tags *kind* writes, by full name."""
    result = subprocess.run(
        [resolve_binary("exiftool"), "-json", "-G1", "-n", *TRACKED_TAGS[kind], path],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    try:
        tags = json.loads(result.stdout)[0]
    except (ValueError, IndexError):
        raise RuntimeError(f"could not read metadata: {result.stderr.strip()}")
    return {
        name: value for name, value in tags.items()
        if ":" in name and not name.startswith(("Composite:", "ExifTool:"))
    }


@contextmanager
def logged(log, target, kind="photo"):
    """Record *target*'s tags before and after the write in the block."""
    if log is None:
        yield
        return
    created   = not os.path.exists(target)
    can_read  = shutil.which("exiftool") is not None
    change_id = log.start(target, kind, {} if created else tracked_tags(target, kind), created)
    try:
        yield
    except Exception:
        log.cancel(change_id)
        raise
    log.finish(
        change_id, tracked_tags(target, kind) if can_read else {},
        file_hash(target) if created else None,
    )


def undo_tags(change):
    """Restore the tags recorded in *change*; return those left alone.

    Only tags the change altered are touched, and only if they still hold
    what was written.  Added keywords are removed one by one, so keywords
    added later survive.
    """
    before, current = change["before"], tracked_tags(change["target"], change["kind"])
    after = change["after"] if change["after"] is not None else current
    args, kept = [], []
    for name in sorted(set(before) | set(after)):
        old, written, now = before.get(name), after.get(name), current.get(name)
        if old == written or old == now:
            continue
        if name.endswith(":Subject"):
            added = [v for v in _as_list(written) if v not in _as_list(old)]
            old   = [v for v in _as_list(now) if v not in added]
        elif now != written:
            kept.append(name.split(":")[1])
            continue
        if old is None or old == []:
            args.append(f"-{name}=")
        else:
            for value in old if isinstance(old, list) else [old]:
                # "^=" writes an empty value instead of deleting the tag.
                args.append(f"-{name}{'^' if value == '' else ''}={value}")
    if args:
        result = subprocess.run(
            [resolve_binary("exiftool"), "-overwrite_original", "-n",
             "-api", "LargeFileSupport=1", *args, change["target"]],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or "ExifTool failed")
    return kept


def _merge_with_exiftool(target, fields, keep_backup):
    """Copy *fields* into *target* via a temporary XMP file.

    With *keep_backup*, ExifTool leaves the untouched original next to the
    file as ``<name>_original``.  Raises ``RuntimeError`` on failure, in which
    case ExifTool has not modified *target*.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_xmp = os.path.join(tmp_dir, "new.xmp")
        _write_xmp_file(tmp_xmp, **fields)
        cmd = [resolve_binary("exiftool")]
        if not keep_backup:
            cmd.append("-overwrite_original")
        result = subprocess.run(
            cmd + ["-tagsfromfile", tmp_xmp, target],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "ExifTool failed")


def _write_embedded(path, fields, overwrite_date, log):
    """Merge *fields* into the image file, falling back to a sidecar."""
    if shutil.which("exiftool") is None:
        console.print("      [yellow]⚠ ExifTool not found — using an XMP sidecar instead.[/yellow]")
        _write_sidecar(path, fields, overwrite_date, log)
        return

    existing = _read_existing([path])
    merged   = _keep_existing(fields, existing, overwrite_date)
    if not any(merged.values()):
        console.print(f"   [dim]Nothing to add to {esc(os.path.basename(path))}.[/dim]")
        return
    try:
        with logged(log, path):
            _merge_with_exiftool(
                path, merged, keep_backup=bool(existing["date"] and merged["date_str"]),
            )
    except RuntimeError as e:
        console.print(f"      [yellow]⚠ ExifTool merge failed — using an XMP sidecar. Error: {esc(e)}[/yellow]")
        _write_sidecar(path, fields, overwrite_date, log)
        return
    console.print(f"   [bold green]✓[/bold green] {esc(os.path.basename(path))}")


def _write_sidecar(path, fields, overwrite_date, log):
    """Create the XMP sidecar for *path*, or merge into the one already there.

    An existing sidecar may hold Lightroom or darktable edits, so it is never
    replaced: ExifTool merges into it, and without ExifTool it is left alone.
    """
    xmp_path = sidecar_path(path)
    existing = _read_existing([path, xmp_path])
    merged   = _keep_existing(fields, existing, overwrite_date)
    if not any(merged.values()):
        console.print(f"   [dim]Nothing to add to {esc(os.path.basename(xmp_path))}.[/dim]")
        return

    if not os.path.exists(xmp_path):
        with logged(log, xmp_path):
            _write_xmp_file(xmp_path, **merged)
    elif shutil.which("exiftool") is None:
        raise RuntimeError(
            f"{os.path.basename(xmp_path)} already exists and ExifTool is needed to merge into it"
        )
    else:
        with logged(log, xmp_path):
            _merge_with_exiftool(
                xmp_path, merged, keep_backup=bool(existing["date"] and merged["date_str"]),
            )
    console.print(f"   [bold green]✓[/bold green] {esc(os.path.basename(xmp_path))}")


def _write_xmp_file(
    xmp_path,
    date_str=None,
    tags=None,
    comment=None,
    raw_date=None,
    gps=None,
    scene=None,
    setting=None,
    flash=None,
):
    """Write a new XMP file at *xmp_path*, replacing anything already there.

    Callers must make sure *xmp_path* is not a user's existing sidecar.
    *tags* is a list of keywords; the other fields match
    :func:`apply_metadata`.

    ``dc:description`` carries the scene sentence, comment, setting, and raw
    date string — there is no standard EXIF tag for indoor/outdoor, so it
    lives here.  Flash maps to EXIF tag 0x9209 when ExifTool merges the file.
    """
    keywords_xml = ""
    if tags:
        keywords_xml = "".join(
            f"          <rdf:li>{xml_escape(kw.strip())}</rdf:li>\n"
            for kw in tags
        )

    description_parts = []
    if scene:
        description_parts.append(scene)
    if comment:
        description_parts.append(comment)
    if setting:
        description_parts.append(f"Setting: {setting}")
    if raw_date:
        description_parts.append(f"Raw date: {raw_date}")
    description_xml = ""
    if description_parts:
        joined = xml_escape(' | '.join(description_parts))
        description_xml = (
            f"      <dc:description><rdf:Alt>"
            f"<rdf:li xml:lang='x-default'>{joined}</rdf:li>"
            f"</rdf:Alt></dc:description>\n"
        )

    flash_xml = ""
    if flash in ('yes', 'no'):
        fired_str = 'True' if flash == 'yes' else 'False'
        flash_xml = (
            f"      <exif:Flash rdf:parseType='Resource'>\n"
            f"        <exif:Fired>{fired_str}</exif:Fired>\n"
            f"      </exif:Flash>\n"
        )

    gps_xml = ""
    if gps:
        lat, lon = gps
        gps_xml = (
            f"      <exif:GPSLatitude>{lat}</exif:GPSLatitude>\n"
            f"      <exif:GPSLongitude>{lon}</exif:GPSLongitude>\n"
        )

    xmp_content = (
        "<?xpacket begin='' id='W5M0MpCehiHzreSzNTczkc9d'?>\n"
        "<x:xmpmeta xmlns:x='adobe:ns:meta/'>\n"
        "  <rdf:RDF xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'>\n"
        "    <rdf:Description xmlns:xmp='http://ns.adobe.com/xap/1.0/'\n"
        "                     xmlns:dc='http://purl.org/dc/elements/1.1/'\n"
        "                     xmlns:exif='http://ns.adobe.com/exif/1.0/'>\n"
    )
    if date_str:
        xmp_content += f"      <exif:DateTimeOriginal>{date_str}</exif:DateTimeOriginal>\n"
    xmp_content += gps_xml + flash_xml + description_xml
    if keywords_xml:
        xmp_content += (
            "      <dc:subject>\n"
            "        <rdf:Bag>\n"
            f"{keywords_xml}"
            "        </rdf:Bag>\n"
            "      </dc:subject>\n"
        )
    xmp_content += (
        "    </rdf:Description>\n"
        "  </rdf:RDF>\n"
        "</x:xmpmeta>\n"
        "<?xpacket end='w'?>"
    )

    with open(xmp_path, "w", encoding="utf-8") as f:
        f.write(xmp_content)


def has_existing_date(path):
    """Return ``True`` if *path* or its sidecar already has a capture date.

    An unreadable file also counts as dated: skipping it is safer than
    writing a guess over metadata that could not be checked.
    """
    try:
        return bool(_read_existing([path, sidecar_path(path)])["date"])
    except (OSError, RuntimeError) as e:
        console.print(f"  [yellow]⚠ {esc(os.path.basename(path))}: {esc(e)} — skipping.[/yellow]")
        return True
