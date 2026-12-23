"""Analyse videos and write their metadata."""

import json
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeRemainingColumn
from rich.table import Table

from . import analysis, dates, ui, vlm
from .config import MAX_YEAR, MIN_VIDEO_YEAR
from .metadata import logged
from .tools import resolve_binary
from .ui import console, esc


VIDEO_FRAME_PROMPT = "Analyze this video frame briefly."
VIDEO_SUMMARY_PROMPT = """Below are time-stamped descriptions of frames extracted from a video,
one frame every ~{interval} seconds.

{frame_descriptions}

Write a cohesive, well-structured summary of the video covering: the overall
topic/purpose, key people or subjects, major scenes or segments, any apparent
narrative arc, and notable details. Write 2-4 paragraphs suitable for someone
who hasn't seen the video.
"""
VIDEO_METADATA_PROMPT = """Extract metadata from the video summary below.
If a value is unknown, write the word none.

Genres:
    Home Movie - personal or family footage without a formal production
    Family - family events, gatherings, milestones
    Travel - trips, vacations, sightseeing
    Documentary - structured factual or journalistic content
    Short Film - scripted or produced narrative content
    Sports - athletic events or training
    Event - concerts, ceremonies, parties, graduations
    Nature - wildlife, landscapes, outdoor scenery
    Education - instructional or educational content
    Other - anything that does not fit above

Summary:
{summary}
"""
VIDEO_GENRES = (
    "Home Movie", "Family", "Travel", "Documentary", "Short Film",
    "Sports", "Event", "Nature", "Education", "Other",
)


def _duration(video_path):
    """Return the duration of a video file in seconds."""
    cmd = [
        resolve_binary("ffprobe"), "-v", "quiet",
        "-print_format", "json", "-show_format", video_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(json.loads(result.stdout)["format"]["duration"])


def _extract_frames(video_path, interval, out_dir):
    """Extract one JPEG frame every *interval* seconds using ffmpeg."""
    duration = _duration(video_path)

    effective_interval = interval
    if effective_interval >= duration:
        effective_interval = max(1, int(duration / 2))
        console.print(
            f"  [yellow]⚠ Interval ({interval}s) ≥ video duration ({duration:.1f}s) "
            f"— reduced to {effective_interval}s.[/yellow]"
        )

    pattern = os.path.join(out_dir, "frame_%08d.jpg")
    fps_str = f"1/{int(effective_interval)}"
    cmd = [
        resolve_binary("ffmpeg"), "-y", "-i", video_path,
        "-vf", f"fps={fps_str}",
        "-q:v", "3",
        pattern,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr.strip()[-500:]}")

    frames      = []
    frame_files = sorted(
        f for f in os.listdir(out_dir)
        if f.startswith("frame_") and f.endswith(".jpg")
    )
    for idx, fname in enumerate(frame_files):
        ts = idx * effective_interval
        if ts < duration:
            frames.append((ts, os.path.join(out_dir, fname)))
    return frames


def _format_ts(seconds):
    """Format *seconds* as an ``HH:MM:SS`` timestamp string."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _parse_year(text):
    """Extract the most plausible single year from a date string."""
    if not text or text.strip().lower() in ("unknown", "none", ""):
        return None
    m = re.search(r'\b(\d{4})\b', text)
    if m:
        yr = int(m.group(1))
        if MIN_VIDEO_YEAR <= yr <= MAX_YEAR:
            return yr
    for pattern, formatter in dates.FUZZY_DATE_PATTERNS:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            yr_str = formatter(m)[:4]
            try:
                yr = int(yr_str)
                if MIN_VIDEO_YEAR <= yr <= MAX_YEAR:
                    return yr
            except ValueError:
                pass
    return None


def consensus_year(year_conf_pairs, threshold):
    """Compute the plurality consensus year from frame-level estimates.

    A strict majority (``best_votes * 2 > total``) is required — a 50/50 tie
    is intentionally **not** a majority.  This mirrors the integer-arithmetic
    test used in :func:`apply_consensus_year` and avoids floating-point
    comparison inconsistencies.
    """
    eligible = [(yr, c) for yr, c in year_conf_pairs if yr and c >= threshold]
    if not eligible:
        return None, 0, 0, False
    counts           = Counter(yr for yr, _ in eligible)
    best, best_votes = counts.most_common(1)[0]
    total            = len(eligible)
    majority         = best_votes * 2 > total   # strict majority; mirrors apply_consensus_year
    return best, best_votes, total, majority


def analyze_frame(ts, image_path, index, total, video_name=""):
    """Analyse a single video frame and return a description dict."""
    _looks_technical = bool(re.search(
        r'(fps|mbps|kbps|\d+x\d+|bitrate|codec|h264|h265|hevc|avc)',
        video_name, re.IGNORECASE,
    ))
    context_hint = (
        f"\nContext: this frame is from a video file named '{video_name}'. "
        "Treat this as high-confidence date and location information."
    ) if video_name and not _looks_technical else ""

    reply = vlm.ask_fields(VIDEO_FRAME_PROMPT + context_hint, {
        "description": ("one sentence: who/what/where/action, plus any visible text or logos", vlm.TEXT),
        "date":        ("YYYY, a decade like '1990s', 'circa 1985', or 'unknown'", vlm.TEXT),
        "confidence":  ("how sure you are of the date, from 1 to 10", vlm.INTEGER),
    }, image_path)
    if not any(reply.values()):
        return {"description": "", "date_raw": "unknown", "year": None, "confidence": 0}

    description = reply["description"]
    date_raw    = reply["date"] or "unknown"
    confidence  = vlm.read_confidence(reply["confidence"], default=5)
    year = _parse_year(date_raw)
    return {"description": description, "date_raw": date_raw, "year": year, "confidence": confidence}


def synthesize_summary(frame_analyses, interval):
    """Synthesise all frame descriptions into a cohesive video summary."""
    all_descriptions = [
        f"[{_format_ts(ts)}]\n{d['description']}"
        for ts, d in frame_analyses if d.get("description")
    ]
    MAX_CHARS = 24000
    selected  = all_descriptions
    while len(selected) > 1 and sum(len(s) for s in selected) > MAX_CHARS:
        selected = selected[::2]
    if len(selected) < len(all_descriptions):
        console.print(
            f"      [dim](Summarizing {len(selected)} of {len(all_descriptions)} "
            f"frames to fit context window)[/dim]"
        )

    frame_descriptions = "\n\n".join(selected)
    prompt             = VIDEO_SUMMARY_PROMPT.format(
        interval=interval, frame_descriptions=frame_descriptions,
    )
    with console.status("[dim]Synthesizing summary…[/dim]", spinner="dots"):
        try:
            resp   = vlm.CLIENT.chat.completions.create(
                model=vlm.MODEL_ID, max_tokens=4096,
                messages=[{"role": "user", "content": prompt}],
            )
            result        = resp.choices[0].message.content.strip()
            finish_reason = getattr(resp.choices[0], 'finish_reason', None)
            ends_mid      = result and not result.rstrip().endswith(('.', '!', '?', '"', ')', ']'))

            if (finish_reason == "length" or ends_mid) and len(selected) > 1:
                selected           = selected[::2]
                frame_descriptions = "\n\n".join(selected)
                prompt2            = VIDEO_SUMMARY_PROMPT.format(
                    interval=interval, frame_descriptions=frame_descriptions,
                )
                resp2         = vlm.CLIENT.chat.completions.create(
                    model=vlm.MODEL_ID, max_tokens=4096,
                    messages=[{"role": "user", "content": prompt2}],
                )
                result        = resp2.choices[0].message.content.strip()
                retry_finish  = getattr(resp2.choices[0], 'finish_reason', None)
                if retry_finish == "length":
                    console.print("[yellow]⚠ Summary may be incomplete (truncated after retry).[/yellow]")

            return result
        except Exception as e:
            console.print(f"[red]✗ Summary generation failed: {esc(e)}[/red]")
            return ""


def extract_metadata(summary, consensus_yr):
    """Ask the VLM to extract structured metadata from a video summary."""
    with console.status("[dim]Extracting metadata fields…[/dim]", spinner="dots"):
        fields = {
            "title": (
                "the formal title if the video clearly has one; for personal footage a descriptive "
                "title like \"1970s Family Footage\" or \"Summer 1965 Vacation\"; otherwise none", vlm.TEXT,
            ),
            "description": ("one sentence describing the video", vlm.TEXT),
            "keywords": (
                "5-8 lowercase keywords, comma-separated — focus on subjects, activities, and settings; "
                "do NOT use era/style words like vintage, retro, old, antique, nostalgic, historic, "
                "film, analog, or photograph", vlm.TEXT_LIST,
            ),
            "location": (
                "specific city or place if clearly identifiable and you have at least 8/10 confidence "
                "(visible sign, recognisable landmark, or distinctive architecture); otherwise none — "
                "do not guess from general landscape appearance", vlm.TEXT,
            ),
            "genre":  ("exactly one genre from the list", vlm.one_of(*VIDEO_GENRES)),
            "artist": ("name of the filmmaker if clearly identifiable, otherwise none", vlm.TEXT),
        }
        try:
            metadata = vlm.ask_fields(VIDEO_METADATA_PROMPT.format(summary=summary), fields, max_tokens=1000)
        except vlm.ModelError as e:
            console.print(f"[red]✗ Metadata extraction failed: {esc(e)}[/red]")
            metadata = dict.fromkeys(fields, "")

    metadata["keywords"] = ", ".join(
        k.strip() for k in metadata["keywords"].split(",")
        if k.strip()
        and k.strip().lower() not in analysis.KEYWORD_NOISE
        and k.strip().lower() not in analysis.TIME_WORDS
    )
    metadata["date"] = str(consensus_yr) if consensus_yr else ""
    return metadata


def stream_types(video_path):
    """Return the ordered list of stream types (video, audio, data, …)."""
    result = subprocess.run(
        [
            resolve_binary("ffprobe"), "-v", "error", "-print_format", "json",
            "-show_entries", "stream=codec_type", video_path,
        ],
        capture_output=True, text=True, check=True,
    )
    return [s.get("codec_type") for s in json.loads(result.stdout).get("streams", [])]


VIDEO_FIELDS = ("title", "description", "keywords", "date", "location", "genre", "artist")


def existing_tags(video_path):
    """Return the :data:`VIDEO_FIELDS` and ``comment`` already in the file."""
    result = subprocess.run(
        [
            resolve_binary("ffprobe"), "-v", "error", "-print_format", "json",
            "-show_entries", "format_tags", video_path,
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=True,
    )
    tags  = json.loads(result.stdout).get("format", {}).get("tags", {})
    found = {}
    for key, value in tags.items():
        # QuickTime keys look like com.apple.quicktime.location.name
        parts = key.lower().split(".")
        for field in VIDEO_FIELDS + ("comment",):
            names = (field, "creationdate") if field == "date" else (field,)
            if any(name in parts for name in names) and str(value).strip():
                found.setdefault(field, str(value).strip())

    if "description" not in found and shutil.which("exiftool"):
        # ffprobe does not report every place an MP4 can keep a description.
        result = subprocess.run(
            [resolve_binary("exiftool"), "-s3", "-Description", video_path],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if result.stdout.strip():
            found["description"] = result.stdout.strip()
    return found


def write_metadata(video_path, metadata, summary, log=None):
    """Write metadata into the video container without touching its tracks.

    MP4-family files are edited by ExifTool, which rewrites only the tags and
    so keeps tracks ffmpeg cannot copy (iPhone and GoPro telemetry).  Other
    containers, or systems without ExifTool, go through an ffmpeg stream copy
    that must preserve every stream before the original is replaced.

    *log* is a :meth:`Store.change_log`, to make the write undoable.
    """
    ext = Path(video_path).suffix.lower()
    if ext in (".mp4", ".mov", ".m4v") and shutil.which("exiftool"):
        return _write_exiftool(video_path, metadata, summary, log)

    values = {k: v for k, v in {**metadata, "comment": summary}.items() if v}
    if not values:
        return True
    if log is None:
        return _write_ffmpeg(video_path, values)
    change_id = log.start(video_path, "ffmpeg", _container_tags(video_path, values))
    if not _write_ffmpeg(video_path, values):
        log.cancel(change_id)
        return False
    log.finish(change_id, _container_tags(video_path, values))
    return True


def _container_tags(video_path, names):
    """Return the raw container tags called *names* that ffmpeg can see."""
    result = subprocess.run(
        [
            resolve_binary("ffprobe"), "-v", "error", "-print_format", "json",
            "-show_entries", "format_tags", video_path,
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=True,
    )
    tags = json.loads(result.stdout).get("format", {}).get("tags", {})
    return {k.lower(): v for k, v in tags.items() if k.lower() in names}


def undo_ffmpeg(change):
    """Restore container tags recorded in *change*; return those left alone."""
    before  = change["before"]
    after   = change["after"]
    current = _container_tags(change["target"], {*before, *(after or VIDEO_FIELDS + ("comment",))})
    after   = current if after is None else after
    changed = [name for name in {*before, *after} if before.get(name) != after.get(name)]
    values  = {name: before.get(name, "") for name in changed if current.get(name) == after.get(name)}
    if values and not _write_ffmpeg(change["target"], values):
        raise RuntimeError("ffmpeg could not rewrite the file")
    return sorted(set(changed) - set(values))


def _write_exiftool(video_path, metadata, summary, log=None):
    """Write MP4/MOV tags in place with ExifTool."""
    tag_args = []
    for tag, val in {
        "ItemList:Title":             metadata.get("title"),
        "ItemList:Description":       metadata.get("description"),
        # ExifTool stores the one above in an atom ffmpeg-based apps ignore.
        "Keys:Description":           metadata.get("description"),
        "ItemList:Comment":           summary,
        "ItemList:Keyword":           metadata.get("keywords"),
        "ItemList:ContentCreateDate#": metadata.get("date"),   # "#": allow a bare year
        "ItemList:Genre":             metadata.get("genre"),
        "ItemList:Artist":            metadata.get("artist"),
        "Keys:LocationName":          metadata.get("location"),
    }.items():
        if val:
            tag_args.append(f"-{tag}={val}")
    if not tag_args:
        return True
    try:
        with logged(log, video_path, "video"):
            result = subprocess.run(
                [
                    resolve_binary("exiftool"), "-overwrite_original",
                    "-api", "LargeFileSupport=1", *tag_args, video_path,
                ],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
            )
            if result.returncode != 0:
                raise RuntimeError(result.stderr.strip()[-300:])
    except Exception as e:
        console.print(f"   [yellow]⚠ ExifTool: {esc(e)}[/yellow]")
        return False
    if result.stderr.strip():
        console.print(f"   [yellow]⚠ ExifTool: {esc(result.stderr.strip()[-300:])}[/yellow]")
    return True


def _write_ffmpeg(video_path, values):
    """Set container tags with an ffmpeg stream copy of every stream.

    An empty value deletes the tag.
    """
    tmp_path  = video_path + ".tmp" + Path(video_path).suffix
    meta_args = []
    for key, val in values.items():
        meta_args += ["-metadata", f"{key}={val}"]

    cmd = [
        resolve_binary("ffmpeg"), "-y", "-i", video_path,
        "-map", "0", "-map_metadata", "0", "-copy_unknown", "-c", "copy",
        *meta_args, tmp_path,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        if result.returncode != 0:
            raise RuntimeError(result.stderr[-300:])
        before, after = stream_types(video_path), stream_types(tmp_path)
        if sorted(map(str, before)) != sorted(map(str, after)):
            raise RuntimeError(f"copy would lose tracks ({before} → {after})")
        os.replace(tmp_path, video_path)
        return True
    except Exception as e:
        console.print(f"   [yellow]⚠ ffmpeg: {esc(e)}[/yellow]")
        return False
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def _build_report(video_path, interval, frame_analyses, summary, consensus_yr):
    """Build a plain-text analysis report for a video."""
    lines = [
        "=" * 72, "VIDEO ANALYSIS REPORT", "=" * 72,
        f"File    : {os.path.basename(video_path)}",
        f"Model   : {vlm.MODEL_ID}",
        f"Interval: every {interval} seconds",
        f"Frames  : {len(frame_analyses)}",
        f"Date    : {consensus_yr if consensus_yr else 'unknown'}",
        "", "SUMMARY", "-" * 72, summary, "",
        "FRAME-BY-FRAME ANALYSIS", "-" * 72,
    ]
    for ts, d in frame_analyses:
        desc = d.get("description") or "(no description)"
        yr   = d.get("year")
        conf = d.get("confidence", 0)
        raw  = d.get("date_raw", "")
        note = (
            f"  [date: {raw} → {yr}, confidence: {conf}/10]" if yr
            else f"  [date: {raw}, confidence: {conf}/10]"
        )
        lines.append(f"\n[{_format_ts(ts)}]{note}")
        lines.append(desc)
    lines += ["", "=" * 72]
    return "\n".join(lines)


def _save_report(output_path, video_path, interval, frame_analyses, summary, consensus_yr):
    """Write the plain-text report for a video."""
    report = _build_report(video_path, interval, frame_analyses, summary, consensus_yr)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)
    console.print(f"\n[bold green]✓ Report saved:[/bold green] {esc(output_path)}")


def process_video(video_path, interval=30, output_path=None, dry_run=False, store=None):
    """Run the full video analysis pipeline for a single file.

    Parameters
    ----------
    video_path : str
        Absolute path to the video file.
    interval : int, optional
        Target seconds between sampled frames.  Default 30.
    output_path : str or None, optional
        Destination for the plain-text report.  Defaults to
        ``<video_stem>_summary.txt`` in the same directory.
    dry_run : bool, optional
        Show the extracted metadata without writing anything.
    store : Store or None, optional
        Where to log the write so that it can be undone.

    Notes
    -----
    The pipeline: extract frames → analyse each frame → compute consensus
    year → synthesise summary → extract structured metadata → offer the
    user a preview and optional edit → write metadata into the container →
    save the text report.

    Tags the file already has are kept unless the user edits them.  In an
    unattended run the metadata is written without asking, and the date only
    if most frames agree on it.

    Returns
    -------
    bool
        ``False`` if the video could not be analysed or written.
    """
    if not os.path.isfile(video_path):
        console.print(f"[red]Video file not found: {esc(video_path)}[/red]")
        return False

    default_output = str(Path(video_path).parent / (Path(video_path).stem + "_summary.txt"))
    if output_path is None and not dry_run:
        output_path = ui.ask("Output summary file", default_output)

    console.print(Panel.fit(
        f"[bold]Metadata-AI — Video Analysis[/bold]\n\n"
        f"[dim]Video:[/dim]    {esc(video_path)}\n"
        f"[dim]Model:[/dim]    {esc(vlm.MODEL_ID)}\n"
        f"[dim]Interval:[/dim] every {interval}s\n"
        f"[dim]Output:[/dim]   {esc(output_path or 'none (dry run)')}",
        border_style="cyan",
        title="[bold]Metadata-AI[/bold]",
    ))

    with tempfile.TemporaryDirectory() as tmp_dir:
        with console.status("[cyan]Extracting frames…[/cyan]", spinner="dots"):
            try:
                frames = _extract_frames(video_path, interval, tmp_dir)
            except Exception as e:
                console.print(f"   [red]✗ Frame extraction failed: {esc(e)}[/red]")
                return False
        console.print(f"  [green]✓[/green] {len(frames)} frame(s) extracted")

        frame_analyses = []
        model_failures = 0
        video_stem     = Path(video_path).stem
        with Progress(
            SpinnerColumn(),
            TextColumn("[bold cyan]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]Frame {task.completed}/{task.total}"),
            TimeRemainingColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Analyzing frames", total=len(frames))
            for i, (ts, img_path) in enumerate(frames, 1):
                progress.update(task, description=f"[bold cyan]{_format_ts(ts)}[/bold cyan]")
                try:
                    data = ui.run_interruptible(
                        analyze_frame, ts, img_path, i, len(frames), video_name=video_stem,
                    )
                    model_failures = 0
                except vlm.ModelError as e:
                    console.print(f"  [red]✗ {_format_ts(ts)}: {esc(e)}[/red]")
                    model_failures += 1
                    if model_failures >= vlm.MAX_MODEL_FAILURES:
                        if not vlm.model_responds():
                            raise vlm.ModelUnavailable("The model stopped responding.") from e
                        model_failures = 0
                    progress.advance(task)
                    continue
                frame_analyses.append((ts, data))
                conf_color = "green" if data["confidence"] >= 6 else "yellow"
                yr_str     = str(data["year"]) if data["year"] else "?"
                flag       = "✓" if data["confidence"] >= 6 and data["year"] else "~"
                progress.console.print(
                    f"  [{flag}] [dim]{_format_ts(ts)}[/dim]  "
                    f"{esc(data['date_raw']):<20} → {yr_str:<6}  "
                    f"[[{conf_color}]{data['confidence']}/10[/{conf_color}]]"
                )
                progress.advance(task)

        if not frame_analyses:
            console.print("[red]✗ No frame could be analysed — nothing written.[/red]")
            return False

        year_conf_pairs = [(d["year"], d["confidence"]) for _, d in frame_analyses]
        cons_year, votes, eligible, majority = consensus_year(year_conf_pairs, threshold=6)

        if cons_year:
            majority_note = "" if majority else "  [yellow](plurality only — low agreement)[/yellow]"
            console.print(f"\n  [bold]Consensus year:[/bold] [cyan]{cons_year}[/cyan]{majority_note}")
            console.print(f"  [dim]Votes: {votes}/{eligible} high-confidence frames[/dim]")
        else:
            console.print("\n  [yellow]No consensus date — not enough confident frame estimates.[/yellow]")

        summary  = synthesize_summary(frame_analyses, interval)
        if summary:
            write_year = cons_year if majority or not ui.unattended else None
            metadata   = extract_metadata(summary, write_year)
            existing   = existing_tags(video_path)

    if not summary:
        console.print("[yellow]⚠ No summary, so no metadata was written.[/yellow]")
        if not dry_run:
            _save_report(output_path, video_path, interval, frame_analyses,
                               "(Summary generation failed.)", cons_year)
        return False

    # Show what the file will hold; only what differs from it gets written.
    metadata = {field: existing.get(field) or metadata.get(field) for field in VIDEO_FIELDS}

    table = Table.grid(padding=(0, 2))
    table.add_column(style="dim", justify="right")
    table.add_column()
    for field in VIDEO_FIELDS:
        val = esc(metadata[field]) if metadata[field] else "[dim](none)[/dim]"
        if existing.get(field):
            val += " [dim](already in the file)[/dim]"
        table.add_row(field.capitalize() + ":", val)
    summary_preview = " ".join(summary[:400].split()) + ("…" if len(summary) > 400 else "")
    table.add_row("Summary:", f"[dim]{esc(summary_preview)}[/dim]")
    console.print(Panel(table, title="[bold]Metadata Preview[/bold]", border_style="cyan"))

    if dry_run:
        console.print("[dim]Dry run — no files were written.[/dim]")
        return True

    new_summary = ""
    if ui.confirm("Edit metadata fields before writing?"):
        console.print("  [dim](Press Enter to keep current value)[/dim]")
        for field in VIDEO_FIELDS:
            new_val = ui.ask(f"  {field.capitalize()}", metadata.get(field) or "")
            if new_val:
                metadata[field] = new_val
        new_summary = ui.ask(f"  Summary ({len(summary)} chars — Enter to keep)", "")
        if new_summary:
            summary = new_summary

    ok = True
    if ui.unattended or ui.confirm("Write metadata to video file?"):
        changed = {f: v for f, v in metadata.items() if v and v != existing.get(f)}
        comment = summary if new_summary or not existing.get("comment") else None
        with console.status(f"[cyan]Writing metadata to {esc(os.path.basename(video_path))}…[/cyan]"):
            ok = write_metadata(
                video_path, changed, comment, store.change_log(video_path) if store else None,
            )
        if ok:
            console.print(f"[bold green]✓ Metadata written:[/bold green] {esc(os.path.basename(video_path))}")
        else:
            console.print("[red]✗ Metadata write failed — original file unchanged.[/red]")
    else:
        console.print("[dim]Skipping metadata write.[/dim]")

    _save_report(output_path, video_path, interval, frame_analyses, summary, cons_year)
    return ok
