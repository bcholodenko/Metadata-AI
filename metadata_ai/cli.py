"""Command line."""

import argparse
import os
import sqlite3
import sys

from natsort import natsorted
from rich.panel import Panel
from rich.table import Table

from . import pipeline, review, ui, undo, video, vlm
from .config import CONFIG, DIRECTORY, EXTENSIONS, VIDEO_EXTENSIONS
from .store import DB_NAME, Outcome, Store
from .ui import console, esc


def _ask_interval():
    """Ask for the seconds between video frames; 30 if the answer is unusable."""
    try:
        return max(1, int(ui.ask("Seconds between frames", "30")))
    except ValueError:
        return 30


def _find_videos(directory, recursive):
    """Return the paths of the video files in *directory*."""
    found = []
    for root, dirs, names in os.walk(directory):
        dirs.sort()
        found += [os.path.join(root, n) for n in natsorted(names) if n.lower().endswith(VIDEO_EXTENSIONS)]
        if not recursive:
            break
    return found


def _process_videos(folder, paths, interval, output_path=None, dry_run=False):
    """Analyse *paths* one by one and return ``True`` if all succeeded.

    Changes are logged in *folder*'s database.
    """
    with Store(folder, in_memory=dry_run) as store:
        store.start_run("videos")
        store.finish_run()   # videos are not resumed
        return _analyse_videos(store, paths, interval, output_path, dry_run)


def _analyse_videos(store, paths, interval, output_path, dry_run):
    """Process *paths* one by one."""
    all_ok = True
    for path in paths:
        if len(paths) > 1:
            console.print(f"\n[bold cyan]📹 {esc(os.path.basename(path))}[/bold cyan]")
        try:
            all_ok = video.process_video(path, interval, output_path, dry_run, store) and all_ok
        except vlm.ModelUnavailable as e:
            console.print(f"[red]✗ {esc(e)}[/red]")
            return False
    return all_ok


def main():
    """Parse the command line and run the requested work."""

    parser = argparse.ArgumentParser(
        description="Metadata-AI — automatically tag and date scanned photos using a local VLM.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python metadata-ai.py                          # fully interactive\n"
            "  python metadata-ai.py /path/to/directory       # prompts for remaining options\n"
            "  python metadata-ai.py /path/to/directory --yes -r --consensus     # no prompts\n"
            "  python metadata-ai.py /path/to/directory --yes --videos           # videos, no prompts"
        ),
    )
    parser.add_argument("directory", nargs="?", default=None,
                        help="Path to directory containing photos or videos (prompted if omitted)")
    parser.add_argument("--cutoff", type=int, default=None, metavar="YEAR",
                        help=f"Skip photos dated from this year or later (default: {CONFIG['defaults']['cutoff_year']})")
    parser.add_argument("--date-confidence", type=int, default=None, metavar="1-10",
                        help=f"Minimum date confidence required to write without review (default: {CONFIG['defaults']['date_confidence']})")
    parser.add_argument("--xmp-only", action="store_true", default=None,
                        help="Write metadata to XMP sidecar files only")
    parser.add_argument("--geotag", action="store_true", default=None,
                        help="Enable geotagging via Nominatim")
    parser.add_argument("--geo-confidence", type=int, default=None, metavar="1-10",
                        help=f"Minimum VLM location confidence required before geocoding (default: {CONFIG['defaults']['geo_confidence']}). Higher = stricter.")
    parser.add_argument("-r", "--recursive", action="store_true", default=None,
                        help="Recursively process all subfolders")
    parser.add_argument("--consensus", action="store_true", default=None,
                        help="Use folder consensus year to correct low-confidence date estimates")
    parser.add_argument("-y", "--yes", action="store_true", default=False,
                        help="Never prompt: options not given as flags use their defaults, "
                             "and video metadata is written without asking")
    parser.add_argument("--videos", action="store_true", default=False,
                        help="Process the videos in the directory instead of the photos")
    parser.add_argument("--dry-run", action="store_true", default=False,
                        help="Analyze photos and print what would be written without modifying any files")
    parser.add_argument("--redate", action="store_true", default=False,
                        help="Also process photos that already have a date, replacing it "
                             "(the original is kept as <name>_original)")
    parser.add_argument("--skip-dated", action="store_true", default=False,
                        help=argparse.SUPPRESS)   # now the default; accepted for old scripts
    parser.add_argument("--review", action="store_true", default=False,
                        help="Decide on the photos waiting for review in the directory (skips photo analysis)")
    parser.add_argument("--undo", action="store_true", default=False,
                        help="Take back the metadata written by the last run on the directory; "
                             "repeat to go further back")
    parser.add_argument("--model", type=str, default=None,
                        help=f"LM Studio model ID to use (default: {vlm.MODEL_ID})")
    parser.add_argument("--video-interval", type=int, default=None, metavar="SECONDS",
                        help="Seconds between frames for video analysis (default: 30)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output summary .txt path for video analysis (default: <video>_summary.txt)")

    args = parser.parse_args()

    if args.redate and args.skip_dated:
        parser.error("--redate and --skip-dated cannot be combined")
    if args.yes and args.review:
        parser.error("--review is interactive and cannot be combined with --yes")
    if args.yes and not args.directory:
        parser.error("--yes needs a directory or file")
    if args.undo and args.review:
        parser.error("--undo and --review cannot be combined")
    if args.undo and not args.directory:
        parser.error("--undo needs a directory")
    if args.video_interval is not None and args.video_interval < 1:
        parser.error("--video-interval must be at least 1")
    ui.unattended = args.yes

    if args.model:
        vlm.MODEL_ID = args.model

    # ── Welcome header ───────────────────────────────────────────────────────
    # Shown once at startup so the user knows what they're configuring.
    # Only displayed in interactive mode — CLI-only runs (all args supplied
    # via flags) skip straight to process_archive's own run panel.
    if sys.stdin.isatty() and not ui.unattended:
        console.print()
        console.print(Panel(
            f"\n"
            f"  [bold white]Metadata-AI[/bold white]\n"
            f"  [dim]Automatic photo tagging and dating via local AI[/dim]\n\n"
            f"  [dim]Model:[/dim]  [cyan]{esc(vlm.MODEL_ID)}[/cyan]\n"
            f"  [dim]Server:[/dim] [cyan]{esc(CONFIG['lm_studio']['url'])}[/cyan]\n",
            border_style="cyan",
            padding=(0, 2),
        ))
        console.print()

    # strip_shell_escapes is defined at module level (Platform helpers section).
    # The _is_windows local is no longer needed here.

    if args.directory:
        input_path = ui.strip_shell_escapes(args.directory.strip())
    else:
        input_path = ui.strip_shell_escapes(ui.ask("Directory or file path", default=DIRECTORY)) or DIRECTORY

    if args.review or args.undo:
        if not os.path.isdir(input_path):
            console.print(f"[red]Not a directory: {esc(input_path)}[/red]")
            sys.exit(1)
        if args.undo:
            sys.exit(0 if undo.run_undo(input_path, args.dry_run) else 1)
        xmp_only = args.xmp_only or False
        review.run_review_pass(input_path, xmp_only=xmp_only)
        sys.exit(0)

    problem = vlm.server_problem()
    if problem:
        console.print(f"[red]✗ {esc(problem)}[/red]")
        sys.exit(1)

    if os.path.isfile(input_path):
        ext = os.path.splitext(input_path)[1].lower()
        if ext in VIDEO_EXTENSIONS:
            interval = args.video_interval or _ask_interval()
            sys.exit(0 if _process_videos(os.path.dirname(input_path) or ".", [input_path], interval, args.output, args.dry_run) else 1)
        elif ext in EXTENSIONS:
            folder   = os.path.dirname(input_path) or "."
            filename = os.path.basename(input_path)
            _, counters = pipeline.process_archive(
                folder, [filename],
                cutoff_year          = args.cutoff if args.cutoff is not None else CONFIG["defaults"]["cutoff_year"],
                confidence_threshold = args.date_confidence if args.date_confidence is not None else CONFIG["defaults"]["date_confidence"],
                xmp_only             = args.xmp_only or False,
                enable_geo           = args.geotag or False,
                geo_confidence_threshold = args.geo_confidence if args.geo_confidence is not None else CONFIG["defaults"]["geo_confidence"],
                folder_consensus     = args.consensus or False,
                dry_run              = args.dry_run,
                skip_dated           = not args.redate,
            )
            if counters['failed']:
                sys.exit(1)
        else:
            console.print(f"[red]Unsupported file type: {esc(ext)}[/red]")
            sys.exit(1)
        sys.exit(0)

    directory = input_path
    if not os.path.isdir(directory):
        console.print(f"[red]Directory not found: {esc(directory)}[/red]")
        sys.exit(1)

    if args.videos or ui.confirm_menu("Analyze video files in this directory?"):
        videos = _find_videos(directory, args.recursive)
        if videos:
            interval = args.video_interval or _ask_interval()
            if not args.model:
                vlm.MODEL_ID = ui.ask("LM Studio model", vlm.MODEL_ID)
            console.print(f"\n[bold]{len(videos)} video file(s) found.[/bold]")
            sys.exit(0 if _process_videos(directory, videos, interval, dry_run=args.dry_run) else 1)
        if args.videos:
            console.print("[dim]No video files found.[/dim]")
            sys.exit(0)
        console.print("[dim]No video files found — switching to photo mode.[/dim]")

    directories = [directory]
    if sys.stdin.isatty() and not ui.unattended:
        while ui.confirm_menu("Add another folder to this batch?", default_yes=False):
            extra = ui.ask("Path to additional folder", "")
            extra = ui.strip_shell_escapes(extra.strip()) if extra else ""
            if not extra:
                continue
            if not os.path.isdir(extra):
                console.print(f"  [yellow]⚠ Not a directory — ignored: {esc(extra)}[/yellow]")
                continue
            if extra in directories:
                console.print(f"  [dim]Already in batch — ignored: {esc(extra)}[/dim]")
                continue
            directories.append(extra)
            console.print(
                f"  [green]✓[/green] Added: {esc(extra)}  "
                f"[dim]({len(directories)} folder(s) in batch)[/dim]"
            )
        if len(directories) > 1:
            console.print(
                f"\n[bold]Batch:[/bold] [cyan]{len(directories)}[/cyan] folder(s) "
                f"— settings below will apply to all of them.\n"
            )

    if args.cutoff is not None:
        cutoff_year = args.cutoff
    else:
        raw = ui.ask("Skip photos dated from which year or later?", str(CONFIG["defaults"]["cutoff_year"]))
        try:
            cutoff_year = int(raw)
        except ValueError:
            cutoff_year = CONFIG["defaults"]["cutoff_year"]
            console.print(f"[dim]Invalid year — defaulting to {cutoff_year}.[/dim]")

    if args.date_confidence is not None:
        confidence_threshold = args.date_confidence
    else:
        raw = ui.ask("Date confidence threshold (1-10)", str(CONFIG["defaults"]["date_confidence"]))
        try:
            confidence_threshold = int(raw)
        except ValueError:
            confidence_threshold = CONFIG["defaults"]["date_confidence"]

    if args.xmp_only is not None:
        xmp_only = args.xmp_only
    else:
        xmp_only = ui.confirm_menu("Write metadata to XMP sidecar files only?")

    if args.geotag is not None:
        enable_geo = args.geotag
    else:
        enable_geo = ui.confirm_menu("Enable geotagging?")

    if enable_geo:
        if args.geo_confidence is not None:
            geo_confidence_threshold = args.geo_confidence
        else:
            raw = ui.ask("Location confidence threshold (1-10, higher = stricter)", str(CONFIG["defaults"]["geo_confidence"]))
            try:
                geo_confidence_threshold = max(1, min(10, int(raw)))
            except ValueError:
                geo_confidence_threshold = CONFIG["defaults"]["geo_confidence"]
    else:
        geo_confidence_threshold = 7

    if args.recursive is not None:
        recursive = args.recursive
    else:
        recursive = ui.confirm_menu("Recursively process subfolders?")

    if args.consensus is not None:
        folder_consensus = args.consensus
    else:
        folder_consensus = ui.confirm_menu("Use folder consensus year for uncertain dates?")

    if args.dry_run:
        console.print("\n[bold yellow]⚠ DRY RUN MODE — no files will be modified.[/bold yellow]\n")

    # ── Configuration summary panel ─────────────────────────────────────────
    console.rule("[dim]Configuration[/dim]")
    cfg_tbl = Table(show_header=False, box=None, padding=(0, 2))
    cfg_tbl.add_column(style="dim", width=18)
    cfg_tbl.add_column()

    folder_display = "\n".join(f"[cyan]{esc(d)}[/cyan]" for d in directories)
    cfg_tbl.add_row("Folder(s)", folder_display)
    cfg_tbl.add_row("Model", esc(vlm.MODEL_ID))
    cfg_tbl.add_row("Cutoff year", f"before {cutoff_year}")
    cfg_tbl.add_row("Date confidence", f"≥{confidence_threshold}/10")

    if enable_geo:
        cfg_tbl.add_row("Geotagging", f"[green]yes[/green]  [dim](location conf ≥{geo_confidence_threshold}/10)[/dim]")
    else:
        cfg_tbl.add_row("Geotagging", "[dim]no[/dim]")

    flags = []
    if recursive:        flags.append("recursive")
    if folder_consensus: flags.append("consensus")
    if xmp_only:         flags.append("xmp-only")
    if args.redate:      flags.append("redate")
    if args.dry_run:     flags.append("[bold yellow]DRY RUN[/bold yellow]")
    cfg_tbl.add_row("Options", "  ".join(f"[cyan]{f}[/cyan]" for f in flags) if flags else "[dim]none[/dim]")
    cfg_tbl.add_row("Tip", "type [bold]p[/bold] + Enter to pause between photos")

    console.print(Panel(
        cfg_tbl,
        title="[bold]Configuration[/bold]",
        border_style="cyan",
        padding=(0, 1),
    ))
    console.print()

    if not args.dry_run:
        for d in directories:
            if not Store.exists(d):
                continue
            with Store(d) as store:
                unfinished = store.unfinished_run()
                if not unfinished:
                    continue
                hint = f" ({esc(d)})" if len(directories) > 1 else ""
                if ui.confirm(
                    f"Found an unfinished run with {unfinished[1]} completed file(s){hint}. Resume?",
                    default_yes=True,
                ):
                    console.print(f"[dim]Resuming previous session{hint}.[/dim]\n")
                else:
                    store.abandon_unfinished()
                    console.print(f"[dim]Starting fresh for {esc(d)}.[/dim]\n")

    review_folders = []
    all_counters   = []
    for d in directories:
        review_folder, counters = pipeline.process_archive(
            d, cutoff_year=cutoff_year, confidence_threshold=confidence_threshold,
            xmp_only=xmp_only, enable_geo=enable_geo, recursive=recursive,
            folder_consensus=folder_consensus, dry_run=args.dry_run, skip_dated=not args.redate,
            geo_confidence_threshold=geo_confidence_threshold,
        )
        if review_folder:
            review_folders.append(review_folder)
        all_counters.append(counters)
        if counters.get('aborted'):
            sys.exit(1)

    if len(directories) > 1:
        combined = {
            key: sum(c.get(key, 0) for c in all_counters)
            for key in ("scanned", "aborted", *(outcome.value for outcome in Outcome))
        }
        console.print()
        pipeline.print_run_complete_panel(combined)

    if review_folders and not args.dry_run:
        total_pending = 0
        for rf in review_folders:
            with Store(rf) as store:
                total_pending += len(store.review_items("pending"))
        if total_pending:
            label = (
                f"[cyan]{total_pending}[/cyan] photo(s) need review across "
                f"[cyan]{len(review_folders)}[/cyan] folder(s)"
                if len(review_folders) > 1
                else f"[cyan]{total_pending}[/cyan] photo(s) need review"
            )
            if ui.confirm(f"{label}. Run interactive review now?"):
                for rf in review_folders:
                    if len(review_folders) > 1:
                        console.print(f"\n[bold cyan]📁 {esc(rf)}[/bold cyan]")
                    review.run_review_pass(rf, xmp_only=xmp_only)
            else:
                if len(review_folders) == 1:
                    console.print(
                        f"[dim]Run later with:[/dim] [cyan]python metadata-ai.py "
                        f"{esc(ui.quote_path(review_folders[0]))} --review[/cyan]"
                    )
                else:
                    console.print(f"[dim]Run later with --review on each folder:[/dim]")
                    for rf in review_folders:
                        console.print(
                            f"  [cyan]python metadata-ai.py {esc(ui.quote_path(rf))} --review[/cyan]"
                        )

    if any(c.get('failed') for c in all_counters):
        sys.exit(1)


def run():
    """Entry point: run :func:`main` and turn Ctrl-C into a clean exit."""
    try:
        # Show progress immediately even when the output is not a terminal.
        sys.stdout.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):
        pass
    try:
        main()
    except sqlite3.Error as e:
        console.print(f"[red]✗ Could not use the database {DB_NAME}: {esc(e)}[/red]")
        sys.exit(1)
    except KeyboardInterrupt:
        console.print("\n[yellow]Stopped.[/yellow] Photos already written are remembered — "
                      "run the same command again to continue.")
        sys.exit(130)
