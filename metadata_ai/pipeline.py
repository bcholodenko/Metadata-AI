"""Process folders of photos."""

import calendar
import os
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass
from datetime import datetime

from natsort import natsorted
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn
from rich.table import Table

from . import analysis, metadata, report, review, ui, vlm
from .config import EXTENSIONS
from .store import Outcome, Store
from .ui import console, esc


# One or two confident photos are not enough evidence to re-date a folder.
MIN_CONSENSUS_VOTES = 3


def apply_consensus_year(results, confidence_threshold):
    """Phase 6: Rewrite low-confidence dates to the folder's modal year.

    Parameters
    ----------
    results : list of dict
        Deferred write records collected during the folder pass.  Mutated
        in place when a majority consensus is found.
    confidence_threshold : int
        Minimum confidence for a result to contribute to the vote.

    Returns
    -------
    int or None
        The consensus year when a strict majority of at least
        :data:`MIN_CONSENSUS_VOTES` exists; ``None`` otherwise.

    Notes
    -----
    A consensus is only declared when the modal year holds a **strict
    majority** (more than 50 %) of the high-confidence votes.  A weak
    plurality (e.g. 2/8 distinct years) is treated as no consensus — the
    low-confidence photos go to the review queue rather than being silently
    force-aligned to a noisy mode.  This prevents incorrect mass-dating of
    rolls where the VLM is inconsistent across visually similar scenes.

    Implementation note: the majority test is ``votes * 2 > total`` (integer
    arithmetic).  This is equivalent to ``votes > total / 2`` but avoids
    floating-point division.  A tie (``votes * 2 == total``) is intentionally
    **not** treated as a majority — do not change ``>`` to ``>=``.
    """
    high_conf_years = [
        int(r['found_date'][:4])
        for r in results
        if r['confidence'] >= confidence_threshold
    ]
    if not high_conf_years:
        console.print(f"\n   [yellow]⚠ No high-confidence results to derive consensus year.[/yellow]")
        return None

    modal_year, votes = Counter(high_conf_years).most_common(1)[0]
    total = len(high_conf_years)

    if votes < MIN_CONSENSUS_VOTES or votes * 2 <= total:
        console.print(
            f"\n   [yellow]⚠ No clear consensus year[/yellow] "
            f"[dim](top year {modal_year} has only {votes}/{total} votes — needs a majority of at least {MIN_CONSENSUS_VOTES}). "
            f"Low-confidence photos will go to the review queue.[/dim]"
        )
        return None

    console.print(
        f"\n   [cyan]🗳 Consensus year: {modal_year}[/cyan] "
        f"[dim]({votes}/{total} high-confidence result(s))[/dim]"
    )
    for r in results:
        if r['confidence'] < confidence_threshold:
            month_day = r['found_date'][5:]
            if month_day.startswith("02:29") and not calendar.isleap(modal_year):
                month_day = "02:28" + month_day[5:]
            r['found_date'] = f"{modal_year}:{month_day}"
            console.print(f"      [dim]📅 {esc(r['file'])}: overridden to {r['found_date']} via consensus[/dim]")

    return modal_year


@dataclass(frozen=True)
class Options:
    """How to process photos.

    Attributes
    ----------
    cutoff_year : int
        Dates estimated from this year or later are not written.
    confidence_threshold : int
        Minimum confidence (1-10) to write a date without review.
    xmp_only : bool
        Write XMP sidecars only.
    enable_geo : bool
        Look up coordinates for recognised places via Nominatim.
    recursive : bool
        Include all subfolders.
    folder_consensus : bool
        Correct uncertain dates to the folder's majority year.
    dry_run : bool
        Show what would be written without writing any file.
    skip_dated : bool
        Skip photos that already have a date.  When ``False``, existing dates
        are replaced and the originals kept as backups.
    geo_confidence_threshold : int
        Minimum confidence (1-10) in a place before looking it up.
    """

    cutoff_year: int = 2010
    confidence_threshold: int = 7
    xmp_only: bool = False
    enable_geo: bool = False
    recursive: bool = False
    folder_consensus: bool = False
    dry_run: bool = False
    skip_dated: bool = True
    geo_confidence_threshold: int = 7


# How each outcome is shown in summaries, in this order.
OUTCOME_LABELS = {
    Outcome.TAGGED:  ("green", "Tagged (no date)"),
    Outcome.BACK:    ("dim", "Photo backs"),
    Outcome.DATED:   ("dim", "Already dated"),
    Outcome.DONE:    ("dim", "Done earlier"),
    Outcome.SKIPPED: ("dim", "Skipped by you"),
    Outcome.CUTOFF:  ("dim", "After cutoff"),
    Outcome.REVIEW:  ("yellow", "Review queue"),
    Outcome.NOTHING: ("red", "Nothing written"),
    Outcome.FAILED:  ("red", "Failed"),
}


class _ModelGone(Exception):
    """Raised inside a folder to stop the whole run."""


class PhotoRun:
    """One pass over a folder, or a tree of folders.

    Every file gets exactly one :class:`Outcome`, recorded in the store as
    soon as it is known, so an interrupted run continues where it stopped.
    """

    def __init__(self, options, store):
        self.options   = options
        self.store     = store
        self.outcomes  = Counter()
        self.scanned   = 0
        self.aborted   = False
        self.photos    = []                # analysed photos, for the report
        self.position  = 0                 # photos started, for "[3/40]"
        self.work_total = 1
        self._durations = deque(maxlen=5)  # recent photos, for the time left
        self._model_failures = 0           # consecutive

    def totals(self):
        """Return the outcome counts as a plain dict."""
        return {
            "scanned": self.scanned, "aborted": self.aborted,
            **{outcome.value: self.outcomes[outcome] for outcome in Outcome},
        }

    # -- folder -------------------------------------------------------------

    def process_folder(self, folder, files):
        """Process *files* (sorted names) in *folder*.

        A file is analysed in up to four steps: its back, if the next file is
        one; existing keywords; the model; and the place.  What it gets then
        depends on the date and its confidence.
        """
        folder_name = os.path.basename(folder)
        hint = "" if analysis.is_meaningful_folder_name(folder_name) else (
            "  [dim](low-signal name — not passed to VLM)[/dim]")
        console.print(f"   [bold]📁 {esc(folder_name)}[/bold]{hint}")
        console.print(f"   [dim]Archiving {len(files)} photo(s)…[/dim]\n")

        self.scanned     += len(files)
        before            = Counter(self.outcomes)
        self._backs       = set()    # files consumed as the back of another
        self._deferred    = []       # waiting for the consensus vote
        self._silent      = Counter()
        descriptions      = {}
        location_hint     = analysis.folder_hint(folder_name, "location")

        def describe(path):
            """Return the description of *path*, asking the model only once."""
            if path not in descriptions:
                descriptions[path] = ui.run_interruptible(
                    analysis.ask_description, path, location_hint, self.options.enable_geo)
            return descriptions[path]

        with Progress(
            SpinnerColumn(),
            TextColumn("[bold cyan]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]Photo {task.completed}/{task.total}"),
            TextColumn("{task.fields[eta]}"),
            console=console,
        ) as progress:
            task = progress.add_task("Analyzing", total=len(files), eta="")
            check_back = False   # was the previous file not analysed?
            for i, name in enumerate(files):
                if name not in self._backs:
                    ui.check_for_pause()
                    progress.update(task, description=f"[bold cyan]{esc(name)}[/bold cyan]")
                    try:
                        check_back = self._process_file(folder, files, i, describe, check_back)
                    except _ModelGone:
                        self.aborted = True
                        break
                progress.update(task, advance=1, eta=self._time_left())

        self._print_silent_skips()
        self._finish_deferred()
        self._print_folder_summary(len(files), self.outcomes - before)

    def _process_file(self, folder, files, i, describe, check_back):
        """Deal with one file.

        Returns ``True`` if the file was not analysed.  Its back-of-photo
        check has then not happened either, so the next file might be its back.
        """
        path = os.path.join(folder, files[i])
        skip = self._reason_to_skip(path)
        if skip:
            self._silent[skip] += 1
            self._record(path, skip)
            return True
        self._print_silent_skips()

        started = time.monotonic()
        try:
            if check_back:
                console.print(f"\n  [cyan]{esc(files[i])}[/cyan] [dim](previous photo was skipped)[/dim]")
                self._noting_backs(analysis.try_back_of_photo, folder, files, i - 1, self._backs, describe)
                if files[i] in self._backs:
                    return False

            self.position += 1
            console.print(f"\n  [bold][{self.position}/{self.work_total}][/bold] [cyan]{esc(files[i])}[/cyan]")
            o = self.options
            photo, place = self._noting_backs(
                analysis.analyze_photo, folder, files, i, self._backs, describe,
                o.cutoff_year, o.confidence_threshold, o.enable_geo, o.geo_confidence_threshold,
            )
        except vlm.ModelError as e:
            console.print(f"      [red]✗ {esc(e)}[/red]")
            self._record(path, Outcome.FAILED)
            self._model_failures += 1
            if self._model_failures >= vlm.MAX_MODEL_FAILURES:
                # A working model means the photos were the problem: carry on.
                if not vlm.model_responds():
                    raise _ModelGone from e
                self._model_failures = 0
            return True

        self._model_failures = 0
        console.print(f"   [dim]5) Writing metadata…[/dim]")
        outcome = self._decide(path, photo)
        if outcome:
            self._record(path, outcome)
        self._durations.append(time.monotonic() - started)
        self.photos.append({
            "file": files[i], "folder": os.path.basename(folder),
            "date": photo.found_date,
            "decade": int(photo.found_date[:4]) // 10 * 10 if photo.found_date else None,
            "tags": photo.tags, "scene": photo.scene, "setting": photo.setting,
            "flash": photo.flash, "geo_label": place,
        })
        return False

    def _noting_backs(self, function, folder, files, *args):
        """Call *function*, recording any file it adds to ``self._backs``."""
        known = set(self._backs)
        try:
            return function(folder, files, *args)
        finally:
            for name in self._backs - known:
                self._record(os.path.join(folder, name), Outcome.BACK)

    # -- decisions ----------------------------------------------------------

    def _reason_to_skip(self, path):
        """Return the outcome of a file that needs no analysis, or ``None``."""
        if not os.path.isfile(path):
            console.print(f"  [yellow]⚠ File no longer exists — skipping: {esc(os.path.basename(path))}[/yellow]")
            return Outcome.NOTHING
        if self.store.is_done(path):
            return Outcome.DONE
        if self.options.skip_dated and self.store.is_skipped(path):
            return Outcome.SKIPPED
        if self.options.skip_dated and metadata.has_existing_date(path):
            return Outcome.DATED
        return None

    def _decide(self, path, photo):
        """Write or queue an analysed photo.

        Returns its outcome, or ``None`` if that depends on the consensus.
        """
        if not photo.found_date:
            if not any([photo.tags, photo.scene, photo.setting, photo.flash, photo.comment, photo.gps]):
                console.print(f"      [red]✗ No date or description found — skipping.[/red]")
                return Outcome.NOTHING
            console.print(f"      [yellow]⚠ No date found — writing description/keywords only.[/yellow]")
            return self._write(path, photo, Outcome.TAGGED)

        year = int(photo.found_date[:4])
        if year >= self.options.cutoff_year:
            console.print(f"      [dim]⏭ Skipping: date {year} is {self.options.cutoff_year} or later.[/dim]")
            return Outcome.CUTOFF
        if self.options.folder_consensus:
            console.print(f"      [dim]Queued for consensus write.[/dim]")
            self._deferred.append((path, photo))
            return None
        if photo.confidence >= self.options.confidence_threshold:
            return self._write(path, photo, Outcome.WRITTEN)
        console.print(
            f"      [yellow]⚠ Low confidence ({photo.confidence}/10) — added to review queue.[/yellow]")
        return self._queue(path, photo)

    def _write(self, path, photo, outcome):
        """Write *photo*'s metadata; return *outcome*, or ``FAILED``."""
        if self.options.dry_run:
            console.print(
                f"      [dim][DRY RUN] Would write: {photo.found_date or 'no date'} "
                f"| tags: {esc(photo.tags)}[/dim]"
            )
            return outcome
        written = metadata.apply_metadata(
            path, photo.found_date,
            tags=photo.tags, comment=photo.comment, raw_date=photo.raw_date_text, gps=photo.gps,
            scene=photo.scene, setting=photo.setting, flash=photo.flash,
            xmp_only=self.options.xmp_only, overwrite_date=not self.options.skip_dated,
            log=self.store.change_log(path),
        )
        return outcome if written else Outcome.FAILED

    def _queue(self, path, photo):
        """Put *photo* in the review queue."""
        self.store.queue_review(review.make_item(path, photo))
        return Outcome.REVIEW

    def _finish_deferred(self):
        """Write or queue the photos that waited for the consensus vote."""
        if not self._deferred:
            return
        if self.aborted:
            # Vote again on the next run, with the whole folder available.
            console.print(f"  [yellow]⚠ {len(self._deferred)} photo(s) waiting for consensus were not written.[/yellow]")
            for path, _ in self._deferred:
                self._record(path, Outcome.FAILED)
            return
        threshold = self.options.confidence_threshold
        votes = [
            {"file": os.path.basename(path), "found_date": photo.found_date, "confidence": photo.confidence}
            for path, photo in self._deferred
        ]
        agreed = apply_consensus_year(votes, threshold) is not None
        for (path, photo), vote in zip(self._deferred, votes):
            photo.found_date = vote["found_date"]
            if agreed or photo.confidence >= threshold:
                outcome = self._write(path, photo, Outcome.WRITTEN)
            else:
                outcome = self._queue(path, photo)
            self._record(path, outcome)

    def _record(self, path, outcome):
        """Count *outcome* and save it."""
        self.outcomes[outcome] += 1
        if outcome not in (Outcome.DONE, Outcome.DATED, Outcome.SKIPPED):
            self.store.record(path, outcome)

    # -- screen -------------------------------------------------------------

    def _time_left(self):
        """Return the estimated time left as text, or ``""``."""
        remaining = self.work_total - self.position
        if len(self._durations) < 3 or remaining <= 0:
            return ""
        average = sum(self._durations) / len(self._durations)
        return f"[dim]{ui.format_eta(average * remaining)} remaining[/dim]"

    def _print_silent_skips(self):
        """Summarise files skipped since the last photo in one line."""
        words = {
            Outcome.DONE: "already processed", Outcome.DATED: "already dated",
            Outcome.SKIPPED: "skipped in review",
        }
        parts = [f"{self._silent[o]} {text}" for o, text in words.items() if self._silent[o]]
        if parts:
            console.print(f"  [dim]⏩ Skipped {' + '.join(parts)}.[/dim]")
        self._silent.clear()

    def _print_folder_summary(self, total, outcomes):
        """Print one line about the folder just finished."""
        parts = [f"[bold green]{outcomes[Outcome.WRITTEN]} dated[/bold green]  of {total} scanned"]
        for outcome, (style, label) in OUTCOME_LABELS.items():
            if outcomes[outcome]:
                note = " (use --redate to include)" if outcome is Outcome.DATED else ""
                parts.append(f"[{style}]{outcomes[outcome]} {label.lower()}{note}[/{style}]")
        console.print(f"\n  {' · '.join(parts)}")


def print_run_complete_panel(totals):
    """Show the totals of a run, and what to do if it did not finish."""
    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column(style="dim", width=20)
    table.add_column()
    table.add_row("Total scanned", str(totals["scanned"]))
    table.add_row("[green]Date written[/green]", f"[green]{totals['date_written']}[/green]")
    for outcome, (style, label) in OUTCOME_LABELS.items():
        if totals.get(outcome.value):
            table.add_row(f"[{style}]{label}[/{style}]", f"[{style}]{totals[outcome.value]}[/{style}]")
    if totals["aborted"]:
        console.print(Panel(table, title="[bold]Run Stopped[/bold]", border_style="red"))
        console.print(
            "[red]✗ The model stopped responding.[/red] Progress is saved — "
            "run the same command again to continue."
        )
        return
    console.print(Panel(table, title="[bold]Run Complete[/bold]", border_style="cyan"))
    if totals["failed"]:
        console.print("[dim]Failed photos will be retried if you resume with the same command.[/dim]")


def photo_files(folder):
    """Return the names of the photos in *folder*, in natural order."""
    return natsorted(
        name for name in os.listdir(folder)
        if name.lower().endswith(EXTENSIONS) and os.path.isfile(os.path.join(folder, name))
    )


def _folders(root):
    """Yield *root* and its subfolders, noticing ones created meanwhile."""
    seen = set()
    while True:
        for folder, subfolders, _ in os.walk(root):
            subfolders.sort()
            if folder not in seen:
                break
        else:
            return
        seen.add(folder)
        yield folder


def _print_start_panel(folder, options):
    """Show the settings of a run that is about to start."""
    flags = [name for name, on in (
        ("recursive", options.recursive), ("geotag", options.enable_geo),
        ("consensus", options.folder_consensus), ("xmp-only", options.xmp_only),
        ("DRY RUN", options.dry_run), ("redate", not options.skip_dated),
    ) if on]
    flags_str = "  ".join(f"[cyan]{f}[/cyan]" for f in flags) if flags else "[dim]none[/dim]"
    geo_line  = f"\n[dim]Geo conf:[/dim]   ≥{options.geo_confidence_threshold}/10" if options.enable_geo else ""
    console.print(Panel.fit(
        f"[bold]Metadata-AI[/bold]\n\n"
        f"[dim]Folder:[/dim]     {esc(folder)}\n"
        f"[dim]Model:[/dim]      {esc(vlm.MODEL_ID)}\n"
        f"[dim]Cutoff:[/dim]     before {options.cutoff_year}\n"
        f"[dim]Date conf:[/dim]   ≥{options.confidence_threshold}/10"
        f"{geo_line}\n"
        f"[dim]Options:[/dim]    {flags_str}\n"
        f"[dim]Tip:[/dim]        type [bold]p[/bold] + Enter to pause between photos",
        border_style="cyan",
        title="[bold]Metadata-AI[/bold]",
    ))


def process_archive(folder, files=None, **options):
    """Process the photos in *folder*.

    Parameters
    ----------
    folder : str
        Directory to process.  Its database is kept here too.
    files : list of str, optional
        Process only these names instead of the whole folder.
    **options
        See :class:`Options`.

    Returns
    -------
    review_folder : str or None
        *folder* if photos are waiting for review; ``None`` otherwise.
    totals : dict
        The number of files per :class:`Outcome` value, plus ``scanned`` and
        ``aborted``.  Empty if *folder* does not exist.
    """
    options = Options(**options)
    if not os.path.isdir(folder):
        console.print(f"[red]Directory not found: {esc(folder)}[/red]")
        return None, {}

    settings = {**asdict(options), "model": vlm.MODEL_ID}
    started, clock = datetime.now(), time.monotonic()
    ui.start_pause_listener()
    _print_start_panel(folder, options)

    try:
        with Store(folder, in_memory=options.dry_run) as store:
            # A few named files are a job of their own, not part of a resumed run.
            store.start_run("photos" if files is None else "selection", settings)
            run = PhotoRun(options, store)

            if files is not None:
                run.work_total = len(files)
                run.process_folder(folder, files)
            else:
                count = sum(
                    name.lower().endswith(EXTENSIONS)
                    for root, _, names in os.walk(folder) if options.recursive or root == folder
                    for name in names
                )
                run.work_total = max(count - store.done_count(), 1)
                if options.recursive:
                    console.print(f"\n[bold]📂 {count} files across all subfolders[/bold]")
                for subfolder in _folders(folder) if options.recursive else [folder]:
                    try:
                        names = photo_files(subfolder)
                    except OSError as e:
                        console.print(f"  [yellow]⚠ Cannot read {esc(subfolder)} ({esc(e)}) — skipping.[/yellow]")
                        continue
                    if names:
                        if options.recursive:
                            console.print(f"\n[bold cyan]📁 {esc(subfolder)}[/bold cyan]")
                        run.process_folder(subfolder, names)
                    if run.aborted:
                        break

            totals = run.totals()
            print_run_complete_panel(totals)
            if options.dry_run:
                console.print("\n[dim]Dry run — no files were written.[/dim]")
                return None, totals

            if not (totals["failed"] or run.aborted) or files is not None:
                store.finish_run()
            review.write_review_page(store)
            if files is not None:
                return (folder if store.review_items("pending") else None), totals
            report.write_run_report(folder, {
                "model": vlm.MODEL_ID, "settings": settings, "photos": run.photos, "totals": totals,
                "started": started.isoformat(timespec="seconds"),
                "finished": datetime.now().isoformat(timespec="seconds"),
                "duration_seconds": int(time.monotonic() - clock),
            })
            return (folder if store.review_items("pending") else None), totals
    finally:
        ui.stop_pause_listener()
