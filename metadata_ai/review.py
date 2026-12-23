"""The queue of photos whose date needs a human decision."""

import os
import re
from datetime import datetime

from rich.panel import Panel

from . import dates, images, metadata, ui
from .store import Store
from .tools import render_template, xml_escape
from .ui import console, esc


def _review_html_path(folder):
    """Return the path to the review page for *folder*."""
    return os.path.join(folder, "review.html")


def make_item(path, photo):
    """Return the review queue entry for an analysed photo."""
    return {
        "folder":     os.path.basename(os.path.dirname(path)),
        "file":       os.path.basename(path),
        "path":       path,
        "raw_guess":  photo.raw_date_text or photo.found_date,
        "found_date": photo.found_date,
        "confidence": photo.confidence,
        "comment":    photo.comment or "",
        "tags":       photo.tags or "",
        "raw_date":   photo.raw_date_text or "",
        "gps":        list(photo.gps) if photo.gps else None,
        "scene":      photo.scene or "",
        "setting":    photo.setting or "",
        "flash":      photo.flash or "",
        "thumb":      images.thumbnail_data_uri(path),
    }


def write_review_page(store):
    """Write ``review.html`` if anything is, or was, up for review."""
    items = store.review_items()
    if not items:
        return
    _render_review_html(store.folder, items)
    pending = sum(1 for item in items if item["status"] == "pending")
    console.print(f"\n[cyan]📋 Review page:[/cyan] {esc(_review_html_path(store.folder))}")
    console.print(f"   [dim]{pending} pending, {len(items) - pending} already decided.[/dim]")


def _render_review_html(folder, items):
    """Regenerate the dark-mode ``review.html`` from *items*."""
    pending = [i for i in items if i["status"] == "pending"]
    applied = [i for i in items if i["status"] == "applied"]
    skipped = [i for i in items if i["status"] == "skipped"]

    def card(item):
        """Render a single photo card as an HTML snippet."""
        status_class = item["status"]
        status_label = {
            "pending": "Pending review",
            "applied": f"Applied: {item.get('decided_date', '')}",
            "skipped": "Skipped permanently",
        }[item["status"]]

        thumb_html = (
            f'<img src="{item["thumb"]}" alt="thumbnail" loading="lazy">'
            if item.get("thumb")
            else '<div class="thumb-missing">No preview</div>'
        )

        comment_html = ""
        if item.get("comment") and item["comment"] != "—":
            comment_html = (
                f'<div class="meta-row"><span class="label">Note:</span> '
                f'<span>{xml_escape(item["comment"])}</span></div>'
            )

        scene_html = ""
        if item.get("scene"):
            scene_html = f'<div class="meta-row scene">{xml_escape(item["scene"])}</div>'

        return (
            f'\n    <div class="card {status_class}">\n'
            f'      <div class="thumb">{thumb_html}</div>\n'
            f'      <div class="body">\n'
            f'        <div class="filename">{xml_escape(item["file"])}</div>\n'
            f'        <div class="folder">{xml_escape(item.get("folder", ""))}</div>\n'
            f'        {scene_html}\n'
            f'        <div class="meta-row"><span class="label">AI guess:</span> '
            f'<span class="guess">{xml_escape(item["raw_guess"])}</span></div>\n'
            f'        <div class="meta-row"><span class="label">Confidence:</span> '
            f'<span class="conf">{item["confidence"]}/10</span></div>\n'
            f'        {comment_html}\n'
            f'        <div class="status-pill {status_class}">{xml_escape(status_label)}</div>\n'
            f'      </div>\n'
            f'    </div>'
        )

    cards_html = "\n".join(card(item) for item in items)

    html = render_template(
        "review.html",
        generated=datetime.now().isoformat(timespec="seconds"),
        pending=len(pending),
        applied=len(applied),
        skipped=len(skipped),
        folder=xml_escape(ui.quote_path(folder)),
        cards=cards_html,
    )

    with open(_review_html_path(folder), "w", encoding="utf-8") as f:
        f.write(html)


def run_review_pass(folder, xmp_only=False):
    """Walk pending review items and prompt the user for a decision on each.

    Parameters
    ----------
    folder : str
        The folder a run was started on.
    xmp_only : bool, optional
        Passed through to :func:`apply_metadata` for accepted items.

    Notes
    -----
    Decisions:

    * ``a`` — accept the AI's date and write metadata immediately.
    * ``e`` — enter a different date and write metadata.
    * ``s`` — skip permanently (no metadata written).
    * ``q`` — quit; all decisions made so far are persisted.

    Each decision is saved before moving to the next photo so a ``Ctrl-C``
    at any point loses at most one decision.  The run can be resumed later
    with ``--review``.
    """
    if not Store.exists(folder):
        console.print("[yellow]No earlier run found in this folder — nothing to review.[/yellow]")
        return
    with Store(folder) as store:
        _review_items(store, folder, xmp_only)


def _review_items(store, folder, xmp_only):
    """Ask about every pending item in *store*."""
    pending = store.review_items("pending")
    if not pending:
        console.print("[dim]Nothing is waiting for review in this folder.[/dim]")
        return
    # Complete from the start: each decision is saved on its own.
    store.start_run("review")
    store.finish_run()

    total = len(pending)
    console.print(Panel.fit(
        f"[bold]Interactive Review[/bold] — [cyan]{total}[/cyan] pending photo(s)\n"
        f"[dim]Open [cyan]review.html[/cyan] in your browser to see thumbnails alongside this prompt.[/dim]\n\n"
        f"  [bold cyan]a[/bold cyan]  Accept the AI's date and write metadata\n"
        f"  [bold cyan]e[/bold cyan]  Enter a different date and write metadata\n"
        f"  [bold cyan]s[/bold cyan]  Skip permanently (no metadata written)\n"
        f"  [bold cyan]q[/bold cyan]  Quit (decisions so far are saved; resume with --review)",
        border_style="cyan",
        title="[bold]Metadata-AI[/bold]",
    ))

    decided_count = 0
    for idx, item in enumerate(pending, 1):
        console.print(f"\n[bold dim]─────────────────────────────────────────────────────[/bold dim]")
        console.print(
            f"[bold][{idx}/{total}][/bold] [cyan]{esc(item['file'])}[/cyan]  "
            f"[dim]{esc(item.get('folder', ''))}[/dim]"
        )
        if item.get("scene"):
            console.print(f"  [dim]Scene:[/dim]      {esc(item['scene'])}")
        console.print(
            f"  [dim]AI guess:[/dim]   [bold]{esc(item['raw_guess'])}[/bold]  "
            f"[yellow]({item['confidence']}/10 confidence)[/yellow]"
        )
        if item.get("comment") and item["comment"] not in ("—", ""):
            console.print(f"  [dim]Note:[/dim]       {esc(item['comment'])}")

        choice = None
        try:
            import questionary
            if ui.check_cpr():
                choice = questionary.select(
                    "Decision:",
                    choices=[
                        questionary.Choice("Accept AI's date", value="a"),
                        questionary.Choice("Enter different date", value="e"),
                        questionary.Choice("Skip permanently", value="s"),
                        questionary.Choice("Quit (save progress)", value="q"),
                    ],
                ).unsafe_ask()
        except ImportError:
            pass
        except KeyboardInterrupt:
            choice = "q"

        if choice is None:
            while True:
                try:
                    choice = console.input(
                        "  [bold]Decision[/bold] [[bold cyan]a[/bold cyan]/e/s/q]: "
                    ).strip().lower() or "a"
                except (EOFError, KeyboardInterrupt):
                    choice = "q"
                if choice in ("a", "e", "s", "q"):
                    break
                console.print("  [yellow]Please enter a, e, s, or q.[/yellow]")

        if choice == "q":
            console.print(f"\n[dim]Quitting. {decided_count}/{total} decided this session.[/dim]")
            console.print(
                f"[dim]Resume with:[/dim] [cyan]python metadata-ai.py "
                f"{esc(ui.quote_path(folder))} --review[/cyan]"
            )
            return

        if choice == "s":
            store.decide(item["path"], "skipped")
            _render_review_html(folder, store.review_items())
            console.print(f"  [dim]→ Skipped permanently.[/dim]")
            decided_count += 1
            continue

        if choice == "a":
            date_to_write = item.get("found_date") or item["raw_guess"]
            if not re.match(r'^\d{4}:\d{2}:\d{2} \d{2}:\d{2}:\d{2}$', date_to_write):
                parsed, _ = dates.parse_fuzzy_date(date_to_write)
                if not parsed:
                    console.print(
                        f"  [yellow]⚠ Could not parse '{esc(date_to_write)}' as a date "
                        f"— use \\[e] to enter one manually.[/yellow]"
                    )
                    continue
                date_to_write = parsed
        else:
            try:
                user_date = console.input(
                    "  [bold]Date[/bold] [dim](YYYY:MM:DD, YYYY, 'circa 1970s', …)[/dim]: "
                ).strip()
            except (EOFError, KeyboardInterrupt):
                continue
            if not user_date:
                console.print("  [yellow]⚠ Empty input — leaving as pending.[/yellow]")
                continue
            parsed, _ = dates.parse_fuzzy_date(user_date)
            if not parsed:
                console.print(
                    f"  [yellow]⚠ Could not parse '{esc(user_date)}' as a date "
                    f"— leaving as pending.[/yellow]"
                )
                continue
            date_to_write = parsed

        try:
            gps = tuple(item["gps"]) if item.get("gps") else None
            written = metadata.apply_metadata(
                item["path"], date_to_write,
                tags    = item.get("tags")    or None,
                comment = item.get("comment") if item.get("comment") not in ("—", "") else None,
                raw_date= item.get("raw_date") or None,
                gps     = gps,
                xmp_only= xmp_only,
                scene   = item.get("scene")   or None,
                setting = item.get("setting") or None,
                flash   = item.get("flash")   or None,
                overwrite_date = True,   # the user chose this date explicitly
                log     = store.change_log(item["path"]),
            )
            if not written:
                console.print("  [yellow]⚠ Not written — leaving as pending.[/yellow]")
                continue
            store.decide(item["path"], "applied", date_to_write)
            _render_review_html(folder, store.review_items())
            decided_count += 1
        except Exception as e:
            console.print(f"  [red]✗ Write failed: {esc(e)} — leaving as pending.[/red]")

    remaining = len(store.review_items("pending"))
    console.print(f"\n[bold dim]─────────────────────────────────────────────────────[/bold dim]")
    console.print(
        f"[bold green]✓ Review complete:[/bold green] "
        f"[cyan]{decided_count}[/cyan] decided this session"
        + (f", [yellow]{remaining}[/yellow] still pending" if remaining else "")
    )
    console.print(f"[dim]View:[/dim] {esc(_review_html_path(folder))}")
