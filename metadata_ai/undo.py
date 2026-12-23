"""Take back what a run wrote."""

import os

from . import metadata, video
from .store import Store
from .ui import confirm, console, esc


def undo_change(change):
    """Revert one logged change; return ``(ok, message)``.

    Tags edited by someone else since the run are left as they are.
    """
    target = change["target"]
    if not os.path.exists(target):
        # A sidecar that is gone needs no undoing; a photo that is gone cannot be.
        return bool(change["created"]), "file no longer exists"
    try:
        if change["created"] and metadata.file_hash(target) == change["sha256"]:
            os.remove(target)
            return True, "removed"
        if change["kind"] == "ffmpeg":
            kept = video.undo_ffmpeg(change)
        else:
            kept = metadata.undo_tags(change)
    except Exception as e:
        return False, str(e)
    if kept:
        return True, f"restored, except for later edits to {', '.join(kept)}"
    return True, "restored"


def run_undo(folder, dry_run=False):
    """Revert the most recent run in *folder* that is not undone yet.

    Returns ``True`` unless something could not be reverted.
    """
    if not Store.exists(folder):
        console.print("[yellow]No earlier run found in this folder — nothing to undo.[/yellow]")
        return True

    with Store(folder) as store:
        run, changes = store.last_changes()
        if not run:
            console.print("[yellow]Nothing left to undo in this folder.[/yellow]")
            return True

        started = run["started"].replace("T", " ")
        console.print(
            f"[bold]Last run:[/bold] {run['kind']}, started {started}, "
            f"[cyan]{len(changes)}[/cyan] file(s) changed"
        )
        if dry_run:
            for change in changes:
                console.print(f"  [dim]Would restore {esc(os.path.relpath(change['target'], store.folder))}[/dim]")
            return True
        if not confirm("Undo these changes?", default_yes=True):
            return True

        failed = 0
        for change in changes:
            ok, message = undo_change(change)
            mark = "[bold green]✓[/bold green]" if ok else "[red]✗[/red]"
            console.print(f"  {mark} {esc(os.path.relpath(change['target'], store.folder))} [dim]{esc(message)}[/dim]")
            if ok:
                store.mark_undone(change)
            else:
                failed += 1
        # What is left of the run must not be resumed as if nothing happened.
        store.abandon_unfinished()

    console.print(f"\n[bold green]{len(changes) - failed} restored[/bold green]"
                  + (f", [red]{failed} failed[/red]" if failed else ""))
    return not failed
