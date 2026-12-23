"""The database that remembers a folder's runs, review queue and changes.

One SQLite file, ``.metadata-ai.db``, is kept in the folder a run was started
on.  Paths are stored relative to that folder, so it can be moved or renamed.
"""

import enum
import json
import os
import sqlite3
from datetime import datetime

DB_NAME = ".metadata-ai.db"

SCHEMA = """
CREATE TABLE runs (
    id       INTEGER PRIMARY KEY,
    kind     TEXT NOT NULL,              -- photos, review or videos
    started  TEXT NOT NULL,
    settings TEXT,                       -- JSON; NULL if unknown
    complete INTEGER NOT NULL DEFAULT 0  -- 0: can be resumed
);
CREATE TABLE results (
    run_id  INTEGER NOT NULL REFERENCES runs(id),
    path    TEXT NOT NULL,
    outcome TEXT NOT NULL,
    PRIMARY KEY (run_id, path)
);
CREATE TABLE review (
    path         TEXT PRIMARY KEY,
    status       TEXT NOT NULL,          -- pending, applied or skipped
    decided_date TEXT,
    item         TEXT NOT NULL           -- JSON
);
CREATE TABLE changes (
    id      INTEGER PRIMARY KEY,
    run_id  INTEGER NOT NULL REFERENCES runs(id),
    photo   TEXT NOT NULL,
    target  TEXT NOT NULL,               -- the file written: photo or sidecar
    kind    TEXT NOT NULL,               -- which tags were recorded, and how
    created INTEGER NOT NULL,            -- 1: target did not exist before
    before  TEXT NOT NULL,               -- JSON
    after   TEXT,                        -- JSON; NULL if the write was cut short
    sha256  TEXT,
    undone  INTEGER NOT NULL DEFAULT 0
);
PRAGMA user_version = 1;
"""


class Outcome(str, enum.Enum):
    """What happened to one file.  Every file scanned gets exactly one."""

    WRITTEN = "date_written"
    TAGGED  = "tagged_no_date"     # description or keywords only
    REVIEW  = "reviewed"           # waiting in the review queue
    CUTOFF  = "cutoff_skip"        # estimated at or after the cutoff year
    NOTHING = "nothing_written"    # the model had nothing to say
    BACK    = "backs"              # the back of the photo before it
    DATED   = "already_dated"      # had a date before the run
    SKIPPED = "skipped_by_user"    # skipped permanently in review
    DONE    = "already_done"       # finished before the run was interrupted
    FAILED  = "failed"             # model or write error; retried on resume


# Kept on resume whatever the settings are, and only if they are unchanged.
_FINAL            = (Outcome.WRITTEN, Outcome.TAGGED, Outcome.BACK)
_FINAL_IF_SAME    = (Outcome.REVIEW, Outcome.CUTOFF)
_RESULT_SETTINGS  = ("cutoff_year", "confidence_threshold", "geo_confidence_threshold", "enable_geo", "model")


class Store:
    """Access to one folder's database.

    With *in_memory*, nothing touches the disk and earlier runs are invisible:
    this is what a dry run uses.
    """

    def __init__(self, folder, in_memory=False):
        self.folder = os.path.abspath(folder)
        self.run_id = None
        self._done  = set()
        path        = ":memory:" if in_memory else self.path_for(folder)
        is_new      = in_memory or not os.path.exists(path)
        # isolation_level=None: every statement is saved at once, so an
        # interruption never loses more than the photo being processed.
        self._db = sqlite3.connect(path, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        if is_new or not self._db.execute("PRAGMA user_version").fetchone()[0]:
            self._db.executescript(f"BEGIN; {SCHEMA} COMMIT;")
            if not in_memory:
                self._import_old_files()

    @staticmethod
    def path_for(folder):
        """Return where *folder*'s database is, or would be."""
        return os.path.join(folder, DB_NAME)

    @classmethod
    def exists(cls, folder):
        """Return ``True`` if *folder* has a database or files to import."""
        names = (DB_NAME, "review.json", ".metadata-ai-progress")
        return any(os.path.exists(os.path.join(folder, name)) for name in names)

    def close(self):
        """Close the database."""
        self._db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _rel(self, path):
        return os.path.relpath(os.path.abspath(path), self.folder)

    def _abs(self, path):
        return os.path.normpath(os.path.join(self.folder, path))

    # -- runs ---------------------------------------------------------------

    def unfinished_run(self):
        """Return ``(run_id, files_done)`` of a run to resume, or ``None``."""
        run = self._db.execute(
            "SELECT id FROM runs WHERE kind = 'photos' AND NOT complete ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if not run:
            return None
        done = self._db.execute(
            "SELECT count(*) FROM results WHERE run_id = ? AND outcome != ?", (run["id"], Outcome.FAILED),
        ).fetchone()[0]
        return run["id"], done

    def abandon_unfinished(self):
        """Make sure no earlier run is resumed."""
        self._db.execute("UPDATE runs SET complete = 1 WHERE kind = 'photos'")

    def start_run(self, kind, settings=None, resume=True):
        """Begin a run, continuing an unfinished one when *resume* is set."""
        unfinished = self.unfinished_run() if kind == "photos" and resume else None
        if unfinished:
            self.run_id = unfinished[0]
            old  = self._db.execute("SELECT settings FROM runs WHERE id = ?", (self.run_id,)).fetchone()[0]
            old  = json.loads(old or "null") or {}   # unknown for an imported run
            same = all(old.get(k) == (settings or {}).get(k) for k in _RESULT_SETTINGS)
            keep = _FINAL + (_FINAL_IF_SAME if same else ())
            self._done = {
                row["path"] for row in self._db.execute(
                    "SELECT path, outcome FROM results WHERE run_id = ?", (self.run_id,))
                if row["outcome"] in keep
            }
            self._db.execute("UPDATE runs SET settings = ? WHERE id = ?", (json.dumps(settings), self.run_id))
        else:
            self._done  = set()
            self.run_id = self._db.execute(
                "INSERT INTO runs (kind, started, settings) VALUES (?, ?, ?)",
                (kind, datetime.now().isoformat(timespec="seconds"), json.dumps(settings)),
            ).lastrowid
        return self.run_id

    def finish_run(self):
        """Mark the current run as complete, so it is not resumed."""
        self._db.execute("UPDATE runs SET complete = 1 WHERE id = ?", (self.run_id,))

    def is_done(self, path):
        """Return ``True`` if the run being resumed already dealt with *path*."""
        return self._rel(path) in self._done

    def done_count(self):
        """Return how many files the run being resumed already dealt with."""
        return len(self._done)

    def record(self, path, outcome):
        """Save what happened to *path* in the current run."""
        self._db.execute(
            "INSERT OR REPLACE INTO results (run_id, path, outcome) VALUES (?, ?, ?)",
            (self.run_id, self._rel(path), outcome.value),
        )
        if outcome in (Outcome.WRITTEN, Outcome.BACK):
            self._db.execute(
                "DELETE FROM review WHERE path = ? AND status = 'pending'", (self._rel(path),))

    # -- review -------------------------------------------------------------

    def queue_review(self, item):
        """Add or refresh a photo waiting for a decision."""
        self._db.execute(
            "INSERT INTO review (path, status, item) VALUES (?, 'pending', ?) "
            "ON CONFLICT (path) DO UPDATE SET status = 'pending', decided_date = NULL, item = excluded.item",
            (self._rel(item["path"]), json.dumps(item, ensure_ascii=False)),
        )

    def review_items(self, status=None):
        """Return the review queue, oldest first, optionally of one *status*."""
        return [
            {
                **json.loads(row["item"]), "path": self._abs(row["path"]),
                "status": row["status"], "decided_date": row["decided_date"],
            }
            for row in self._db.execute("SELECT * FROM review ORDER BY rowid")
            if status in (None, row["status"])
        ]

    def decide(self, path, status, decided_date=None):
        """Save the user's decision about *path*."""
        self._db.execute(
            "UPDATE review SET status = ?, decided_date = ? WHERE path = ?",
            (status, decided_date, self._rel(path)),
        )

    def is_skipped(self, path):
        """Return ``True`` if the user skipped *path* permanently."""
        row = self._db.execute("SELECT status FROM review WHERE path = ?", (self._rel(path),)).fetchone()
        return bool(row and row["status"] == "skipped")

    # -- undo log -----------------------------------------------------------

    def change_log(self, photo):
        """Return the object that logs writes made on behalf of *photo*."""
        return _ChangeLog(self._db, self.run_id, self._rel(photo), self._rel)

    def last_changes(self):
        """Return ``(run, changes)`` of the newest run not undone yet.

        *changes* is newest first; both are ``None`` if nothing is left.
        """
        run = self._db.execute(
            "SELECT * FROM runs WHERE id = (SELECT max(run_id) FROM changes WHERE NOT undone)"
        ).fetchone()
        if not run:
            return None, None
        rows = self._db.execute(
            "SELECT * FROM changes WHERE run_id = ? AND NOT undone ORDER BY id DESC", (run["id"],))
        return dict(run), [
            {
                **dict(row), "photo": self._abs(row["photo"]), "target": self._abs(row["target"]),
                "before": json.loads(row["before"]), "after": json.loads(row["after"]) if row["after"] else None,
            }
            for row in rows
        ]

    def mark_undone(self, change):
        """Record that *change* was reverted, so its photo is open again."""
        photo = self._rel(change["photo"])
        self._db.execute("UPDATE changes SET undone = 1 WHERE id = ?", (change["id"],))
        self._db.execute("DELETE FROM results WHERE path = ?", (photo,))
        self._db.execute(
            "UPDATE review SET status = 'pending', decided_date = NULL WHERE path = ? AND status = 'applied'",
            (photo,),
        )

    # -- earlier versions ---------------------------------------------------

    def _import_old_files(self):
        """Take over the progress and review files of earlier versions."""
        try:
            with open(os.path.join(self.folder, "review.json"), encoding="utf-8") as f:
                items = json.load(f)["items"]
            for item in items:
                self.queue_review(item)
                self.decide(item["path"], item["status"], item.get("decided_date"))
        except (OSError, ValueError, KeyError, TypeError):
            pass

        progress = os.path.join(self.folder, ".metadata-ai-progress")
        if os.path.exists(progress):
            with open(progress, encoding="utf-8") as f:
                paths = [line.strip() for line in f if line.strip()]
            self.start_run("photos")
            for path in paths:
                self.record(path, Outcome.WRITTEN)
            os.remove(progress)


class _ChangeLog:
    """Writes one photo's changes to the undo log.

    A change is saved *before* the file is touched, so even a write that is
    cut short can be undone.
    """

    def __init__(self, db, run_id, photo, rel):
        self._db, self._run_id, self._photo, self._rel = db, run_id, photo, rel

    def start(self, target, kind, before, created=False):
        """Log that *target* is about to be written; return the change's id."""
        return self._db.execute(
            "INSERT INTO changes (run_id, photo, target, kind, created, before) VALUES (?, ?, ?, ?, ?, ?)",
            (self._run_id, self._photo, self._rel(target), kind, int(created), json.dumps(before)),
        ).lastrowid

    def finish(self, change_id, after, sha256=None):
        """Log the state after a successful write."""
        self._db.execute(
            "UPDATE changes SET after = ?, sha256 = ? WHERE id = ?", (json.dumps(after), sha256, change_id))

    def cancel(self, change_id):
        """Forget a write that failed without changing anything."""
        self._db.execute("DELETE FROM changes WHERE id = ?", (change_id,))
