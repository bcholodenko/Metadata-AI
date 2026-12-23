"""Dates must be real, and totals must match what actually happened."""
import json
import os
import shutil
import subprocess
import sys

import pytest
from PIL import Image

from conftest import ROOT
from test_data_safety import DATE, make, read

needs_exiftool = pytest.mark.skipif(not shutil.which("exiftool"), reason="needs ExifTool")


# -- configuration -----------------------------------------------------------

def test_shipped_config_name_is_read(app, tmp_path):
    (tmp_path / "configuration.json").write_text('{"defaults": {"cutoff_year": 1990}}')
    cfg = app.config.load_config(str(tmp_path))
    assert cfg["defaults"]["cutoff_year"] == 1990
    assert cfg["defaults"]["date_confidence"] == 7
    # A config.json made to work around the old name keeps winning.
    (tmp_path / "config.json").write_text('{"defaults": {"cutoff_year": 1980}}')
    assert app.config.load_config(str(tmp_path))["defaults"]["cutoff_year"] == 1980


# -- date parsing ------------------------------------------------------------

@pytest.mark.parametrize("text, date, keeps_raw", [
    ("1975:06:14", "1975:06:14", False),
    ("1975-6-4", "1975:06:04", False),
    ("1975:06", "1975:06:01", True),
    ("6/1975", "1975:06:01", True),
    ("June 1975", "1975:06:01", True),
    ("circa Sept. 1975", "1975:09:01", True),
    ("June 14th, 1975", "1975:06:14", False),
    ("14 June 1975", "1975:06:14", False),
    ("06/14/1975", "1975:06:14", False),
    ("14.6.1975", "1975:06:14", False),
    ("06/07/1975", "1975:01:01", True),      # June 7 or July 6: keep the year only
    ("1975:13:45", "1975:01:01", True),
    ("1975:02:31", "1975:02:01", True),
    ("1975:00:00", "1975:01:01", True),
    ("1975", "1975:01:01", False),
    ("1970s", "1970:01:01", True),
    ("mid-1970s", "1975:01:01", True),
    ("circa 1965", "1965:01:01", True),
    ("1992-93", "1992:01:01", False),
    ("Kodak 4521 1975", "1975:01:01", False),
])
def test_dates(app, text, date, keeps_raw):
    assert app.dates.parse_fuzzy_date(text) == (f"{date} 12:00:00", text if keeps_raw else None)


@pytest.mark.parametrize("text", ["", None, "none", "unknown", "cannot tell", "Kodak 4521", "9999:01:01", "4520s"])
def test_not_dates(app, text):
    assert app.dates.parse_fuzzy_date(text) == (None, None)


def test_model_is_only_asked_about_text_with_digits(app, monkeypatch):
    asked = []
    monkeypatch.setattr(app.dates, "normalize_date_with_model", lambda t: asked.append(t) or "1950:01:01 12:00:00")
    app.dates.parse_fuzzy_date("none")
    app.dates.parse_fuzzy_date("iphone 6", use_model=False)
    assert asked == []
    assert app.dates.parse_fuzzy_date("'50 or so")[0] == "1950:01:01 12:00:00"


@needs_exiftool
def test_undated_back_does_not_date_the_front(app, tmp_path, monkeypatch):
    make(tmp_path / "1.jpg"), make(tmp_path / "2.jpg")
    app.backs = {"2.jpg"}
    original = app.vlm.ask_fields
    monkeypatch.setattr(app.vlm, "ask_fields", lambda *a, **k: {
        key: "" if key == "back_date" else value for key, value in original(*a, **k).items()})
    monkeypatch.setattr(app.dates, "normalize_date_with_model", lambda t: "1950:01:01 12:00:00")
    app.pipeline.process_archive(str(tmp_path))
    assert read(tmp_path / "1.jpg")["DateTimeOriginal"] == DATE


def unfinished(app, folder):
    """Return how many files are done in the run to resume, or None."""
    with app.store.Store(str(folder)) as store:
        run = store.unfinished_run()
        return run and run[1]


# -- failures ----------------------------------------------------------------

@needs_exiftool
@pytest.mark.parametrize("recursive", [False, True])
@pytest.mark.parametrize("consensus", [False, True])
def test_failed_write_is_reported_and_retried(app, tmp_path, monkeypatch, recursive, consensus):
    for n in "123":
        make(tmp_path / f"{n}.jpg")
    real = app.metadata._write_embedded

    def broken(path, *args):
        if path.endswith("2.jpg"):
            raise OSError("disk full")
        real(path, *args)
    monkeypatch.setattr(app.metadata, "_write_embedded", broken)
    _, totals = app.pipeline.process_archive(str(tmp_path), recursive=recursive, folder_consensus=consensus)
    assert totals["date_written"] == 2 and totals["failed"] == 1
    assert unfinished(app, tmp_path) == 2

    monkeypatch.setattr(app.metadata, "_write_embedded", real)
    _, totals = app.pipeline.process_archive(str(tmp_path), recursive=recursive, folder_consensus=consensus)
    assert totals["date_written"] == 1 and totals["failed"] == 0
    assert unfinished(app, tmp_path) is None


def test_failed_review_write_stays_pending(app, tmp_path, monkeypatch):
    p = tmp_path / "a.jpg"
    Image.new("RGB", (9, 9)).save(p)
    with app.store.Store(str(tmp_path)) as store:
        store.queue_review({"path": str(p), "file": "a.jpg", "raw_guess": "1962",
                            "found_date": "1962:01:01 12:00:00", "confidence": 3})
    monkeypatch.setattr(app.ui, "check_cpr", lambda: False)
    monkeypatch.setattr(app.ui.console, "input", lambda *a: "a")
    monkeypatch.setattr(app.metadata, "apply_metadata", lambda *a, **k: False)
    app.review.run_review_pass(str(tmp_path))
    with app.store.Store(str(tmp_path)) as store:
        assert len(store.review_items("pending")) == 1


def fail_for(app, monkeypatch, names, model_up):
    original = app.vlm.ask_fields

    def ask(prompt, fields, path=None, **kw):
        if os.path.basename(path) in names:
            app.asked.append(os.path.basename(path))
            raise app.vlm.ModelError("boom")
        return original(prompt, fields, path, **kw)
    monkeypatch.setattr(app.vlm, "ask_fields", ask)
    monkeypatch.setattr(app.vlm, "model_responds", lambda: model_up)


@needs_exiftool
@pytest.mark.parametrize("recursive", [False, True])
def test_stops_when_model_goes_away_then_resumes(app, tmp_path, monkeypatch, recursive):
    for n in range(1, 8):
        make(tmp_path / f"{n}.jpg")
    with monkeypatch.context() as m:
        fail_for(app, m, {f"{n}.jpg" for n in range(3, 8)}, model_up=False)
        _, totals = app.pipeline.process_archive(str(tmp_path), recursive=recursive)
    # 2 fails too: checking whether 3 is its back needs the model.
    assert totals["aborted"] and totals["date_written"] == 1 and totals["failed"] == 3
    assert "5.jpg" not in app.asked
    assert unfinished(app, tmp_path) == 1

    _, totals = app.pipeline.process_archive(str(tmp_path), recursive=recursive)
    assert totals["date_written"] == 6 and not totals["aborted"]


@needs_exiftool
def test_bad_photos_do_not_stop_a_working_model(app, tmp_path, monkeypatch):
    for n in range(1, 8):
        make(tmp_path / f"{n}.jpg")
    fail_for(app, monkeypatch, {"2.jpg", "3.jpg", "4.jpg"}, model_up=True)
    _, totals = app.pipeline.process_archive(str(tmp_path))
    assert not totals["aborted"]
    assert totals["failed"] == 4 and totals["date_written"] == 3


@needs_exiftool
def test_back_is_not_a_photo_when_its_front_failed(app, tmp_path, monkeypatch):
    make(tmp_path / "1.jpg"), make(tmp_path / "2.jpg")
    app.backs = {"2.jpg"}
    fail_for(app, monkeypatch, {"1.jpg"}, model_up=True)
    _, totals = app.pipeline.process_archive(str(tmp_path))
    assert totals["failed"] == 1 and totals["backs"] == 1 and totals["date_written"] == 0


# -- consensus and review ----------------------------------------------------

def votes(app, *items):
    results = [{"file": "x", "found_date": d, "confidence": c} for d, c in items]
    return app.pipeline.apply_consensus_year(results, 7), results


def test_consensus_needs_three_votes(app):
    good, weak = ("1962:05:05 12:00:00", 9), ("1950:02:29 12:00:00", 2)
    assert votes(app, good, weak)[0] is None
    assert votes(app, good, good, weak)[0] is None
    year, results = votes(app, good, good, good, weak)
    assert year == 1962
    assert results[-1]["found_date"] == "1962:02:28 12:00:00"   # 1962 has no Feb 29


@needs_exiftool
def test_permanent_skip_is_respected(app, tmp_path):
    for n in "ab":
        make(tmp_path / f"{n}.jpg")
    app.pipeline.process_archive(str(tmp_path), confidence_threshold=10)
    with app.store.Store(str(tmp_path)) as store:
        assert len(store.review_items("pending")) == 2
        store.decide(str(tmp_path / "a.jpg"), "skipped")
    app.asked.clear()
    _, totals = app.pipeline.process_archive(str(tmp_path))
    assert totals["skipped_by_user"] == 1 and totals["date_written"] == 1
    assert "a.jpg" not in app.asked
    with app.store.Store(str(tmp_path)) as store:
        assert not store.review_items("pending")     # b was dated, so it is no longer waiting
    _, totals = app.pipeline.process_archive(str(tmp_path), skip_dated=False)
    assert totals["date_written"] == 2


@pytest.mark.parametrize("recursive", [False, True])
@pytest.mark.parametrize("threshold", [7, 10])
def test_dry_run_writes_nothing(app, tmp_path, recursive, threshold):
    p = tmp_path / "a.jpg"
    Image.new("RGB", (9, 9)).save(p)
    before = p.read_bytes()
    app.pipeline.process_archive(str(tmp_path), dry_run=True, recursive=recursive, confidence_threshold=threshold)
    assert os.listdir(tmp_path) == ["a.jpg"] and p.read_bytes() == before


# -- command line against a fake LM Studio -----------------------------------

def cli(tmp_path, port, *args, wait=True, stdin=subprocess.DEVNULL, timeout=120):
    home = tmp_path / "app"
    home.mkdir(exist_ok=True)
    shutil.copy(ROOT / "metadata-ai.py", home)
    shutil.copytree(ROOT / "metadata_ai", home / "metadata_ai", dirs_exist_ok=True)
    (home / "configuration.json").write_text(json.dumps(
        {"lm_studio": {"url": f"http://127.0.0.1:{port}/v1", "model": "fake"}}))
    process = subprocess.Popen(
        [sys.executable, str(home / "metadata-ai.py"), *map(str, args)],
        stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        env=dict(os.environ, NO_PROXY="127.0.0.1", no_proxy="127.0.0.1", COLUMNS="200"),
    )
    if not wait:
        return process
    try:
        out, err = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        raise
    return subprocess.CompletedProcess(process.args, process.returncode, out, err)


@needs_exiftool
def test_cli_folder_and_single_file(tmp_path, server):
    photos = tmp_path / "photos"
    photos.mkdir()
    a, b = make(photos / "a.jpg"), make(photos / "b.jpg")
    port = server.server_address[1]
    assert cli(tmp_path, port, a).returncode == 0
    result = cli(tmp_path, port, photos)
    assert result.returncode == 0, result.stdout + result.stderr
    assert read(a)["DateTimeOriginal"] == read(b)["DateTimeOriginal"] == DATE
    assert {request["model"] for request in server.requests} == {"fake"}
    assert len(server.requests) == 4   # two per photo


def test_cli_stops_at_once_without_a_server(tmp_path, server):
    photos = tmp_path / "photos"
    photos.mkdir()
    Image.new("RGB", (9, 9)).save(photos / "a.jpg")
    server.shutdown()
    server.server_close()
    result = cli(tmp_path, server.server_address[1], photos)
    assert result.returncode == 1 and "Cannot reach LM Studio" in result.stdout
    assert os.listdir(photos) == ["a.jpg"]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_cli_video_dry_run(tmp_path, server):
    folder = tmp_path / "videos"
    folder.mkdir()
    v = folder / "v.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=d=3", str(v)], check=True)
    before = v.read_bytes()
    result = cli(tmp_path, server.server_address[1], v, "--dry-run", "--video-interval", "1")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1975" in result.stdout
    assert v.read_bytes() == before and os.listdir(folder) == ["v.mp4"]
