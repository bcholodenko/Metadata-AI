"""The database: outcomes, resuming, importing old files, and undo."""
import json
import os
import shutil
import subprocess

import pytest
from PIL import Image

from test_data_safety import DATE, LIGHTROOM, META, make, make_video, needs_ffmpeg, read
from test_results import cli, fail_for, unfinished

needs_exiftool = pytest.mark.skipif(not shutil.which("exiftool"), reason="needs ExifTool")


def undo(app, monkeypatch, folder, **kw):
    monkeypatch.setattr(app.ui, "unattended", True)
    return app.undo.run_undo(str(folder), **kw)


def tags(app, path, kind="photo"):
    return app.metadata.tracked_tags(str(path), kind)


# -- outcomes and resuming ---------------------------------------------------

@needs_exiftool
@pytest.mark.parametrize("recursive", [False, True])
@pytest.mark.parametrize("consensus", [False, True])
def test_every_file_gets_one_outcome(app, tmp_path, monkeypatch, recursive, consensus):
    for n in "1234567":
        make(tmp_path / f"{n}.jpg", *(["-DateTimeOriginal=2015:01:01 00:00:00"] if n == "5" else []))
    app.backs = {"2.jpg"}
    fail_for(app, monkeypatch, {"7.jpg"}, model_up=True)
    _, totals = app.pipeline.process_archive(str(tmp_path), recursive=recursive, folder_consensus=consensus)
    counts = {o.value: totals[o.value] for o in app.store.Outcome}
    assert sum(counts.values()) == totals["scanned"] == 7
    # 6 fails with 7, because 7 might have been its back.
    assert {k: v for k, v in counts.items() if v} == {
        "date_written": 3, "backs": 1, "already_dated": 1, "failed": 2}


@needs_exiftool
def test_queue_is_saved_when_interrupted_and_not_redone(app, tmp_path, monkeypatch):
    for n in "123":
        make(tmp_path / f"{n}.jpg")
    original = app.vlm.ask_fields

    def interrupt(prompt, fields, path=None, **kw):
        if path and path.endswith("3.jpg"):
            raise KeyboardInterrupt
        return original(prompt, fields, path, **kw)
    with monkeypatch.context() as m:
        m.setattr(app.vlm, "ask_fields", interrupt)
        with pytest.raises(KeyboardInterrupt):
            app.pipeline.process_archive(str(tmp_path), confidence_threshold=10)
    with app.store.Store(str(tmp_path)) as store:
        assert [i["file"] for i in store.review_items("pending")] == ["1.jpg"]

    app.asked.clear()
    _, totals = app.pipeline.process_archive(str(tmp_path), confidence_threshold=10)
    assert totals["already_done"] == 1 and totals["reviewed"] == 2
    assert "1.jpg" not in app.asked


@needs_exiftool
def test_resuming_with_other_settings_reconsiders_uncertain_photos(app, tmp_path, monkeypatch):
    for n in "123":
        make(tmp_path / f"{n}.jpg")
    with monkeypatch.context() as m:
        fail_for(app, m, {"3.jpg"}, model_up=True)
        app.pipeline.process_archive(str(tmp_path), confidence_threshold=10)
    assert unfinished(app, tmp_path) == 1
    _, totals = app.pipeline.process_archive(str(tmp_path), confidence_threshold=7)
    assert totals["date_written"] == 3 and totals["already_done"] == 0
    with app.store.Store(str(tmp_path)) as store:
        assert not store.review_items("pending")


@needs_exiftool
def test_single_photo_does_not_disturb_an_unfinished_run(app, tmp_path, monkeypatch):
    for n in "123":
        make(tmp_path / f"{n}.jpg")
    with monkeypatch.context() as m:
        fail_for(app, m, {"2.jpg", "3.jpg"}, model_up=True)
        app.pipeline.process_archive(str(tmp_path))
    before = unfinished(app, tmp_path)
    _, totals = app.pipeline.process_archive(str(tmp_path), ["3.jpg"])
    assert totals["scanned"] == totals["date_written"] == 1
    assert unfinished(app, tmp_path) == before


def test_old_files_are_imported(app, tmp_path):
    a, b, c = (str(tmp_path / n) for n in ("a.jpg", "b.jpg", "c.jpg"))
    item = {"file": "x", "raw_guess": "1962", "confidence": 3}
    (tmp_path / "review.json").write_text(json.dumps({"items": [
        {**item, "path": a, "status": "pending"},
        {**item, "path": b, "status": "skipped"}]}))
    (tmp_path / ".metadata-ai-progress").write_text(c + "\n")
    with app.store.Store(str(tmp_path)) as store:
        assert [i["path"] for i in store.review_items("pending")] == [a]
        assert store.is_skipped(b)
        assert store.unfinished_run()[1] == 1
        store.start_run("photos", {})
        assert store.is_done(c) and not store.is_done(a)
    assert not (tmp_path / ".metadata-ai-progress").exists() and (tmp_path / "review.json").exists()


# -- undo: photos ------------------------------------------------------------

@needs_exiftool
@pytest.mark.parametrize("suffix", [".jpg", ".png", ".tif", ".webp"])
@pytest.mark.parametrize("own", [[], ["-Subject=Grandma", "-Subject=1984", "-XMP-dc:Description=My caption"]])
def test_undo_restores_photo(app, monkeypatch, tmp_path, suffix, own):
    p = make(tmp_path / f"a{suffix}", *own)
    monkeypatch.setattr(app.geo, "geolocate", lambda text: (-33.8688, 151.2093))
    original = app.vlm.ask_fields
    monkeypatch.setattr(app.vlm, "ask_fields", lambda p, f, *a, **k: {
        **original(p, f, *a, **k), **({"location": "Sydney", "location_confidence": "9"} if "location" in f else {})})
    before, pixels = tags(app, p), Image.open(p).tobytes()
    app.pipeline.process_archive(str(tmp_path), enable_geo=True)
    changed = tags(app, p)
    assert changed != before and any("GPSLatitude" in k for k in changed)
    assert undo(app, monkeypatch, tmp_path)
    assert tags(app, p) == before and Image.open(p).tobytes() == pixels
    # Undated again, so the next run starts over.
    assert app.pipeline.process_archive(str(tmp_path))[1]["date_written"] == 1


@needs_exiftool
def test_undo_redate(app, monkeypatch, tmp_path):
    p = make(tmp_path / "a.jpg", "-DateTimeOriginal=2015:07:04 10:11:12")
    app.pipeline.process_archive(str(tmp_path), skip_dated=False)
    assert read(p)["DateTimeOriginal"] == DATE
    undo(app, monkeypatch, tmp_path)
    assert read(p)["DateTimeOriginal"] == "2015:07:04 10:11:12"


@needs_exiftool
def test_undo_keeps_later_edits(app, monkeypatch, tmp_path):
    p = make(tmp_path / "a.jpg", "-Subject=Grandma")
    app.pipeline.process_archive(str(tmp_path))
    subprocess.run(["exiftool", "-q", "-overwrite_original", "-DateTimeOriginal=1976:02:03 04:05:06",
                    "-Subject+=Beach", str(p)], check=True)
    assert undo(app, monkeypatch, tmp_path)
    t = read(p)
    assert t["DateTimeOriginal"] == "1976:02:03 04:05:06"
    assert t["Subject"] == ["Grandma", "Beach"] and "Description" not in t


@needs_exiftool
def test_undo_sidecars(app, monkeypatch, tmp_path):
    make(tmp_path / "a.jpg"), make(tmp_path / "b.jpg")
    (tmp_path / "b.xmp").write_text(LIGHTROOM)
    before = tags(app, tmp_path / "b.xmp")
    app.pipeline.process_archive(str(tmp_path), xmp_only=True)
    assert (tmp_path / "a.xmp").exists()
    undo(app, monkeypatch, tmp_path)
    assert not (tmp_path / "a.xmp").exists()
    assert tags(app, tmp_path / "b.xmp") == before and float(read(tmp_path / "b.xmp")["Exposure2012"]) == 1.25


@needs_exiftool
def test_undo_goes_back_run_by_run_even_after_moving(app, monkeypatch, tmp_path):
    folder = tmp_path / "old"
    (folder / "sub").mkdir(parents=True)
    make(folder / "sub" / "a.jpg")
    app.pipeline.process_archive(str(folder), recursive=True)
    make(folder / "b.jpg")
    app.pipeline.process_archive(str(folder), recursive=True)
    folder = folder.rename(tmp_path / "new")
    dated = lambda: [n for n in ("sub/a.jpg", "b.jpg") if "DateTimeOriginal" in read(folder / n)]
    assert undo(app, monkeypatch, folder, dry_run=True) and dated() == ["sub/a.jpg", "b.jpg"]
    undo(app, monkeypatch, folder)
    assert dated() == ["sub/a.jpg"]
    undo(app, monkeypatch, folder)
    assert dated() == []
    assert undo(app, monkeypatch, folder)     # nothing left: not an error


@needs_exiftool
def test_undo_review_decision(app, monkeypatch, tmp_path):
    p = make(tmp_path / "a.jpg")
    app.pipeline.process_archive(str(tmp_path), confidence_threshold=10)
    monkeypatch.setattr(app.ui, "check_cpr", lambda: False)
    monkeypatch.setattr("builtins.input", lambda *a: "a")
    app.review.run_review_pass(str(tmp_path))
    assert read(p)["DateTimeOriginal"] == DATE
    undo(app, monkeypatch, tmp_path)
    assert "DateTimeOriginal" not in read(p)
    with app.store.Store(str(tmp_path)) as store:
        assert len(store.review_items("pending")) == 1


@needs_exiftool
def test_write_cut_short_can_be_undone(app, monkeypatch, tmp_path):
    p = make(tmp_path / "a.jpg")
    before = tags(app, p)
    with app.store.Store(str(tmp_path)) as store:
        store.start_run("photos")
        store.change_log(str(p)).start(str(p), "photo", before)
        app.metadata.apply_metadata(str(p), DATE, tags="lawn")     # then the power goes out
    undo(app, monkeypatch, tmp_path)
    assert tags(app, p) == before


@needs_exiftool
def test_missing_photo_is_reported(app, monkeypatch, tmp_path):
    make(tmp_path / "a.jpg"), make(tmp_path / "b.jpg")
    app.pipeline.process_archive(str(tmp_path))
    (tmp_path / "a.jpg").unlink()
    assert not undo(app, monkeypatch, tmp_path)
    assert "DateTimeOriginal" not in read(tmp_path / "b.jpg")


# -- undo: videos ------------------------------------------------------------

@needs_exiftool
@needs_ffmpeg
@pytest.mark.parametrize("name", ["v.mp4", "v.mkv"])
@pytest.mark.parametrize("own", [{}, {"title": "Our wedding", "genre": "Event"}])
def test_undo_video(app, monkeypatch, tmp_path, name, own):
    v = make_video(tmp_path / name)
    if own:
        assert app.video.write_metadata(str(v), own, None)
    before = app.video.existing_tags(str(v))
    with app.store.Store(str(tmp_path)) as store:
        store.start_run("videos")
        new = {k: x for k, x in META.items() if k not in own}
        assert app.video.write_metadata(str(v), {**new, "genre": "Family"}, "Summary", store.change_log(str(v)))
    assert app.video.existing_tags(str(v))["location"] == "Paris"
    assert undo(app, monkeypatch, tmp_path)
    assert app.video.existing_tags(str(v)) == before
    assert app.video.stream_types(str(v)) == ["video", "audio", "audio"]


# -- command line ------------------------------------------------------------

@needs_exiftool
def test_cli_undo(tmp_path, server):
    folder = tmp_path / "photos"
    folder.mkdir()
    p = make(folder / "[x] a.jpg")
    port = server.server_address[1]
    assert cli(tmp_path, port, folder, "--yes").returncode == 0
    assert read(p)["DateTimeOriginal"] == DATE
    result = cli(tmp_path, port, folder, "--undo", "--yes")
    assert result.returncode == 0 and "[x] a.jpg restored" in result.stdout, result.stdout + result.stderr
    assert "DateTimeOriginal" not in read(p)
    assert cli(tmp_path, port, folder, "--undo", "--review").returncode == 2


def test_unusable_database_is_explained(tmp_path, server):
    folder = tmp_path / "photos"
    folder.mkdir()
    Image.new("RGB", (9, 9)).save(folder / "a.jpg")
    (folder / ".metadata-ai.db").write_text("this is not a database, but long enough to be read as one" * 20)
    result = cli(tmp_path, server.server_address[1], folder, "--yes")
    assert result.returncode == 1 and "Could not use the database" in result.stdout
    assert "Traceback" not in result.stderr


def test_undo_in_untouched_folder_creates_nothing(app, monkeypatch, tmp_path):
    assert undo(app, monkeypatch, tmp_path)
    app.review.run_review_pass(str(tmp_path))
    assert os.listdir(tmp_path) == []
