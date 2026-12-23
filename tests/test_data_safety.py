"""Existing metadata and media must survive a run."""
import json
import shutil
import subprocess

import pytest
from PIL import Image

pytestmark = pytest.mark.skipif(not shutil.which("exiftool"), reason="needs ExifTool")
needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")

DATE = "1975:01:01 12:00:00"
LIGHTROOM = """<x:xmpmeta xmlns:x='adobe:ns:meta/'>
 <rdf:RDF xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'>
  <rdf:Description xmlns:crs='http://ns.adobe.com/camera-raw-settings/1.0/'
    xmlns:xmp='http://ns.adobe.com/xap/1.0/' crs:Exposure2012='+1.25' xmp:Rating='4'/>
 </rdf:RDF></x:xmpmeta>"""


def make(path, *tags):
    Image.new("RGB", (64, 48), (90, 120, 60)).save(path)
    if tags:
        subprocess.run(["exiftool", "-q", "-overwrite_original", *tags, str(path)], check=True)
    return path


def read(path):
    out = subprocess.run(["exiftool", "-json", "-n", str(path)], capture_output=True, text=True)
    return json.loads(out.stdout)[0]


@pytest.mark.parametrize("suffix", [".jpg", ".png", ".tif", ".webp"])
def test_undated_photo_is_tagged(app, tmp_path, suffix):
    p = make(tmp_path / f"a{suffix}")
    app.pipeline.process_archive(str(tmp_path))
    tags = read(p)
    assert tags["DateTimeOriginal"] == DATE
    assert tags["Subject"] == ["lawn", "picnic"]
    assert not (tmp_path / "a.xmp").exists()


def test_dated_photo_is_untouched_and_not_sent_to_model(app, tmp_path):
    p = make(tmp_path / "a.jpg", "-DateTimeOriginal=2015:07:04 10:11:12")
    before = p.read_bytes()
    _, totals = app.pipeline.process_archive(str(tmp_path))
    assert p.read_bytes() == before
    assert app.asked == []
    assert totals["already_dated"] == 1 and totals["date_written"] == 0


def test_placeholder_date_is_not_a_date(app):
    assert not app.metadata._is_real_date("0000:00:00 00:00:00")
    assert not app.metadata._is_real_date(None)


def test_date_in_sidecar_counts(app, tmp_path):
    p = make(tmp_path / "a.jpg")
    app.metadata.apply_metadata(str(p), DATE, xmp_only=True)
    assert app.metadata.has_existing_date(str(p))


def test_redate_replaces_date_and_keeps_backup(app, tmp_path):
    p = make(tmp_path / "a.jpg", "-DateTimeOriginal=2015:07:04 10:11:12")
    before = p.read_bytes()
    app.pipeline.process_archive(str(tmp_path), skip_dated=False)
    assert read(p)["DateTimeOriginal"] == DATE
    assert (tmp_path / "a.jpg_original").read_bytes() == before


def test_keywords_added_and_caption_gps_flash_kept(app, tmp_path):
    p = make(
        tmp_path / "a.jpg", "-Subject=Grandma", "-Subject=Smith, Ann", "-Keywords=Lawn",
        "-ImageDescription=My caption", "-GPSLatitude=40", "-GPSLatitudeRef=N",
        "-GPSLongitude=70", "-GPSLongitudeRef=W", "-Flash#=1",
    )
    app.metadata.apply_metadata(str(p), DATE, tags="lawn, picnic", scene="A lawn.", gps=(1.0, 2.0), flash="no")
    tags = read(p)
    assert tags["Subject"] == ["Grandma", "Smith, Ann", "Lawn", "picnic"]
    assert tags["ImageDescription"] == "My caption" and "Description" not in tags
    assert tags["GPSLatitude"] == 40 and tags["GPSLongitude"] == -70
    assert tags["Flash"] == 1
    assert tags["DateTimeOriginal"] == DATE


def test_editing_jpeg_leaves_raw_sidecar_alone(app, tmp_path):
    p = make(tmp_path / "a.jpg")
    (tmp_path / "a.xmp").write_text(LIGHTROOM)
    app.metadata.apply_metadata(str(p), DATE, tags="lawn")
    assert (tmp_path / "a.xmp").read_text() == LIGHTROOM


def test_sidecar_is_merged_into(app, tmp_path):
    p = make(tmp_path / "a.jpg")
    (tmp_path / "a.xmp").write_text(LIGHTROOM)
    app.metadata.apply_metadata(str(p), DATE, tags="lawn", xmp_only=True)
    tags = read(tmp_path / "a.xmp")
    assert float(tags["Exposure2012"]) == 1.25 and tags["Rating"] == 4
    assert tags["Subject"] == "lawn" and tags["DateTimeOriginal"] == DATE


def test_unreadable_sidecar_is_left_alone(app, tmp_path):
    p = make(tmp_path / "a.jpg")
    (tmp_path / "a.xmp").write_text("not xmp")
    app.metadata.apply_metadata(str(p), DATE, tags="lawn", xmp_only=True)
    assert (tmp_path / "a.xmp").read_text() == "not xmp"


def test_without_exiftool(app, tmp_path, monkeypatch):
    dated = make(tmp_path / "a.jpg", "-DateTimeOriginal=2015:07:04 10:11:12")
    undated = make(tmp_path / "b.jpg")
    other = make(tmp_path / "c.jpg")
    (tmp_path / "c.xmp").write_text(LIGHTROOM)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert app.metadata.has_existing_date(str(dated))
    app.metadata.apply_metadata(str(undated), DATE, tags="lawn")
    app.metadata.apply_metadata(str(other), DATE, tags="lawn")
    assert read(tmp_path / "b.xmp")["Subject"] == "lawn"
    assert (tmp_path / "c.xmp").read_text() == LIGHTROOM


def test_second_run_does_not_date_photo_backs(app, tmp_path):
    for n in "123":
        make(tmp_path / f"{n}.jpg")
    app.backs = {"2.jpg"}
    app.pipeline.process_archive(str(tmp_path))
    _, totals = app.pipeline.process_archive(str(tmp_path))
    assert "DateTimeOriginal" not in read(tmp_path / "2.jpg")
    assert totals["backs"] == 1 and totals["already_dated"] == 2 and totals["date_written"] == 0


def test_skipped_photos_are_not_counted_as_written(app, tmp_path):
    make(tmp_path / "1.jpg", "-DateTimeOriginal=2015:07:04 10:11:12")
    make(tmp_path / "2.jpg")
    for recursive in (False, True):
        subprocess.run(["exiftool", "-q", "-overwrite_original", "-all=", str(tmp_path / "2.jpg")])
        _, totals = app.pipeline.process_archive(str(tmp_path), recursive=recursive)
        assert totals["date_written"] == 1 and totals["already_dated"] == 1


def test_review_choice_is_written(app, tmp_path, monkeypatch):
    p = make(tmp_path / "a.jpg")
    with app.store.Store(str(tmp_path)) as store:
        store.queue_review({
            "path": str(p), "file": "a.jpg", "raw_guess": "1962",
            "found_date": "1962:01:01 12:00:00", "confidence": 3,
        })
    monkeypatch.setattr(app.ui, "check_cpr", lambda: False)
    monkeypatch.setattr(app.ui.console, "input", lambda *a: "a")
    app.review.run_review_pass(str(tmp_path))
    assert read(p)["DateTimeOriginal"] == "1962:01:01 12:00:00"


def make_video(path):
    subprocess.run(
        "ffmpeg -v error -y -f lavfi -i testsrc=d=1 -f lavfi -i sine=d=1 -f lavfi -i sine=300:d=1 "
        "-map 0 -map 1 -map 2 -pix_fmt yuv420p".split() + [str(path)], check=True)
    return path


META = dict(title="T", description="D", keywords="k1, k2", date="1975",
            location="Paris", genre="Family", artist="A")


@needs_ffmpeg
@pytest.mark.parametrize("name", ["v.mp4", "v.mov", "v.mkv"])
def test_video_keeps_all_tracks_and_location(app, tmp_path, name):
    v = make_video(tmp_path / name)
    assert app.video.write_metadata(str(v), META, "Summary")
    assert app.video.stream_types(str(v)) == ["video", "audio", "audio"]
    probe = subprocess.run(["ffmpeg", "-v", "error", "-i", str(v), "-map", "0", "-f", "null", "-"],
                           capture_output=True, text=True)
    assert probe.returncode == 0 and not probe.stderr
    everything = subprocess.run(["exiftool", "-a", "-G1", "-s", str(v)], capture_output=True, text=True).stdout
    for value in ("Paris", "k1, k2", "1975", "Family", "Summary"):
        assert value in everything
    assert list(tmp_path.iterdir()) == [v]
    # ffmpeg-based players must see every tag too.
    assert app.video.existing_tags(str(v)) == {**META, "comment": "Summary"}
    seen = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags", str(v)],
                          capture_output=True, text=True).stdout
    assert "=D\n" in seen


@needs_ffmpeg
def test_description_in_old_atom_is_found(app, tmp_path):
    v = make_video(tmp_path / "v.mp4")
    subprocess.run(["exiftool", "-q", "-overwrite_original", "-ItemList:Description=Old", str(v)], check=True)
    assert app.video.existing_tags(str(v)) == {"description": "Old"}


@needs_ffmpeg
def test_video_is_untouched_if_a_track_would_be_lost(app, tmp_path, monkeypatch):
    v = make_video(tmp_path / "v.mkv")
    before = v.read_bytes()
    real = app.video.stream_types
    monkeypatch.setattr(app.video, "stream_types",
                        lambda p: real(p)[:2] if ".tmp" in p else real(p))
    assert not app.video.write_metadata(str(v), META, "Summary")
    assert v.read_bytes() == before and list(tmp_path.iterdir()) == [v]
