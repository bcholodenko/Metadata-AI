"""Prompts, awkward names, interruption and unattended runs."""
import io
import os
import shutil
import signal
import time

import pytest
from PIL import Image

from test_data_safety import DATE, make, make_video, needs_ffmpeg, read
from test_model_input import live  # noqa: F401  (fixture)
from test_results import cli

needs_exiftool = pytest.mark.skipif(not shutil.which("exiftool"), reason="needs ExifTool")


@pytest.fixture
def screen(app, monkeypatch):
    out = io.StringIO()
    monkeypatch.setattr(app.ui.console, "_file", out)
    monkeypatch.setattr(app.ui.console, "_width", 300)
    return out


# -- text on screen ----------------------------------------------------------

@pytest.mark.parametrize("default, hint", [(True, "[Y/n]"), (False, "[y/N]")])
def test_yes_no_hint_is_visible(app, screen, monkeypatch, default, hint):
    monkeypatch.setattr("builtins.input", lambda *a: "")
    assert app.ui.confirm("Continue?", default_yes=default) is default
    assert f"Continue? {hint}" in screen.getvalue()


@needs_exiftool
@pytest.mark.parametrize("consensus", [False, True])
@pytest.mark.parametrize("threshold", [7, 10])
def test_brackets_everywhere(app, screen, monkeypatch, tmp_path, consensus, threshold):
    folder = tmp_path / "[old] family pics"
    folder.mkdir()
    for n in "123":
        make(folder / f"[scan] {n}.jpg", "-Keywords=[/red] circa 1960" if n == "3" else "-Artist=x")
    app.backs = {"[scan] 2.jpg"}
    nasty = "sign says [/exit] [red]"
    original = app.vlm.ask_fields

    def ask(*args, **kwargs):
        reply = original(*args, **kwargs)
        for key in ("scene", "back_text", "location", "keywords"):
            if key in reply:
                reply[key] = nasty
        if "back_date" in reply:
            reply["back_date"] = ""
        if "location_confidence" in reply:
            reply["location_confidence"] = "9"
        return reply
    monkeypatch.setattr(app.vlm, "ask_fields", ask)
    monkeypatch.setattr(app.geo, "geolocate", lambda text: None)
    app.pipeline.process_archive(str(tmp_path), recursive=True, enable_geo=True,
                        folder_consensus=consensus, confidence_threshold=threshold)
    text = screen.getvalue()
    for expected in ("[old] family pics", "[scan] 1.jpg", "[scan] 2.jpg", nasty, "[/red] circa 1960"):
        assert expected in text
    if threshold == 10:
        answers = iter(["e", "[/what]", "a"])
        monkeypatch.setattr("builtins.input", lambda *a: next(answers, "q"))
        app.review.run_review_pass(str(tmp_path))
        assert "Could not parse '[/what]'" in screen.getvalue()


@needs_ffmpeg
def test_brackets_in_video(app, screen, monkeypatch, tmp_path):
    v = make_video(tmp_path / "[tape] 1.mp4")
    monkeypatch.setattr(app.vlm, "ask_fields", lambda prompt, fields, *a, **k: {
        **dict.fromkeys(fields, "[/x]"), "confidence": "9", "date": "1975"} if "date" in fields
        else dict.fromkeys(fields, "[/x]"))
    monkeypatch.setattr(app.video, "synthesize_summary", lambda *a: "A [/summary].")
    monkeypatch.setattr(app.ui, "unattended", True)
    assert app.video.process_video(str(v), 1, str(tmp_path / "[r].txt"))
    assert "[tape] 1.mp4" in screen.getvalue() and "A [/summary]." in screen.getvalue()


# -- interruption ------------------------------------------------------------

@pytest.mark.parametrize("ask", ["confirm", "confirm_menu", "ask"])
def test_ctrl_c_at_a_prompt_quits(app, monkeypatch, ask):
    def interrupt(*a):
        raise KeyboardInterrupt
    monkeypatch.setattr("builtins.input", interrupt)
    monkeypatch.setattr(app.ui, "check_cpr", lambda: False)
    with pytest.raises(KeyboardInterrupt):
        getattr(app.ui, ask)("Question?")


def test_request_errors_and_results_pass_through(app):
    assert app.ui.run_interruptible(lambda a, b=0: a + b, 1, b=2) == 3
    for error in (ValueError, TimeoutError):
        def fail():
            raise error("x")
        with pytest.raises(error):
            app.ui.run_interruptible(fail)


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
@pytest.mark.parametrize("kind", ["photo", pytest.param("video", marks=needs_ffmpeg)])
def test_ctrl_c_stops_at_once(tmp_path, server, kind):
    folder = tmp_path / "in"
    folder.mkdir()
    if kind == "photo":
        Image.new("RGB", (9, 9)).save(folder / "a.jpg")
    else:
        make_video(folder / "a.mp4")
    server.mode = "slow"
    process = cli(tmp_path, server.server_address[1], folder, "--yes",
                  *(["--videos"] if kind == "video" else []), wait=False)
    deadline = time.time() + 30
    while not server.requests and time.time() < deadline:
        time.sleep(0.05)
    assert server.requests
    start = time.time()
    process.send_signal(signal.SIGINT)
    out, err = process.communicate(timeout=30)
    assert time.time() - start < 3
    assert process.returncode == 130
    assert "Stopped." in out and "Traceback" not in out + err


# -- unattended runs ---------------------------------------------------------

@needs_exiftool
def test_yes_never_reads_input(tmp_path, server):
    folder = tmp_path / "photos"
    folder.mkdir()
    make(folder / "a.jpg")
    (folder / ".metadata-ai-progress").write_text(str(folder / "gone.jpg") + "\n")
    # A terminal that nobody types into: any prompt would hang until the timeout.
    leader, follower = os.openpty()
    try:
        result = cli(tmp_path, server.server_address[1], folder, "--yes", stdin=follower, timeout=60)
    finally:
        os.close(leader), os.close(follower)
    assert result.returncode == 0, result.stdout + result.stderr
    assert read(folder / "a.jpg")["DateTimeOriginal"] == DATE
    assert "?" not in result.stdout


@needs_exiftool
@needs_ffmpeg
def test_yes_videos(tmp_path, server):
    folder = tmp_path / "videos"
    (folder / "sub").mkdir(parents=True)
    a = make_video(folder / "a.mp4")
    b = make_video(folder / "sub" / "b.mkv")
    port = server.server_address[1]
    result = cli(tmp_path, port, folder, "--yes", "--videos", "--video-interval", "1")
    assert result.returncode == 0, result.stdout + result.stderr
    tags = read(a)
    assert tags["Genre"] == "Family" and str(tags["ContentCreateDate"]) == "1975"
    assert (folder / "a_summary.txt").exists() and not (folder / "sub" / "b_summary.txt").exists()
    assert cli(tmp_path, port, folder, "--yes", "--videos", "-r").returncode == 0
    assert (folder / "sub" / "b_summary.txt").exists() and b.exists()


@pytest.mark.parametrize("args", [["--yes"], ["x", "--yes", "--review"], ["x", "--video-interval", "0"]])
def test_impossible_combinations(tmp_path, args):
    assert cli(tmp_path, 1, *args).returncode == 2


def test_missing_folder_is_an_error(tmp_path, server):
    result = cli(tmp_path, server.server_address[1], tmp_path / "nope", "--yes")
    assert result.returncode == 1 and "Directory not found" in result.stdout


@needs_exiftool
def test_exit_code_reports_failures(tmp_path, server):
    folder = tmp_path / "photos"
    folder.mkdir()
    make(folder / "a.jpg")
    server.mode = "broken"
    assert cli(tmp_path, server.server_address[1], folder, "--yes").returncode == 1


# -- video tags --------------------------------------------------------------

@needs_exiftool
@needs_ffmpeg
@pytest.mark.parametrize("name", ["v.mp4", "v.mkv"])
def test_existing_video_tags_are_kept(live, monkeypatch, tmp_path, name):  # noqa: F811
    v = make_video(tmp_path / name)
    assert live.video.write_metadata(str(v), {"title": "Our wedding", "date": "1998"}, "My notes")
    monkeypatch.setattr(live.ui, "unattended", True)
    monkeypatch.setattr(live.video, "synthesize_summary", lambda *a: "AI summary.")
    assert live.video.process_video(str(v), 1, str(tmp_path / "r.txt"))
    tags = live.video.existing_tags(str(v))
    assert tags["title"] == "Our wedding" and tags["date"] == "1998" and tags["comment"] == "My notes"
    assert tags["genre"] == "Family" and tags["description"] == "a lawn"
    assert tags["location"] == "Paris"


@needs_ffmpeg
def test_unattended_date_needs_a_majority(app, monkeypatch, tmp_path):
    v = make_video(tmp_path / "v.mp4")
    seen = []
    monkeypatch.setattr(app.ui, "unattended", True)
    monkeypatch.setattr(app.video, "consensus_year", lambda *a, **k: (1975, 2, 5, False))
    monkeypatch.setattr(app.video, "analyze_frame", lambda *a, **k: {
        "description": "x", "date_raw": "1975", "year": 1975, "confidence": 9})
    monkeypatch.setattr(app.video, "synthesize_summary", lambda *a: "S.")
    monkeypatch.setattr(app.video, "extract_metadata", lambda s, year: seen.append(year) or {"title": "T"})
    assert app.video.process_video(str(v), 1, str(tmp_path / "r.txt"))
    assert seen == [None]


@needs_ffmpeg
def test_failed_summary_is_not_written_to_the_video(app, monkeypatch, tmp_path):
    v = make_video(tmp_path / "v.mp4")
    before = v.read_bytes()
    monkeypatch.setattr(app.ui, "unattended", True)
    monkeypatch.setattr(app.video, "analyze_frame", lambda *a, **k: {
        "description": "x", "date_raw": "1975", "year": 1975, "confidence": 9})
    monkeypatch.setattr(app.video, "synthesize_summary", lambda *a: "")
    assert not app.video.process_video(str(v), 1, str(tmp_path / "r.txt"))
    assert v.read_bytes() == before and (tmp_path / "r.txt").exists()
