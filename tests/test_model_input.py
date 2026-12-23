"""What the model is sent, and how its replies are read."""
import base64
import io
import shutil
import subprocess
import sys
import types

import pytest
from PIL import Image

from test_data_safety import DATE, make, needs_ffmpeg, read

needs_exiftool = pytest.mark.skipif(not shutil.which("exiftool"), reason="needs ExifTool")


def sent(app, path):
    return Image.open(io.BytesIO(base64.b64decode(app.images.get_jpeg_base64(str(path)))))


# -- images ------------------------------------------------------------------

@pytest.mark.parametrize("orientation, red_corner", [(1, "top left"), (3, "bottom right"), (6, "top right"), (8, "bottom left")])
def test_photo_is_sent_upright(app, tmp_path, orientation, red_corner):
    img = Image.new("RGB", (120, 80), "white")
    img.paste("red", (0, 0, 40, 40))
    exif = img.getexif()
    exif[0x112] = orientation
    img.save(tmp_path / "a.jpg", exif=exif, quality=95)
    out = sent(app, tmp_path / "a.jpg").convert("RGB")
    assert out.size == ((80, 120) if orientation in (6, 8) else (120, 80))
    w, h = out.size
    corners = {"top left": (9, 9), "top right": (w - 9, 9), "bottom left": (9, h - 9), "bottom right": (w - 9, h - 9)}
    assert [n for n, xy in corners.items() if out.getpixel(xy)[1] < 100] == [red_corner]


@pytest.mark.parametrize("suffix", [".tif", ".png"])
@pytest.mark.parametrize("white", [65535, 4095])
def test_16bit_gray_keeps_its_tones(app, tmp_path, suffix, white):
    row = b"".join(v.to_bytes(2, "little") * 100 for v in (0, white // 2, white))
    img = Image.frombytes("I;16", (300, 100), row * 100)
    assert img.getpixel((150, 50)) == white // 2
    img.save(tmp_path / f"a{suffix}")
    out = sent(app, tmp_path / f"a{suffix}").convert("L")
    assert [round(out.getpixel((x, 50)) / 255, 1) for x in (50, 150, 250)] == [0, 0.5, 1]


@needs_ffmpeg
@pytest.mark.parametrize("suffix", [".tif", ".png"])
def test_16bit_color(app, tmp_path, suffix):
    p = tmp_path / f"a{suffix}"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=0x804020:s=64x64",
                    "-frames:v", "1", "-pix_fmt", "rgb48", str(p)], check=True)
    r, g, b = sent(app, p).convert("RGB").getpixel((30, 30))
    assert abs(r - 0x80) < 6 and abs(g - 0x40) < 6 and abs(b - 0x20) < 6


@pytest.mark.parametrize("mode", ["1", "L", "P", "RGBA", "CMYK", "F"])
def test_other_modes_can_be_sent(app, tmp_path, mode):
    p = tmp_path / ("a.tif" if mode != "P" else "a.png")
    Image.new("L", (40, 40), 255).convert(mode).save(p)
    assert sent(app, p).convert("L").getpixel((20, 20)) > 200 or mode == "F"
    assert app.images.thumbnail_data_uri(str(p))


def test_large_photo_is_reduced_and_small_is_not_enlarged(app, tmp_path):
    Image.new("RGB", (4000, 1000)).save(tmp_path / "big.jpg")
    Image.new("RGB", (40, 10)).save(tmp_path / "small.jpg")
    assert sent(app, tmp_path / "big.jpg").size == (2048, 512)
    assert sent(app, tmp_path / "small.jpg").size == (40, 10)


def test_dng_uses_rawpy_when_available(app, tmp_path, monkeypatch):
    p = tmp_path / "a.dng"
    Image.new("RGB", (16, 12)).save(p, format="TIFF")     # the embedded preview
    monkeypatch.setitem(sys.modules, "rawpy", None)       # not installed
    assert sent(app, p).size == (16, 12)

    class Raw:
        __enter__ = lambda self: self
        __exit__ = lambda self, *a: None

        def postprocess(self, **kw):
            import numpy as np
            return np.zeros((120, 160, 3), "uint8")
    monkeypatch.setitem(sys.modules, "rawpy", types.SimpleNamespace(imread=lambda path: Raw()))
    app.images._encoded_image.cache_clear()
    assert sent(app, p).size == (160, 120)


# -- replies -----------------------------------------------------------------

@pytest.fixture
def live(app, server, monkeypatch):
    """The app talking to the fake server instead of the stub."""
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr(app.vlm, "ask_fields", app.real_ask_fields)
    monkeypatch.setattr(app.vlm, "MODEL_ID", "fake")
    monkeypatch.setattr(app.vlm, "CLIENT", app.vlm.OpenAI(
        base_url=f"http://127.0.0.1:{server.server_address[1]}/v1", api_key="x", max_retries=0))
    return app


@needs_exiftool
@pytest.mark.parametrize("mode, requests", [
    ("json", 6), ("reasoning", 6), ("ignores", 6),
    ("text", 7),        # one rejected schema, then text for the rest of the run
    ("thinking", 7),    # one truncated reply, then a larger limit
])
def test_every_kind_of_server(live, server, tmp_path, mode, requests):
    for n in "123":
        make(tmp_path / f"{n}.jpg")
    server.mode = mode
    _, totals = live.pipeline.process_archive(str(tmp_path))
    assert totals["date_written"] == 3
    tags = read(tmp_path / "1.jpg")
    assert tags["DateTimeOriginal"] == DATE and tags["Subject"] == ["lawn", "picnic"]
    assert tags["Description"] == "A lawn. | Setting: outdoor"
    assert len(server.requests) == requests


def test_schema_covers_every_field(live, server, tmp_path):
    Image.new("RGB", (9, 9)).save(tmp_path / "a.jpg")
    reply = live.analysis.ask_description(str(tmp_path / "a.jpg"), "", True)
    assert reply["location"] == "Paris" and reply["location_confidence"] == "9"
    fmt = server.requests[0]["response_format"]
    assert fmt["type"] == "json_schema"
    schema = fmt["json_schema"]["schema"]
    assert schema["required"] == list(schema["properties"]) and not schema["additionalProperties"]


def test_bad_request_is_not_mistaken_for_missing_schema_support(live, server, tmp_path):
    Image.new("RGB", (9, 9)).save(tmp_path / "a.jpg")
    server.mode = "broken"
    with pytest.raises(live.vlm.ModelError):
        live.analysis.ask_description(str(tmp_path / "a.jpg"), "", False)
    assert live.vlm._use_json_schema


@pytest.mark.parametrize("reply", [
    '{"date": "1975", "confidence": 8}',
    '```json\n{"Date": "1975", "Confidence": "8/10"}\n```',
    "DATE: 1975\nCONFIDENCE: 8",
    "**DATE:** 1975\n**CONFIDENCE:** 8",
    "- date: 1975\n- confidence: 8/10",
])
def test_reply_formats(app, reply):
    fields = app.vlm.parse_fields(reply, ["date", "confidence"])
    assert fields["date"] == "1975" and app.vlm.read_confidence(fields["confidence"], 5) == 8


def test_similar_field_names_are_not_confused(app):
    text = "BACK_DATE: none\nLOCATION_CONFIDENCE: 3\nDATE: 1975\nLOCATION:\nSCENE: x"
    fields = app.vlm.parse_fields(text, ["date", "location", "scene", "back_date"])
    assert fields == {"date": "1975", "location": "", "scene": "x", "back_date": ""}


# -- number of requests ------------------------------------------------------

@needs_exiftool
def test_two_requests_per_photo_and_one_per_back(app, tmp_path):
    for n in "1234":
        make(tmp_path / f"{n}.jpg")
    app.backs = {"2.jpg"}
    _, totals = app.pipeline.process_archive(str(tmp_path))
    assert totals["backs"] == 1 and totals["date_written"] == 3
    assert read(tmp_path / "1.jpg")["DateTimeOriginal"].startswith("1960")
    # 1 is dated by its back, so it only needs a description.
    assert sorted(app.asked) == ["1.jpg", "2.jpg", "3.jpg", "3.jpg", "4.jpg", "4.jpg"]


@needs_ffmpeg
def test_video_metadata_from_model(live, tmp_path):
    meta = live.video.extract_metadata("A family on a lawn.", 1975)
    assert meta == {"title": "", "description": "a lawn", "keywords": "lawn, Picnic",
                    "location": "Paris", "genre": "Family", "artist": "", "date": "1975"}
    Image.new("RGB", (9, 9)).save(tmp_path / "f.jpg")
    frame = live.video.analyze_frame(0, str(tmp_path / "f.jpg"), 1, 1)
    assert frame == {"description": "a lawn", "date_raw": "1975", "year": 1975, "confidence": 9}
