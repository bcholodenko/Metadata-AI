"""Open photos of any supported format and prepare them for the model."""

import base64
import functools
import io
import os
import warnings

from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

from .config import CONFIG, RAW_EXTENSIONS, VLM_MAX_DIMENSION

# Raise Pillow's decompression bomb limit to handle large scanned photos.
Image.MAX_IMAGE_PIXELS = CONFIG["limits"]["max_image_pixels"]
register_heif_opener()


def _to_8bit(img):
    """Return *img* as 8-bit RGB or grayscale.

    Pillow clips 16-bit grayscale when converting it, turning scans almost
    entirely white, so those are scaled down to 8 bits first.
    """
    if img.mode == "F" or img.mode.startswith("I"):
        values  = img if img.mode == "F" else img.convert("I").convert("F")
        highest = values.getextrema()[1]
        # Scanners store 8, 12 or 16 bits; float images are usually 0-1.
        full    = next((top for top in (1, 255, 4095, 65535) if highest <= top), highest)
        scale   = 255 / full
        return values.point(lambda v: v * scale + 0).convert("L")
    return img if img.mode in ("RGB", "L") else img.convert("RGB")


def open_image(image_path, half_size=False):
    """Open any supported photo upright, as 8-bit RGB or grayscale.

    *half_size* lets raw files decode faster when only a thumbnail is needed.
    """
    ext = os.path.splitext(image_path)[1].lower()
    if ext in RAW_EXTENSIONS or ext == ".dng":
        try:
            import rawpy
            with rawpy.imread(image_path) as raw:   # already applies rotation
                rgb = raw.postprocess(use_camera_wb=True, output_bps=8, half_size=half_size)
            return Image.fromarray(rgb)
        except ImportError:
            if ext != ".dng":
                raise RuntimeError(
                    "rawpy is required to open raw files.  "
                    "Install it with:  pip install rawpy"
                )
            # Without rawpy, Pillow can still read a DNG's embedded preview.

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with Image.open(image_path) as img:
            img.load()
            return _to_8bit(ImageOps.exif_transpose(img))


@functools.lru_cache(maxsize=2)
def _encoded_image(image_path, max_dim, _mtime):
    """Return *image_path* as base64 JPEG; *_mtime* only keys the cache."""
    img = open_image(image_path)
    img.thumbnail((max_dim, max_dim), Image.LANCZOS)   # never enlarges
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=90)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def get_jpeg_base64(image_path):
    """Return *image_path* upright and downscaled, as a base64 JPEG string."""
    return _encoded_image(image_path, VLM_MAX_DIMENSION, os.path.getmtime(image_path))


def run_tesseract(image_path):
    """Run Tesseract OCR on an image and return the extracted text."""
    try:
        import pytesseract
        return pytesseract.image_to_string(open_image(image_path)).strip()
    except ImportError:
        return None
    except Exception:
        return None


def thumbnail_data_uri(image_path, max_dim=240):
    """Return a base64 JPEG data URI thumbnail for *image_path*."""
    try:
        img = open_image(image_path, half_size=True)
        img.thumbnail((max_dim, max_dim), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return None
