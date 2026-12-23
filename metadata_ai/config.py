"""Configuration file, limits and supported formats."""

import json
import os
from typing import Optional


# config.json is the name earlier versions looked for, so it wins if present.
CONFIG_NAMES = ("config.json", "configuration.json")


def load_config(config_dir: Optional[str] = None) -> dict:
    """Load the configuration file, returning defaults on any error."""
    config_dir  = config_dir or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidates  = [os.path.join(config_dir, name) for name in CONFIG_NAMES]
    config_path = next((p for p in candidates if os.path.exists(p)), None)
    defaults = {
        "lm_studio": {"url": "http://localhost:1234/v1", "model": "qwen/qwen3.6-27b",
                      "timeout_seconds": 600},
        "defaults":  {"directory": "./photos", "cutoff_year": 2010,
                      "date_confidence": 7, "geo_confidence": 7},
        "limits":    {"vlm_max_dimension": 2048, "max_image_pixels": 500_000_000,
                      "min_photo_year": 1826, "min_video_year": 1888, "max_year": 2100},
    }
    if config_path is None:
        return defaults
    try:
        with open(config_path, encoding="utf-8") as f:
            data = json.load(f)
        # Deep-merge: user values override defaults, missing keys fall back
        for section, section_defaults in defaults.items():
            if section not in data:
                data[section] = section_defaults
            else:
                for key, val in section_defaults.items():
                    data[section].setdefault(key, val)
        return data
    except Exception as e:
        print(f"Warning: could not load {os.path.basename(config_path)} ({e}) — using defaults.", flush=True)
        return defaults


CONFIG = load_config()
VLM_MAX_DIMENSION = CONFIG["limits"]["vlm_max_dimension"]
MIN_PHOTO_YEAR = CONFIG["limits"]["min_photo_year"]
MIN_VIDEO_YEAR = CONFIG["limits"]["min_video_year"]
MAX_YEAR       = CONFIG["limits"]["max_year"]
DIRECTORY = CONFIG["defaults"]["directory"]
EXTENSIONS = (
    '.jpg', '.jpeg', '.tiff', '.tif', '.png', '.heic',
    '.dng', '.webp', '.cr2', '.cr3', '.nef', '.arw',
    '.raf', '.orf', '.rw2', '.raw',
)
RAW_EXTENSIONS = (
    '.cr2', '.cr3', '.nef', '.arw', '.raf', '.orf', '.rw2', '.raw',
)

# Formats ExifTool updates in place; everything else gets a sidecar.
EMBED_EXTENSIONS = ('.jpg', '.jpeg', '.tiff', '.tif', '.png', '.heic', '.webp')
VIDEO_EXTENSIONS = (
    '.mp4', '.mov', '.avi', '.m4v', '.mkv', '.mts',
    '.m2ts', '.wmv', '.flv', '.webm',
)
