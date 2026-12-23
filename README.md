If you found this project useful and want to support it and future projects: [<img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" width="150">](https://buymeacoffee.com/bcholodenko)

<img width="600" alt="logo" src="https://github.com/user-attachments/assets/8bcf39fd-93c3-4017-96e0-7d692237b197" />

Automatically tag and date scanned photos and home videos using a **local vision-language model (VLM)** running in [LM Studio](https://lmstudio.ai). Your photos and videos are only sent to the model server you configure, which by default is your own machine.

> **Privacy:** the one exception is optional. With `--geotag`, the *names* of recognised places (for example "Eiffel Tower, Paris") are sent to OpenStreetMap's Nominatim service to look up coordinates. Images are never sent there.

Metadata-AI analyses each photo through a five-step pipeline — checking the back of the photo, existing IPTC keywords, and a VLM date estimate — then writes the result directly into the file's EXIF/XMP metadata or a sidecar. Low-confidence guesses are queued for a fast interactive review rather than written blindly.

---

## Features

- **Automatic dating** — estimates photo dates from fashion, hairstyles, technology, and setting visible in the image; supports exact dates, decades, and fuzzy expressions like *"circa 1965"* or *"early 1980s"*
- **Keyword tagging** — generates 5–8 descriptive keywords per photo and writes them as IPTC/XMP subject tags
- **Scene description** — one-sentence scene summary stored in the image description field
- **Indoor / outdoor detection** and **flash detection**
- **Geotagging** — optional location identification via Nominatim (OpenStreetMap); confidence-gated to avoid landscape guesses
- **Video analysis** — frame-by-frame VLM analysis with consensus dating, structured metadata, and an ffmpeg write-back
- **Folder consensus** — low-confidence dates in a folder are corrected to the folder's majority year when a clear consensus exists
- **Interactive review queue** — uncertain photos are collected in a review queue (with a `review.html` page) for a fast accept / edit / skip pass
- **Resumable sessions** — interrupted runs pick up where they left off
- **Undo** — take back everything the last run wrote, without losing edits made since
- **Dry-run mode** — preview every action without writing any file, including reports
- **Batch processing** — process multiple folders in one run; recursive subfolder support
- **XMP sidecar mode** — write `.xmp` files only, leaving originals untouched (always used for DNG and RAW files)
- **RAW format support** — CR2, CR3, NEF, ARW, RAF, ORF, RW2, DNG (requires `rawpy`)
- **Back-of-photo detection** — reads handwritten dates from the back of scanned prints via the VLM or optional Tesseract OCR

---

## What happens to existing metadata

- **Dates:** photos that already have a `DateTimeOriginal` (in the file or its sidecar) are skipped. Some scanners store the *scan* date there; use `--redate` to process those photos anyway. Whenever an existing date is replaced, the untouched original is kept as `<name>_original`.
- **Keywords:** new keywords are added to the existing ones.
- **Captions, GPS and flash:** only filled in when missing.
- **XMP sidecars:** existing sidecars (Lightroom, darktable) are merged into, never replaced. This needs ExifTool; without it an existing sidecar is left alone.
- **Video tags:** existing titles, descriptions and other tags are kept unless you edit them at the prompt.
- **Video tracks:** all audio, subtitle and data tracks are kept. If that is not possible, the file is left unchanged.

### Undo

```bash
python metadata-ai.py /path/to/photos --undo            # add --dry-run to only list the files
```

This restores the tags changed by the most recent run, review session or video job on that folder, and removes sidecars it created. Run it again to go one step further back. Tags you edited after the run are left alone. Undo restores *tags*, so files are not necessarily byte-identical to the originals; keep a backup of irreplaceable photos anyway.

The database is kept in the folder you ran the program on, with relative paths, so the folder can be moved. Deleting `.metadata-ai.db` is safe but forgets the review queue and the undo history. A `review.json` or progress file from an earlier version is imported automatically.

---

## Requirements

### Python

Python 3.10 or later.

### Python packages

```bash
pip install -r requirements.txt
```

Core dependencies installed automatically:

| Package | Purpose |
|---|---|
| `openai` | LM Studio API client |
| `Pillow` | Image loading and resizing |
| `pillow-heif` | HEIC / HEIF support |
| `iptcinfo3` | Existing IPTC keyword reading |
| `natsort` | Natural filename ordering |
| `rich` | Terminal UI (progress bars, panels) |

Optional packages (uncomment in `requirements.txt` to enable):

| Package | Feature unlocked |
|---|---|
| `geopy` | Geotagging via Nominatim (`--geotag`) |
| `rawpy` + `numpy` | RAW camera file processing |
| `questionary` | Arrow-key interactive menus |
| `pytesseract` | OCR on photo backs |

### External binaries

**ExifTool** — merges XMP metadata into JPEG, TIFF, PNG, HEIC, and WebP files.

```bash
# macOS
brew install exiftool

# Ubuntu / Debian
sudo apt install libimage-exiftool-perl

# Windows — download installer from https://exiftool.org
```

**ffmpeg** — required for video frame extraction and metadata write-back.

```bash
# macOS
brew install ffmpeg

# Ubuntu / Debian
sudo apt install ffmpeg

# Windows — download from https://ffmpeg.org/download.html
```

### LM Studio

1. Download and install [LM Studio](https://lmstudio.ai).
2. Load a vision-capable model. The default is `qwen/qwen3.6-27b`; any OpenAI-compatible VLM works. Replies are requested as JSON where the model supports it, and as plain text otherwise.
3. Start the **Local Server** (default: `http://localhost:1234`).

---

## Installation

```bash
git clone https://github.com/bcholodenko/Metadata-AI.git
cd Metadata-AI
pip install -r requirements.txt
```

---

## Configuration

Copy or edit `configuration.json` (all fields are optional — built-in defaults are used for anything omitted):

```json
{
    "lm_studio": {
        "url":   "http://localhost:1234/v1",
        "model": "qwen/qwen3.6-27b",
        "timeout_seconds": 600
    },
    "defaults": {
        "directory":       "./photos",
        "cutoff_year":     2010,
        "date_confidence": 7,
        "geo_confidence":  7
    },
    "limits": {
        "vlm_max_dimension":  2048,
        "max_image_pixels":   500000000,
        "min_photo_year":     1826,
        "min_video_year":     1888,
        "max_year":           2100
    }
}
```

| Key | Description |
|---|---|
| `lm_studio.url` | Base URL of the LM Studio local server |
| `lm_studio.model` | Model ID as shown in LM Studio |
| `lm_studio.timeout_seconds` | How long to wait for one reply before giving up on it |
| `defaults.cutoff_year` | Estimates from this year or later are not written |
| `defaults.date_confidence` | Minimum VLM confidence (1–10) to write a date without queuing for review |
| `defaults.geo_confidence` | Minimum confidence to accept a location guess and geocode it |
| `limits.vlm_max_dimension` | Longest image side (px) sent to the VLM — larger images are downscaled |

---

## Usage

### Fully interactive (recommended for first use)

```bash
python metadata-ai.py
```

You will be prompted for the directory, cutoff year, confidence threshold, and feature flags.

### Supply the directory, prompt for the rest

```bash
python metadata-ai.py /path/to/scanned/photos
```

### Non-interactive / scripted

```bash
# --yes means no prompts: anything not given as a flag uses its default
python metadata-ai.py /path/to/photos --yes -r --geotag --consensus

# Strict confidence, XMP sidecars only, dry run first
python metadata-ai.py /path/to/photos --yes --cutoff 1995 --date-confidence 8 --xmp-only --dry-run

# Single photo
python metadata-ai.py /path/to/photo.jpg

# All videos in a folder and its subfolders
python metadata-ai.py /path/to/videos --yes --videos -r --video-interval 30
```

The exit code is 0 on success, 1 if anything failed, and 130 after Ctrl-C. Photos that need review wait in the queue as usual.

### CLI reference

```
positional arguments:
  directory             Path to a directory or single file (prompted if omitted)

options:
  --cutoff YEAR         Skip photos from this year or later (default: 2010)
  --date-confidence 1-10
                        Minimum date confidence to write without review (default: 7)
  --xmp-only            Write XMP sidecar files only; skip ExifTool merge
  --geotag              Enable geotagging (sends place names to Nominatim)
  --geo-confidence 1-10
                        Minimum location confidence before geocoding (default: 7)
  -r, --recursive       Recursively process all subfolders
  --consensus           Use folder consensus year to correct low-confidence dates
  -y, --yes             Never prompt; use defaults for options not given, and
                        write video metadata without asking
  --videos              Process the videos in the directory instead of the photos
  --dry-run             Preview actions without modifying any files
  --redate              Also process photos that already have a date, replacing it
                        (the original is kept as <name>_original)
  --review              Decide on the photos waiting for review
  --undo                Take back what the last run wrote; repeat to go further back
  --model MODEL         LM Studio model ID to use
  --video-interval SEC  Seconds between sampled frames for video analysis (default: 30)
  --output PATH         Output .txt path for video analysis report
```

---

## How It Works

Each photo passes through a five-step pipeline:

1. **Back-of-photo detection** — if the next file in filename order appears to be a scanned back (handwriting, no scene), its text is read by the VLM (or Tesseract OCR if installed) and parsed for a date.
2. **IPTC keyword check** — existing keywords are scanned for parseable dates, which are used directly if found.
3. **VLM date estimation** — the image is sent to the local VLM with a prompt asking it to estimate the date from visual cues (fashion, technology, setting). A second request, shared with the back-of-photo check, covers time of day, scene description, setting, flash, location, and keywords, so a photo normally takes two requests.
4. **Location resolution** — if geotagging is enabled and the VLM identified a specific location with sufficient confidence, Nominatim converts it to GPS coordinates.
5. **Write decision** — dates at or above the confidence threshold are written immediately; dates below threshold (or with no date at all) are added to the review queue.

After all photos in a folder are processed, an optional **consensus pass** can rewrite low-confidence dates to the folder's majority year when a clear majority exists (at least 3 high-confidence photos, and more than 50% of them, agree).

### Review queue

Photos that cannot be dated confidently are saved in the folder's database and shown in a dark-mode `review.html` (with thumbnails) inside the processed folder. Run the interactive review at any time:

```bash
python metadata-ai.py /path/to/photos --review
```

Each photo offers four choices: **accept** the AI's guess, **enter** a different date, **skip** permanently, or **quit** (progress is saved and the session can be resumed).

### Supported formats

**Photos:** JPEG, TIFF, PNG, HEIC, WebP, DNG, CR2, CR3, NEF, ARW, RAF, ORF, RW2, RAW

**Videos:** MP4, MOV, AVI, M4V, MKV, MTS, M2TS, WMV, FLV, WebM

---

## Output files

| File | Description |
|---|---|
| `.metadata-ai.db` | SQLite database with the folder's runs, review queue and undo log |
| `review.html` | Browser-viewable review page with thumbnails and status indicators |
| `metadata-ai-report.html` | Dark-mode run summary: decade chart, keyword cloud, top locations, per-folder stats |
| `<video>_summary.txt` | Plain-text frame-by-frame analysis and summary for video files |
| `*.xmp` | XMP sidecar files (created for RAW/DNG files, or when `--xmp-only` is set) |

---

## Tips

- **Start with `--dry-run`** to see what would be written before committing to any changes.
- **Set `--cutoff`** to the year your digital camera era begins — estimates from that year onward are not written. Photos that already carry a date are skipped regardless.
- **Lower `--date-confidence`** (e.g. `5`) to write more dates automatically; raise it (e.g. `9`) to send more photos to the review queue.
- **Folder names help** — folders named `"Summer 1975"` or `"June 1962 Vacation"` are detected and passed to the VLM as high-confidence date/location hints.
- **Use `--consensus`** for rolls of film or batches scanned from the same occasion — the VLM's majority opinion corrects outliers.
- **RAW files always get XMP sidecars** regardless of the `--xmp-only` flag, since writing directly into RAW containers is unsafe.
- **Pause mid-run** by typing `p` + Enter in the terminal; the current photo finishes before pausing. Press Enter to resume, or Ctrl-C to quit (checkpoint is saved).

---

## License

GPLv3 — see [LICENSE](LICENSE) for details.

---

## Development

`metadata-ai.py` only starts the program; the code is in `metadata_ai/`:

| Module | Purpose |
|---|---|
| `cli` | Options, prompts and overall flow |
| `pipeline` | Processing folders; one outcome per photo |
| `analysis` | What a photo shows and when it was taken |
| `vlm` | Requests to the model |
| `images`, `dates`, `geo` | Opening photos, parsing dates, coordinates |
| `metadata` | Reading and writing photo tags |
| `video` | Everything about videos |
| `store`, `undo` | The database and undo |
| `review`, `report` | Review queue and run report (HTML in `templates/`) |
| `ui`, `config`, `tools` | Terminal, settings and small helpers |

The tests use a fake model, so LM Studio is not needed. Without ExifTool or ffmpeg the tests that need them are skipped.

```bash
pip install pytest
pytest
```

---

## Contributing

Issues and pull requests are welcome at [github.com/bcholodenko/Metadata-AI](https://github.com/bcholodenko/Metadata-AI)
