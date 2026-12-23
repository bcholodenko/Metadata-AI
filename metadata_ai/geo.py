"""Look up coordinates for place names."""

import time

from .ui import console, esc


# Geocoding rate limiting — Nominatim's TOS requires <= 1 request/second.
_LAST_GEOCODE_TIME    = 0.0
_GEOCODE_MIN_INTERVAL = 1.1   # seconds; small buffer over the 1 s minimum
_GEOCODE_CACHE        = {}    # location_text -> (lat, lon) or None


def geolocate(location_text):
    """Look up GPS coordinates for *location_text* via Nominatim."""
    global _LAST_GEOCODE_TIME
    if not location_text:
        return None
    # Normalise before caching so "Paris", " paris ", and "PARIS" all share
    # the same cache entry AND the same string is sent to Nominatim — fixing
    # the previous mismatch where the cache key was lowercased but the geocode
    # query used the original casing.
    normalised = location_text.strip()
    cache_key  = normalised.lower()
    if cache_key in _GEOCODE_CACHE:
        return _GEOCODE_CACHE[cache_key]
    try:
        from geopy.geocoders import Nominatim
        geolocator = Nominatim(
            user_agent="metadata-ai/1.0 (https://github.com/bcholodenko/Metadata-AI)"
        )
        elapsed = time.monotonic() - _LAST_GEOCODE_TIME
        if elapsed < _GEOCODE_MIN_INTERVAL:
            time.sleep(_GEOCODE_MIN_INTERVAL - elapsed)
        location = geolocator.geocode(normalised, timeout=10)
        _LAST_GEOCODE_TIME = time.monotonic()
        result = (location.latitude, location.longitude) if location else None
        _GEOCODE_CACHE[cache_key] = result
        return result
    except ImportError:
        console.print("      [dim]geopy not installed — skipping GPS tagging.[/dim]")
    except Exception as e:
        console.print(f"      [yellow]⚠ Geotagging error: {esc(e)}[/yellow]")
    _GEOCODE_CACHE[cache_key] = None
    return None
