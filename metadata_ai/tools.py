"""Small helpers shared by several modules."""

import shutil
import string
from pathlib import Path


def resolve_binary(name: str) -> str:
    """Return the full path to an external binary, or *name* if not found."""
    return shutil.which(name) or name


def xml_escape(s):
    """Escape special XML characters in a string."""
    if s is None:
        return ""
    return (
        str(s)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def render_template(name, **values):
    """Fill the ``${placeholders}`` of an HTML file in ``templates/``.

    Values are inserted as they are: escape text with :func:`xml_escape`.
    """
    path = Path(__file__).parent / "templates" / name
    return string.Template(path.read_text(encoding="utf-8")).substitute(values)
