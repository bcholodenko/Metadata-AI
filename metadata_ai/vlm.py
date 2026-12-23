"""Talk to the vision-language model."""

import json
import os
import re

from openai import APIConnectionError, APIStatusError, OpenAI

from . import images
from .config import CONFIG
from .ui import console, esc


MODEL_ID  = CONFIG["lm_studio"]["model"]
CLIENT    = OpenAI(
    base_url=CONFIG["lm_studio"]["url"], api_key="lm-studio",
    timeout=CONFIG["lm_studio"]["timeout_seconds"], max_retries=1,
)


class ModelError(Exception):
    """A request to the model failed, so nothing is known about the photo."""


class ModelUnavailable(Exception):
    """The model has stopped answering; continuing would achieve nothing."""


# Failed photos (or frames) in a row before checking whether the model is up.
MAX_MODEL_FAILURES = 3


def server_problem():
    """Return a description of why the model server is unusable, or ``None``."""
    url = CONFIG["lm_studio"]["url"]
    try:
        available = [
            model.id for model in
            CLIENT.with_options(timeout=5, max_retries=0).models.list().data
        ]
    except APIConnectionError:
        return f"Cannot reach LM Studio at {url}. Start its local server and try again."
    except Exception:
        return None   # reachable, but it does not offer a model list
    if available and MODEL_ID not in available:
        console.print(
            f"[yellow]⚠ Model '{esc(MODEL_ID)}' is not in the server's list "
            f"({esc(', '.join(available[:5]))}).[/yellow]"
        )
    return None


def model_responds():
    """Return ``True`` if the model answers a minimal text request."""
    try:
        CLIENT.with_options(timeout=60, max_retries=0).chat.completions.create(
            model=MODEL_ID, max_tokens=1,
            messages=[{"role": "user", "content": "Reply with OK."}],
        )
        return True
    except Exception:
        return False


# Extra room for models that think before answering.  Raised for the rest of
# the run once a reply is cut off by its token limit.
THINKING_TOKENS = 4096
_extra_tokens   = 0

# Turned off for the rest of the run if the server rejects JSON schemas.
_use_json_schema = True


def chat(prompt, image_path=None, max_tokens=600, schema=None):
    """Send one request to the model and return its reply text.

    Returns ``""`` when the image itself cannot be opened.  Raises
    :class:`ModelError` when the request fails.
    """
    global _extra_tokens
    content = prompt
    if image_path is not None:
        try:
            base64_image = images.get_jpeg_base64(image_path)
        except Exception as e:
            console.print(f"      [red]Could not open image {esc(os.path.basename(image_path))}: {e}[/red]")
            return ""
        content = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}},
        ]
    options = {}
    if schema:
        options["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "reply", "strict": True, "schema": schema},
        }

    while True:
        extra = _extra_tokens
        try:
            choice = CLIENT.chat.completions.create(
                model=MODEL_ID, max_tokens=max_tokens + extra,
                messages=[{"role": "user", "content": content}], **options,
            ).choices[0]
        except Exception as e:
            raise ModelError(f"VLM request failed: {e}") from e
        if choice.finish_reason == "length" and not extra:
            _extra_tokens = THINKING_TOKENS
            continue
        break

    reply = choice.message.content or ""
    if schema and not reply.strip():
        # Some thinking models return the JSON in the reasoning field.
        reply = getattr(choice.message, "reasoning_content", None) or ""
    return re.sub(r'<think>.*?</think>', '', reply, flags=re.DOTALL).strip()


def ask_vlm(image_path, prompt, max_tokens=600):
    """Send an image to the local VLM and return the text response."""
    return chat(prompt, image_path, max_tokens)


def _field_text(value):
    """Return a reply value as plain text; ``""`` for none or unknown."""
    if isinstance(value, bool):
        value = "yes" if value else "no"
    elif isinstance(value, list):
        value = ", ".join(str(v) for v in value)
    text = clean_field("" if value is None else str(value))
    return "" if text.lower().rstrip(".") in ("none", "unknown", "n/a", "null") else text


def parse_fields(reply, fields):
    """Read *fields* from a JSON reply, or from ``NAME: value`` lines."""
    start, end = reply.find("{"), reply.rfind("}")
    if 0 <= start < end:
        try:
            data = json.loads(reply[start:end + 1])
            data = {str(k).lower(): v for k, v in data.items()}
            return {name: _field_text(data.get(name)) for name in fields}
        except ValueError:
            pass
    found = {}
    for name in fields:
        m = re.search(rf'^[\s*_#>-]*{name}[*_\s]*:[ \t]*(.*)$', reply, re.MULTILINE | re.IGNORECASE)
        found[name] = _field_text(m.group(1)) if m else ""
    return found


def ask_fields(prompt, fields, image_path=None, max_tokens=600):
    """Ask the model for named values and return them as a dict of strings.

    *fields* maps each name to ``(instruction, json_schema_type)``.  The
    server is asked to enforce a JSON schema; when it cannot, the same
    questions are asked in a line-by-line format.  Values the model left out
    or answered with "none" or "unknown" come back as ``""``.
    """
    global _use_json_schema
    if _use_json_schema:
        schema = {
            "type": "object",
            "properties": {name: kind for name, (_, kind) in fields.items()},
            "required": list(fields),
            "additionalProperties": False,
        }
        lines = "\n".join(f"- {name}: {what}" for name, (what, _) in fields.items())
        try:
            reply = chat(
                f"{prompt}\nReply with one JSON object with exactly these keys:\n{lines}",
                image_path, max_tokens, schema,
            )
            return parse_fields(reply, fields)
        except ModelError as e:
            cause = e.__cause__
            if not (isinstance(cause, APIStatusError) and cause.status_code in (400, 422)):
                raise
            # Either schemas are unsupported or this request is bad; the plain
            # request below tells which, and raises again in the second case.

    lines = "\n".join(f"{name.upper()}: <{what}>" for name, (what, _) in fields.items())
    reply = chat(
        f"{prompt}\nReply in EXACTLY this format, one line per field, with no other text:\n{lines}",
        image_path, max_tokens,
    )
    if _use_json_schema:
        _use_json_schema = False
        console.print("      [dim]Server does not support JSON schemas for this model — using text replies.[/dim]")
    return parse_fields(reply, fields)


def read_confidence(text, default):
    """Return a 1-10 confidence from reply text, or *default* if absent."""
    m = re.search(r'\d+', text)
    return max(1, min(10, int(m.group()))) if m else default


TEXT      = {"type": "string"}
INTEGER   = {"type": "integer"}
TEXT_LIST = {"type": "array", "items": {"type": "string"}}


def one_of(*options):
    """Return the JSON schema type for a choice between *options*."""
    return {"type": "string", "enum": list(options)}


def clean_field(s):
    """Strip markdown formatting characters from a VLM field value."""
    return re.sub(r'[*_`#]', '', s).strip() if s else s
