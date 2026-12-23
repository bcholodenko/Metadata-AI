"""Import the program afresh for each test, and stand in for the model."""
import http.server
import importlib
import json
import os
import pathlib
import sys
import threading

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent


@pytest.fixture
def app(monkeypatch):
    # A fresh import for every test: some modules keep state between photos.
    for name in [n for n in sys.modules if n.split(".")[0] == "metadata_ai"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(ROOT))
    importlib.import_module("metadata_ai.cli")
    module = sys.modules["metadata_ai"]
    module.backs = set()     # filenames the fake model calls photo backs
    module.asked = []        # filenames sent to the fake model

    def ask_fields(prompt, fields, image_path=None, max_tokens=600):
        name = os.path.basename(image_path)
        module.asked.append(name)
        reply = dict.fromkeys(fields, "")
        if "is_back" not in fields:
            reply.update(date="1975", confidence="9")
        elif name in module.backs:
            reply.update(is_back="yes", back_date="1960")
        else:
            reply.update(is_back="no", time="noon", scene="A lawn.", setting="outdoor",
                         flash="no", keywords="lawn, picnic")
        return reply

    module.real_ask_fields = module.vlm.ask_fields
    monkeypatch.setattr(module.vlm, "ask_fields", ask_fields)
    monkeypatch.setattr(module.dates, "normalize_date_with_model", lambda text: None)
    return module


@pytest.fixture
def server():
    """A fake LM Studio.  Set ``server.mode`` to change how it behaves.

    ``json``       honours JSON schemas
    ``text``       rejects them, and answers line by line
    ``ignores``    accepts them but answers line by line anyway, in markdown
    ``thinking``   runs out of tokens unless given a few thousand
    ``reasoning``  puts the JSON in the reasoning field
    ``broken``     rejects every request
    ``slow``       takes a minute to answer
    """
    answers = {
        "is_back": "no", "back_date": "none", "back_text": "none", "time": "noon",
        "scene": "A lawn.", "setting": "outdoor", "flash": "no", "location": "Paris",
        "location_confidence": 9, "keywords": ["lawn", "vintage", "Picnic"],
        "date": "1975", "confidence": 9, "description": "a lawn", "title": "none",
        "genre": "Family", "artist": "none",
    }

    class Handler(http.server.BaseHTTPRequestHandler):
        def reply(self, body, status=200):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.reply({"object": "list", "data": [{"id": "fake", "object": "model"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            httpd.requests.append(body)
            schema = body.get("response_format", {}).get("json_schema", {}).get("schema")
            mode = httpd.mode
            if mode == "slow":
                httpd.release.wait(60)
                return
            if mode == "broken" or (mode == "text" and schema):
                return self.reply({"error": "bad request"}, 400)
            message, finish = {"role": "assistant", "content": ""}, "stop"
            if schema and mode != "ignores":
                text = json.dumps({k: answers[k] for k in schema["properties"]})
            else:
                text = "\n".join(
                    f"**{k.upper()}:** {', '.join(v) if isinstance(v, list) else v}"
                    for k, v in answers.items())
            if mode == "thinking" and body["max_tokens"] < 4000:
                finish = "length"
            elif mode == "reasoning":
                message["reasoning_content"] = text
            else:
                message["content"] = text
            self.reply({"id": "x", "object": "chat.completion", "created": 0, "model": "fake",
                        "choices": [{"index": 0, "finish_reason": finish, "message": message}]})

        def log_message(self, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.mode, httpd.requests = "json", []
    httpd.release = threading.Event()
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.release.set()
    httpd.shutdown()
    httpd.server_close()
