"""Local viewer for the test set and the released rank 8 adapter."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
from urllib.parse import urlparse

from transformers import AutoTokenizer

from data import MODEL, RESULTS, read
from evaluate import numbers, score, splitter, trim_fragment
from generate import load_model, summarize
from train import SOURCE


def predict(article):
    raw = summarize([article], model, tokenizer)[0].strip()
    tokens = len(tokenizer(article, verbose=False).input_ids)
    return dict(raw=raw, trimmed=trim_fragment(raw, sentences), tokens=tokens, limit=SOURCE,
                flags=sorted(numbers(raw) - numbers(article)))


def example(index, seed):
    story = stories[index]
    texts = {"Lead-3": " ".join(sentences.tokenize(story["article"])[:3]),
             "BART-base": outputs["base"][story["id"]]}
    suffix = "" if seed == 42 else str(seed)
    for name, key in [("Rank 8", "tuned"), ("Rank 32", "wide")]:
        texts[name] = outputs[key + suffix][story["id"]]
    results = {name: dict(text=text, **score(story, text, sentences))
               for name, text in texts.items()}
    article = story["article"]
    return dict(**story, results=results, count=len(stories),
                visible=tokenizer.decode(tokenizer(article, truncation=True, max_length=SOURCE).input_ids,
                                         skip_special_tokens=True))


class Handler(BaseHTTPRequestHandler):
    def reply(self, body, mime="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            self.reply(Path("demo/index.html").read_bytes(), "text/html")
            return
        parts = path.split("/")
        if len(parts) == 4 and parts[1] == "story" and parts[2].isdecimal() and parts[3] in ("42", "43", "44"):
            i = int(parts[2])
            if 0 <= i < len(stories):
                self.reply(example(i, int(parts[3])))
                return
        self.send_error(404)

    def do_POST(self):
        if self.path != "/summarize" or self.headers.get_content_type() != "application/json":
            self.send_error(400)
            return
        try:
            n = int(self.headers["Content-Length"])
            if not 0 < n <= 100000:
                raise ValueError
            text = json.loads(self.rfile.read(n))["article"]
            if not isinstance(text, str) or not text.strip():
                raise ValueError
        except (ValueError, KeyError, TypeError):
            self.send_error(400)
            return
        self.reply(predict(text))


if __name__ == "__main__":
    stories = read("test")
    outputs = {key: json.loads((RESULTS / f"{key}.json").read_text())
               for key in ["base", "tuned", "wide", "tuned43", "wide43", "tuned44", "wide44"]}
    sentences = splitter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = load_model("adapter")
    server = HTTPServer(("127.0.0.1", 8765), Handler)
    print("Open http://127.0.0.1:8765 and press Ctrl+C to stop the server.", flush=True)
    server.serve_forever()
