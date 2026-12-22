"""Local news summarizer backed by the selected LoRA adapter."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import re

from src.data import load
from src.generate import CANDIDATES, load_generator, summarize
from src.metrics import LABELS, numbers
from src.train import SOURCE, source_text


def selected_model():
    system = load(Path("model/selection.json"))["system"]
    if system not in CANDIDATES:
        raise ValueError("The app requires a locally fine-tuned model")
    return system


def present(text):
    text = re.sub(r"[ \t]+([.,!?])(?=\s|$)", r"\1", text)
    return re.sub(r"\s*\n\s*", " ", text.strip())


def predict(article, generator):
    name, tokenizer, _ = generator
    tokens = tokenizer(source_text(name, article), verbose=False).input_ids
    raw = summarize([article], generator)[0]
    return dict(text=present(raw), missing=sorted(numbers(raw) - numbers(article)),
                tokens=len(tokens), limit=SOURCE)


class Handler(BaseHTTPRequestHandler):
    def send_body(self, body, status=200):
        html = isinstance(body, bytes)
        data = body if html else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", ("text/html" if html else "application/json") + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            page = Path(__file__).with_name("index.html").read_text()
            self.send_body(page.replace("{{model}}", LABELS[system]).encode())
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/summarize":
            return self.send_error(404)
        if self.headers.get_content_type() != "application/json":
            return self.send_error(415)
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= 200000:
                raise ValueError
            article = json.loads(self.rfile.read(n))["article"]
            if not isinstance(article, str) or not article.strip():
                raise ValueError
        except (ValueError, KeyError, TypeError):
            return self.send_body({"error": "Paste an article of up to 200 KB."}, 400)
        try:
            self.send_body(predict(article.strip(), generator))
        except RuntimeError:
            self.send_body({"error": "Generation failed. Check the terminal and retry."}, 500)
            raise


if __name__ == "__main__":
    system = selected_model()
    generator = load_generator(system, Path("model"))
    print(LABELS[system], "at http://127.0.0.1:8765", flush=True)
    HTTPServer(("127.0.0.1", 8765), Handler).serve_forever()
