"""Loopback-only BrowseComp-Plus BM25, without a JVM bridge Python dependency.

Matches texttron/BrowseComp-Plus 046949032b0328319cc9a02663a759ec601d9402
searcher/searchers/bm25_searcher.py and searcher/tools.py (MCP, not Search-R1).
For each ranked hit, the field 'text' is the MCP 'snippet'. No extra fields from
the index are sent to the agent. Each call is independent; queries are not logged.
"""
import argparse
import base64
import hashlib
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import signal
import subprocess
import threading


HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "private" / "gr2"


def verify_index(index):
    manifest = index.parent / "bm25.sha256"
    if not manifest.is_file():
        # The checked download may have produced only the pinned HF file list.
        from graph_research.retrieval.download_bm25 import check
        files = json.loads((index.parent / "bm25.files.json").read_bytes())
        if len(files) != 15 or not all(check(index / Path(f["path"]).name, f) for f in files):
            raise RuntimeError("incomplete or incorrect BM25 index")
        return
    lines = manifest.read_text().splitlines()
    if len(lines) != 15:
        raise RuntimeError("unexpected BM25 file manifest")
    for line in lines:
        expected, filename = line.split()
        digest = hashlib.sha256()
        with (index / Path(filename).name).open("rb") as src:
            for chunk in iter(lambda: src.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise RuntimeError("BM25 checksum failed: " + filename)


def snippet(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False)
    return tokenizer.decode(ids[:512], skip_special_tokens=True) if len(ids) > 512 else text


class Searcher:
    def __init__(self, args):
        from transformers import AutoTokenizer
        verify_index(args.index)
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(args.tokenizer), local_files_only=True, trust_remote_code=False)
        self.pipe_lock = threading.Lock()
        (BASE / "tmp").mkdir(exist_ok=True)
        self.process = subprocess.Popen([
            str(args.java), "-Xms64m", "-Xmx1500m", "-XX:ActiveProcessorCount=4",
            "-Djava.io.tmpdir=" + str(BASE / "tmp"), "--class-path", str(args.jar),
            str(HERE / "LuceneBridge.java"), str(args.index)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        ready = self.process.stdout.readline().decode().strip().split("\t")
        if len(ready) != 3 or ready[0] != "READY" or int(ready[1]) <= 0:
            self.close()
            raise RuntimeError("LuceneBridge did not load the requested index")
        self.info = {"documents": int(ready[1]), "similarity": ready[2], "max_k": 5,
                     "snippet_tokens": 512, "tokenizer": "Qwen/Qwen3-0.6B"}

    def search(self, query, k):
        if not isinstance(query, str) or not query.strip() or type(k) is not int or not 1 <= k <= 5:
            raise ValueError("expected a non-empty query and integer k between 1 and 5")
        request = str(k).encode() + b"\t" + base64.b64encode(query.encode()) + b"\n"
        with self.pipe_lock:
            self.process.stdin.write(request)
            self.process.stdin.flush()
            reply = self.process.stdout.readline().strip()
            if not reply.isdigit() or int(reply) > k:
                raise RuntimeError("LuceneBridge search failed: " + reply[:48].decode(errors="replace"))
            lines = [self.process.stdout.readline() for _ in range(int(reply))]
        output = []
        for line in lines:
            docid, score, raw = line.rstrip(b"\n").split(b"\t")
            contents = json.loads(base64.b64decode(raw))["contents"]
            output.append({"docid": base64.b64decode(docid).decode(),
                           "score": float(score), "text": snippet(self.tokenizer, contents)})
        return output

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait(timeout=5)
        self.process.stdout.close()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, data):
        body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/health":
            return self.reply(404, {})
        engine = self.server.engine
        self.reply(200 if engine.process.poll() is None else 503, engine.info)

    def do_POST(self):
        if self.path != "/search":
            return self.reply(404, {})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 1_048_576:
                return self.reply(413, {})
            request = json.loads(self.rfile.read(size))
            if not isinstance(request, dict):
                raise ValueError
            results = self.server.engine.search(request.get("query"), request.get("k", 5))
        except (TypeError, ValueError, UnicodeError):
            return self.reply(400, {"error": "invalid request"})
        except Exception as exc:
            print("retrieval failure", type(exc).__name__, flush=True)
            return self.reply(503, {"error": "retrieval failure"})
        self.reply(200, results)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=18920)
    p.add_argument("--index", type=Path, default=BASE / "indexes/bm25")
    p.add_argument("--java", type=Path, default=BASE / "jdk/bin/java")
    p.add_argument("--jar", type=Path, default=BASE / "lucene/pyserini/resources/jars/anserini-1.1.1-fatjar.jar")
    p.add_argument("--tokenizer", type=Path, default=BASE / "qwen_tokenizer")
    args = p.parse_args()

    def stop(_sig, _frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        engine = server.engine = Searcher(args)
        try:
            print("READY", args.port, json.dumps(engine.info), flush=True)
            server.serve_forever()
        finally:
            engine.close()


if __name__ == "__main__":
    main()
