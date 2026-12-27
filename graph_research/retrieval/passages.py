"""Offline BrowseComp-Plus corpus access. Build once with python -m v2bench.passages.

Uses the official Tevatron/browsecomp-plus-indexes BM25 stored fields, in
Lucene order, following texttron/BrowseComp-Plus searchers/bm25_searcher.py.
Raw text and the derived database are private research data. Retain the
upstream data terms and rights of the original sources. Do not publish or
redistribute the index, database or passages with this code.

This is an internal retrieval backend. Top-30 candidates and full contents
are separate from the official top-5, 512-token agent-facing tool protocol.
"""
import base64
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import struct
import subprocess
import tempfile
import threading
import zlib


HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "private/gr2"
INDEX = BASE / "indexes/bm25"
DB = BASE / "corpus/passages.sqlite3"
JAR = BASE / "lucene/pyserini/resources/jars/anserini-1.1.1-fatjar.jar"
COUNT = 100195


def _source(verify=False):
    """Bind the cache to the existing verified offline download manifest."""
    manifest = INDEX.parent / "bm25.sha256"
    if manifest.is_file():
        if verify:
            if __package__:
                from .bm25_service import verify_index
            else:
                from bm25_service import verify_index
            verify_index(INDEX)
    else:
        manifest = INDEX.parent / "bm25.files.json"
        if verify:
            if __package__:
                from .download_bm25 import check
            else:
                from graph_research.retrieval.download_bm25 import check
            files = json.loads(manifest.read_bytes())
            if len(files) != 15 or not all(check(INDEX / Path(f["path"]).name, f) for f in files):
                raise ValueError("BM25 source verification failed")
    return hashlib.sha256(manifest.read_bytes()).hexdigest()


def _read(stream, n):
    if n < 0:
        raise ValueError("Invalid Lucene frame length")
    data = stream.read(n)
    if len(data) != n:
        raise EOFError("Truncated Lucene frame")
    return data


def _int(stream):
    return struct.unpack(">i", _read(stream, 4))[0]


def _string(stream):
    return _read(stream, _int(stream)).decode("utf-8")


def _stop(proc):
    if proc.poll() is None:
        if proc.stdin is None:  # Early abort during an export.
            proc.kill()
        else:
            try:
                proc.stdin.close()
            except BrokenPipeError:
                pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    if proc.stdin:
        proc.stdin.close()
    proc.stdout.close()


def _start(mode):
    (BASE / "tmp").mkdir(exist_ok=True, mode=0o700)
    proc = subprocess.Popen([
        str(BASE / "jdk/bin/java"), "-Xms64m", "-Xmx1500m", "-XX:ActiveProcessorCount=4",
        "-Djava.io.tmpdir=" + str(BASE / "tmp"), "--class-path", str(JAR),
        str(HERE / "Passages.java"), str(INDEX), mode],
        stdin=subprocess.PIPE if mode == "search" else subprocess.DEVNULL,
        stdout=subprocess.PIPE, bufsize=262144)
    try:
        if _read(proc.stdout, 4) != b"BCP1" or _int(proc.stdout) != COUNT:
            raise ValueError("Unexpected BrowseComp-Plus index or protocol")
        return proc
    except BaseException:
        _stop(proc)
        raise


def _export(db, source):
    # The database is new, unpublished and disposable until the final rename.
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("PRAGMA cache_size=-8192")
    db.execute("CREATE TABLE docs(lucene_id INTEGER PRIMARY KEY, docid TEXT NOT NULL UNIQUE,"
               " contents BLOB NOT NULL)")
    db.execute("CREATE TABLE metadata(manifest_sha256 TEXT, documents INTEGER)")
    proc = _start("dump")
    try:
        for i in range(COUNT):
            if _int(proc.stdout) != i:
                raise ValueError("Index position mismatch")
            docid = _string(proc.stdout)
            # Match the official get_document, including whitespace and Unicode.
            text = json.loads(_string(proc.stdout))["contents"]
            if not docid or not isinstance(text, str):
                raise ValueError(f"Invalid stored document at index position {i}")
            db.execute("INSERT INTO docs VALUES (?, ?, ?)",
                       (i, docid, zlib.compress(text.encode("utf-8"), level=1)))
            if (i + 1) % 10000 == 0:
                print(f"Exported {i + 1}/{COUNT}", flush=True)
        if proc.stdout.read(1) or proc.wait() != 0:
            raise RuntimeError("Unexpected end of Lucene export")
    finally:
        _stop(proc)
    db.execute("INSERT INTO metadata VALUES (?, ?)", (source, COUNT))
    db.commit()


def _validate(db, source):
    if (db.execute("SELECT * FROM metadata").fetchall() != [(source, COUNT)]
            or db.execute("SELECT count(*) FROM docs").fetchone() != (COUNT,)):
        raise ValueError("Incomplete corpus or BM25 manifest mismatch")


def _open(path):
    return sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True, check_same_thread=False)


def build() -> Path:
    """Stream all documents once. Existing complete databases are reused."""
    DB.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if DB.exists():
        with closing(_open(DB)) as db:
            _validate(db, _source())
        return DB
    source = _source(verify=True)
    fd, name = tempfile.mkstemp(dir=DB.parent, prefix=".passages-", suffix=".tmp")
    os.close(fd)
    tmp = Path(name)
    try:
        with closing(sqlite3.connect(tmp)) as db:
            _export(db, source)
        with closing(_open(tmp)) as db:
            _validate(db, _source())
        try:
            os.link(tmp, DB)  # Publish atomically without overwriting another completed build.
        except FileExistsError:
            with closing(_open(DB)) as db:
                _validate(db, source)
    finally:
        tmp.unlink(missing_ok=True)
    return DB


class Corpus:
    """Share one instance across threads. The BM25 JVM starts on the first search."""

    def __init__(self):
        if not DB.is_file():
            raise FileNotFoundError("Run python -m v2bench.passages before opening Corpus")
        self._db = _open(DB)
        try:
            _validate(self._db, _source())
        except BaseException:
            self._db.close()
            raise
        self._proc = None
        self._db_lock = threading.Lock()
        self._pipe_lock = threading.Lock()

    def get(self, docid: str) -> str:
        with self._db_lock:
            if self._db is None:
                raise RuntimeError("Corpus closed")
            row = self._db.execute("SELECT contents FROM docs WHERE docid=?", (docid,)).fetchone()
        if row is None:
            raise KeyError(docid)
        return zlib.decompress(row[0]).decode("utf-8")

    def search(self, query: str, k: int = 30) -> list[dict]:
        if not isinstance(query, str) or not query.strip() or type(k) is not int or not 1 <= k <= 30:
            raise ValueError("Expected nonempty query and integer k in [1, 30]")
        request = str(k).encode() + b"\t" + base64.b64encode(query.encode("utf-8")) + b"\n"
        with self._pipe_lock:
            if self._db is None:
                raise RuntimeError("Corpus closed")
            if self._proc is None:
                self._proc = _start("search")
            proc = self._proc
            try:
                proc.stdin.write(request)
                proc.stdin.flush()
                n = _int(proc.stdout)
                if n == -1:
                    raise RuntimeError("Lucene query failed: " + _string(proc.stdout))
                if not 0 <= n <= k:
                    raise ValueError("Unexpected Lucene hit count")
                return [{"docid": _string(proc.stdout),
                         "score": struct.unpack(">f", _read(proc.stdout, 4))[0]} for _ in range(n)]
            except (OSError, EOFError, ValueError):
                self._proc = None
                _stop(proc)
                raise

    def close(self):
        with self._pipe_lock, self._db_lock:
            if self._db is not None:
                self._db.close()
                self._db = None
            if self._proc is not None:
                _stop(self._proc)
                self._proc = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


if __name__ == "__main__":
    print(build(), flush=True)
