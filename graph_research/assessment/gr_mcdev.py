"""QuALITY v1.0.1 train-only diagnostic. These scores are not LongBench v2 results.

The source is NYU's official HTML-stripped train file. Use one question per article,
store the article and options verbatim, and read the one-based majority gold_label only
after the sample has been frozen. Selection does not use difficulty, answers or votes.
The scoring path runs the pinned upstream LongBench v2 extractor and judge assignments
without importing its model client. It issues no network requests.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import median
from tempfile import NamedTemporaryFile

if __package__:
    from .gr_data import DATA, GOLD, key, sha
else:
    from gr_data import DATA, GOLD, key, sha


REV = "f84977c40dbfef70c9cab48037b7becfc8e45f73"
RAW = DATA / "mcdev_raw/QuALITY.v1.0.1.htmlstripped.train"
URL = f"https://raw.githubusercontent.com/nyu-mll/quality/{REV}/data/v1.0.1/{RAW.name}"
RAW_SHA = "4011e9952d5395beb8ff7637b963481a400630c1bbe2f40dc0d83f5d59f926ed"
PRED = Path(__file__).resolve().with_name("gr_official") / "lb2/pred.py"
PRED_SHA = "ab63f77866a1c0dc770582bc3fe6b014c3b4be4667399b0ee267075780c6a138"
TOK_SHA = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
INPUT = DATA / "mcdev.jsonl"
LABELS = GOLD / "mcdev.json"
INFO = DATA / "mcdev_manifest.json"
SEED = "graphresearch-quality-train-v1:"
N = 48


def dump(path, data, lines=False):
    with NamedTemporaryFile("w", dir=path.parent, prefix="mcdev-", encoding="utf8",
                            newline="\n", delete=False) as f:
        if lines:
            for x in data:
                f.write(json.dumps(x, ensure_ascii=False, separators=(",", ":")) + "\n")
        else:
            json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
    Path(f.name).replace(path)


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            yield json.loads(line)


def excluded():
    ids, questions, hashes = set(), set(), {}
    manifest = json.loads((DATA / "manifest.json").read_text())
    manifest["longdev"] = json.loads((DATA / "longdev_manifest.json").read_text())
    for split in ("lb1", "lb2", "hot", "dev", "longdev"):
        path = DATA / (split + ".jsonl")
        hashes[split] = sha(path)
        if hashes[split] != manifest[split]["input_sha256"]:
            raise ValueError("changed exclusion input " + split)
        for item in read(path):
            ids.add(item["id"])
            questions.add(key(item["question"]))
    return ids, questions, hashes


def build(fetch):
    from tokenizers import Tokenizer
    if fetch and not RAW.exists():
        from urllib.request import urlretrieve
        RAW.parent.mkdir(exist_ok=True)
        part = RAW.with_suffix(".part")
        urlretrieve(URL, part)
        if sha(part) != RAW_SHA:
            raise ValueError("wrong QuALITY download")
        part.replace(RAW)
    if sha(RAW) != RAW_SHA:
        raise ValueError("incorrect QuALITY source")
    tokenizer = Path(os.environ["MODEL"]) / "tokenizer.json"
    if sha(tokenizer) != TOK_SHA:
        raise ValueError("different Qwen3 tokenizer")
    tok = Tokenizer.from_file(str(tokenizer))
    blocked_ids, blocked, hashes = excluded()
    words = [set(q.split()) for q in blocked]
    candidates = []
    for item in read(RAW):
        for q in item["questions"]:
            candidates.append((item["article_id"], dict(id=q["question_unique_id"], task="longbench_v2",
                              question=q["question"], choices=q["options"], context=item["article"])))
    if (len(candidates) != 2523 or len({r["id"] for _, r in candidates}) != 2523
            or len({i for i, _ in candidates}) != 150):
        raise ValueError("invalid QuALITY train release")
    candidates.sort(key=lambda pair: hashlib.sha256((SEED + pair[1]["id"]).encode()).digest())
    used, contexts, sizes, rows = set(), set(), [], []
    for article, r in candidates:
        question = key(r["question"])
        if (article in used or r["id"] in blocked_ids or question in blocked or not question
                or r["context"] in contexts or len(r["choices"]) != 4):
            continue
        terms = set(question.split())
        if any(5 * len(terms & t) >= 4 * len(terms | t) for t in words):
            continue
        count = len(tok.encode(r["context"], add_special_tokens=False).ids)
        if count <= 3000:
            continue
        rows.append(r)
        sizes.append(count)
        used.add(article)
        contexts.add(r["context"])
        blocked.add(question)
        words.append(terms)
        if len(rows) == N:
            break
    if len(rows) != N:
        raise ValueError("not enough independent long training articles")
    dump(INPUT, rows, lines=True)
    frozen = sha(INPUT)
    selected = {r["id"] for r in rows}
    labels = {q["question_unique_id"]: int(q["gold_label"]) for item in read(RAW)
              for q in item["questions"] if q["question_unique_id"] in selected}
    if labels.keys() != selected or not set(labels.values()) <= {1, 2, 3, 4}:
        raise ValueError("invalid labels for frozen sample")
    dump(LABELS, [dict(id=r["id"], answer="ABCD"[labels[r["id"]] - 1]) for r in rows])
    lengths = dict(min=min(sizes), median=median(sizes), max=max(sizes))
    dump(INFO, dict(dataset="NYU QuALITY v1.0.1 HTML-stripped train", source=URL, source_sha256=RAW_SHA,
                    source_git_blob="cb16a11b32099774dd0a66f0bfbc67a3926b95c3", seed=SEED, train_n=2523,
                    n=N, unique_articles=len(used), diagnostic_only=True, input_sha256=frozen,
                    key_sha256=sha(LABELS), excluded_inputs=hashes, context_tokens=lengths,
                    tokenizer_sha256=TOK_SHA, scorer_sha256=PRED_SHA,
                    sampling="SHA256(seed + question_unique_id); >3000 Qwen3 tokens; unique article_id and text; "
                             "exclude exact IDs, NFKC/casefold normalized questions and token-set Jaccard >= 0.8",
                    label_mapping="gold_label 1..4 to A..D without reordering"))
    print("Frozen QuALITY training diagnostic", len(rows), len(used), lengths, frozen)


def upstream():
    if sha(PRED) != PRED_SHA:
        raise ValueError("LongBench v2 scorer hash mismatch")
    source = PRED.read_text(encoding="utf8")
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)
                and n.name == "extract_answer")
    env = {"re": re}
    exec(compile(ast.get_source_segment(source, node), str(PRED), "exec"), env)
    judge = compile("\n".join(s.strip() for s in source.splitlines()
                              if s.strip().startswith(("item['pred'] =", "item['judge'] ="))),
                    str(PRED), "exec")
    return env, judge


def score(a):
    if not 1 <= a.n <= N:
        raise ValueError("expected --n in 1..48")
    if (a.out.suffix != ".json" or a.out.resolve() in (a.pred.resolve(), INFO, DATA / "manifest.json",
            DATA / "longdev_manifest.json") or a.out.resolve().is_relative_to(GOLD)):
        raise ValueError("choose a separate JSON output")
    info = json.loads(INFO.read_text())
    if info["input_sha256"] != sha(INPUT) or info["key_sha256"] != sha(LABELS):
        raise ValueError("modified diagnostic split")
    ids = [x["id"] for x in read(INPUT)]
    known = set(ids)
    if len(ids) != N or len(known) != N:
        raise ValueError("bad diagnostic inventory")
    pred = {}
    digest = sha(a.pred)
    for n, p in enumerate(read(a.pred), 1):
        i = p["id"]
        if i not in known or i in pred or not isinstance(p.get("pred"), str):
            raise ValueError(f"unknown, duplicate or invalid prediction on line {n}")
        pred[i] = p["pred"]
    wanted = ids[:a.n]
    missing = set(wanted) - pred.keys()
    if missing or sha(a.pred) != digest:
        raise ValueError(f"{len(missing)} missing rows or changing submission; scoring refused")
    keys = json.loads(LABELS.read_text())
    if [k["id"] for k in keys] != ids:
        raise ValueError("label alignment failed")
    env, judge = upstream()
    rows = []
    for k in keys[:a.n]:
        item = {"answer": k["answer"]}
        exec(judge, env, {"item": item, "response": pred[k["id"]].strip()})
        rows.append(dict(id=k["id"], task="longbench_v2", score=int(item["judge"]),
                         parsed=item["pred"] is not None))
    hits = sum(r["score"] for r in rows)
    summary = dict(n=a.n, submitted=a.n, missing=0, correct=hits, accuracy=100*hits/a.n,
                   score=100*hits/a.n, unparsed=sum(not r["parsed"] for r in rows),
                   blank=sum(not pred[i].strip() for i in wanted))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    dump(a.out, dict(split="mcdev", diagnostic_only=True, dataset=info["dataset"], summary=summary,
                     rows=rows, input_sha256=info["input_sha256"], pred_sha256=digest, scorer_sha256=PRED_SHA))
    print("QuALITY train diagnostic only", json.dumps(summary))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("build").add_argument("--fetch", action="store_true")
    evaluate = commands.add_parser("score")
    evaluate.add_argument("--pred", type=Path, required=True)
    evaluate.add_argument("--out", type=Path, required=True)
    evaluate.add_argument("--n", type=int, default=N)
    args = parser.parse_args()
    if args.action == "build":
        build(args.fetch)
    else:
        score(args)
