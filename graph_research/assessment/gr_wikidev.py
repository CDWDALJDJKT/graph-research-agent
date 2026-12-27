"""Unmasked English QAngaroo WikiHop training diagnostic. This is not a LongBench score.

Source and license information: https://qangaroo.cs.ucl.ac.uk/ (CC BY-SA 3.0).
The Parquet snapshot is the public community-datasets/qangaroo mirror's wikihop/train,
not masked_wikihop. Use the raw query, the original ordered candidates and all supports.
Sort on total whitespace-separated English words in supports, with SHA256(id) as tie break.
Keep at most one subject, and reject exact or near-duplicate questions. Sort the retained
sample by SHA256(id) to reserve the second half for a separate confirmation pass.
No labels are loaded during selection. The scorer uses the pinned official LongBench v2
extractor and judge from gr_mcdev. Missing question IDs invalidate the requested partition.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from statistics import median

if __package__:
    from .gr_data import DATA, GOLD, key, sha
    from .gr_mcdev import TOK_SHA, PRED_SHA, dump, read, upstream
else:
    from gr_data import DATA, GOLD, key, sha
    from gr_mcdev import TOK_SHA, PRED_SHA, dump, read, upstream


REV = "a6842a0767a929f86efd2aa1d7a18f4a6d954266"
URL = ("https://huggingface.co/datasets/community-datasets/qangaroo/resolve/"
       + REV + "/wikihop/train-00000-of-00001.parquet")
RAW_SHA = "e60c581c298c65870c465c440dc5e0a7b1a40b26e2027709bda3a4f8c1d30553"
RAW = DATA / "wikidev_raw/wikihop.train.parquet"
INPUT = DATA / "wikidev.jsonl"
GOLD_FILE = GOLD / "wikidev.json"
INFO = DATA / "wikidev_manifest.json"
MAXIMUM = 96


def order(i):
    return hashlib.sha256(i.encode("utf8")).digest()


def exclusion_sets():
    ids, questions, hashes = set(), set(), {}
    manifest = json.loads((DATA / "manifest.json").read_text())
    for name in ("longdev", "mcdev"):
        manifest[name] = json.loads((DATA / (name + "_manifest.json")).read_text())
    for name in ("lb1", "lb2", "hot", "dev", "longdev", "mcdev"):
        path = DATA / (name + ".jsonl")
        hashes[name] = sha(path)
        if hashes[name] != manifest[name]["input_sha256"]:
            raise ValueError("changed exclusion set: " + name)
        for item in read(path):
            ids.add(item["id"])
            questions.add(key(item["question"]))
    return ids, questions, hashes


def train(columns):
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(RAW).iter_batches(batch_size=256, columns=columns):
        yield from batch.to_pylist()


def select(meta):
    blocked_ids, blocked_q, meta["excluded_input_sha256"] = exclusion_sets()
    token_sets = [set(q.split()) for q in blocked_q]
    seen, pool, counts, filtered = set(), [], Counter(), Counter()
    for x in train(["id", "query", "supports", "candidates"]):
        if x["id"] in seen:
            raise ValueError("duplicate source ID")
        seen.add(x["id"])
        options = x["candidates"]
        counts[len(options)] += 1
        if len(options) != 4 or len(set(options)) != 4 or len({key(t) for t in options}) != 4:
            continue
        docs = x["supports"]
        size = sum(len(d.split()) for d in docs)
        pool.append((size, x))
    if len(seen) != 43738:
        raise ValueError("unexpected WikiHop train size")
    meta.update(train_n=len(seen), options_histogram=dict(sorted(counts.items())),
                four_distinct_n=len(pool))
    rows, subjects, lengths = [], set(), {}
    for size, x in sorted(pool, key=lambda pair: (-pair[0], order(pair[1]["id"]))):
        parts = x["query"].split(maxsplit=1)
        subject = key(parts[1]) if len(parts) == 2 else ""
        question = key(x["query"])
        if not subject or subject in subjects:
            filtered["missing_or_repeated_subject"] += 1
            continue
        if x["id"] in blocked_ids or question in blocked_q:
            filtered["exact_id_or_question"] += 1
            continue
        words = set(question.split())
        if any(5 * len(words & t) >= 4 * len(words | t) for t in token_sets):
            filtered["near_question"] += 1
            continue
        context = "\n\n".join(x["supports"])
        rows.append(dict(id=x["id"], task="longbench_v2", question=x["query"],
                         choices=x["candidates"], context=context))
        lengths[x["id"]] = dict(words=size, chars=sum(map(len, x["supports"])),
                                docs=len(x["supports"]))
        subjects.add(subject)
        blocked_q.add(question)
        token_sets.append(words)
        if len(rows) == MAXIMUM:
            break
    if len(rows) < 32:
        raise ValueError("fewer than 32 independent native four-option questions")
    if len(rows) % 2:
        rows.pop()
    meta["excluded_while_selecting"] = filtered
    rows.sort(key=lambda r: order(r["id"]))
    return rows, lengths


def distribution(values):
    return dict(min=min(values), median=median(values), max=max(values), mean=sum(values) / len(values))


def build(fetch):
    from tokenizers import Tokenizer
    if fetch and not RAW.exists():
        from urllib.request import urlretrieve
        RAW.parent.mkdir(exist_ok=True)
        part = RAW.with_suffix(".part")
        urlretrieve(URL, part)
        if sha(part) != RAW_SHA:
            raise ValueError("wrong WikiHop download")
        part.replace(RAW)
    if sha(RAW) != RAW_SHA:
        raise ValueError("wrong WikiHop version")
    tokenizer = Path(os.environ["MODEL"]) / "tokenizer.json"
    if sha(tokenizer) != TOK_SHA:
        raise ValueError("wrong Qwen3 tokenizer")
    tok = Tokenizer.from_file(str(tokenizer))
    meta = dict(dataset="QAngaroo WikiHop unmasked English train", diagnostic_only=True,
                site="https://qangaroo.cs.ucl.ac.uk/", source=URL, source_sha256=RAW_SHA,
                source_license="CC BY-SA 3.0", scorer_sha256=PRED_SHA, tokenizer_sha256=TOK_SHA,
                ranking="total whitespace words across supports descending; ties by SHA256(UTF8(id)) ascending",
                format="query and candidates verbatim; all original supports joined by two line feeds",
                exclusion="ID, NFKC casefold question, or token set Jaccard >= 0.8; distinct normalized "
                          "subjects (query remainder after the relation token)",
                order="SHA256(UTF8(id)) ascending; first half development, second half confirmation")
    rows, lengths = select(meta)
    for r in rows:
        lengths[r["id"]]["tokens"] = len(tok.encode(r["context"], add_special_tokens=False).ids)
    half = len(rows) // 2
    meta.update(n=len(rows), half_n=half, distinct_subjects=len(rows), selected_options_histogram={4: len(rows)})
    for name, group in (("all", rows), ("dev", rows[:half]), ("confirm", rows[half:])):
        meta[name] = {k: distribution([lengths[x["id"]][k] for x in group])
                      for k in ("words", "chars", "docs", "tokens")}
    dump(INPUT, rows, lines=True)
    meta["input_sha256"] = sha(INPUT)
    # The label column is loaded only after the complete unlabelled input and order are fixed.
    ids = {r["id"] for r in rows}
    answers = {r["id"]: r["answer"] for r in train(["id", "answer"]) if r["id"] in ids}
    labels = []
    for r in rows:
        answer = answers[r["id"]]
        if r["choices"].count(answer) != 1:
            raise ValueError("cannot locate official answer in a frozen candidate list")
        labels.append({"id": r["id"], "answer": "ABCD"[r["choices"].index(answer)]})
    dump(GOLD_FILE, labels)
    meta["key_sha256"] = sha(GOLD_FILE)
    dump(INFO, meta)
    print(json.dumps({k: meta[k] for k in ("n", "half_n", "four_distinct_n", "all", "input_sha256")}))


def score(a):
    meta = json.loads(INFO.read_text())
    if sha(INPUT) != meta["input_sha256"] or sha(GOLD_FILE) != meta["key_sha256"]:
        raise ValueError("modified diagnostic data")
    if (a.out.resolve() == a.pred.resolve() or a.out.suffix != ".json"
            or a.out.resolve().is_relative_to(DATA)):
        raise ValueError("choose a separate result JSON outside the data directory")
    ids = [r["id"] for r in read(INPUT)]
    half = meta["half_n"]
    if len(ids) != len(set(ids)) or len(ids) != 2 * half or ids != sorted(ids, key=order):
        raise ValueError("invalid diagnostic population")
    if a.n is not None and (a.part != "dev" or not 1 <= a.n <= half):
        raise ValueError("--n only selects a prefix of the development half")
    chosen = ids[:a.n or half] if a.part == "dev" else ids[half:]
    digest = sha(a.pred)
    pred = {}
    for n, r in enumerate(read(a.pred), 1):
        i = r["id"]
        if i not in ids or i in pred or not isinstance(r.get("pred"), str):
            raise ValueError(f"unknown, duplicate or invalid prediction on line {n}")
        pred[i] = r["pred"]
    if set(chosen) - pred.keys() or digest != sha(a.pred):
        raise ValueError("missing predictions or changing submission; scoring refused")
    keys = json.loads(GOLD_FILE.read_text())
    if [k["id"] for k in keys] != ids:
        raise ValueError("misaligned diagnostic labels")
    env, judge = upstream()
    results = []
    for k in keys:
        i = k["id"]
        if i not in chosen:
            continue
        item = {"answer": k["answer"]}
        exec(judge, env, {"item": item, "response": pred[i].strip()})
        results.append(dict(id=i, task="longbench_v2", score=int(item["judge"]),
                            parsed=item["pred"] is not None))
    hits, size = sum(r["score"] for r in results), len(results)
    summary = dict(n=size, correct=hits, accuracy=100 * hits / size, score=100 * hits / size,
                   missing=0, blank=sum(not pred[i].strip() for i in chosen),
                   unparsed=sum(not r["parsed"] for r in results))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    dump(a.out, dict(split="wikidev", part=a.part, diagnostic_only=True, summary=summary, rows=results,
                     input_sha256=meta["input_sha256"], scorer_sha256=PRED_SHA, pred_sha256=digest))
    print("WikiHop train diagnostic only", a.part, json.dumps(summary))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("build").add_argument("--fetch", action="store_true")
    evaluate = commands.add_parser("score")
    evaluate.add_argument("--pred", type=Path, required=True)
    evaluate.add_argument("--out", type=Path, required=True)
    evaluate.add_argument("--part", choices=["dev", "confirm"], default="dev")
    evaluate.add_argument("--n", type=int)
    args = parser.parse_args()
    if args.action == "build":
        build(args.fetch)
    else:
        score(args)
