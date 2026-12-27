"""Build blind graph inputs and a separate offline scoring key from fixed public releases."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import unicodedata
from collections import Counter
from zipfile import ZipFile

DATA = Path(__file__).resolve().parents[1] / "private/graphdata"
RAW = DATA / "raw"
GOLD = DATA / "gold"
TASKS = {"narrativeqa": 200, "qasper": 200, "multifieldqa_en": 150,
         "hotpotqa": 200, "2wikimqa": 200, "musique": 200}
SIZES = {"lb1": 1150, "lb2": 503, "hot": 7405, "dev": 192}
MULTI = "Multi-Document QA"
HOT_BASE = "hotpotqa/hotpot_qa/resolve/1908d6afbbead072334abe2965f91bd2709910ab/distractor/"
SOURCES = {
    "longbench.zip": ("zai-org/LongBench/resolve/5e628be450b7e67fb7ae6e201bd6d8f7056f7672/data.zip",
                      "cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64"),
    "longbench_v2.json": ("zai-org/LongBench-v2/resolve/2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9/data.json",
                          "15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2"),
    "hot.parquet": (HOT_BASE + "validation-00000-of-00001.parquet",
                    "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6"),
    "train0.parquet": (HOT_BASE + "train-00000-of-00002.parquet",
                       "76d3bb3048a7cc73c1958107c0c5872a00d7e7d00c105b81e92f6769e7822e68"),
    "train1.parquet": (HOT_BASE + "train-00001-of-00002.parquet",
                       "713661628434fbb19fff7392e2e321e4ed107e3c7c7784d0690946e5f722763f"),
}
SEED = "graphresearch-hotpot-train-v1:"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ensure_files(fetch):
    import urllib.request
    RAW.mkdir(parents=True, exist_ok=True)
    for filename, (source, expected) in SOURCES.items():
        path = RAW / filename
        if fetch and not path.exists():
            partial = path.with_suffix(path.suffix + ".part")
            urllib.request.urlretrieve("https://huggingface.co/datasets/" + source, partial)
            if sha(partial) != expected:
                raise ValueError("download hash mismatch: " + filename)
            partial.replace(path)
        if sha(path) != expected:
            raise ValueError("source hash mismatch: " + filename)
        path.chmod(0o600)


def key(q):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", q).casefold()))


def hot_rows(paths, columns=None):
    import pyarrow.parquet as pq
    for path in paths:
        for batch in pq.ParquetFile(RAW / path).iter_batches(batch_size=512, columns=columns):
            yield from batch.to_pylist()


def hot_item(row):
    docs = row["context"]
    facts = row["supporting_facts"]
    x = dict(id=row["id"], question=row["question"], task="hotpot", context="",
             docs=list(zip(docs["title"], docs["sentences"], strict=True)))
    y = dict(answer=row["answer"],
             supporting_facts=list(zip(facts["title"], facts["sent_id"], strict=True)))
    return x, y


def v1():
    with ZipFile(RAW / "longbench.zip") as z:
        for task in TASKS:
            with z.open(f"data/{task}.jsonl") as f:
                for line in f:
                    r = json.loads(line)
                    yield (dict(id=r["_id"], task=task, question=r["input"], context=r["context"]),
                           dict(answers=r["answers"], all_classes=r["all_classes"]))


def v2():
    with (RAW / "longbench_v2.json").open(encoding="utf8") as f:
        for r in json.load(f):
            yield (dict(id=r["_id"], task="longbench_v2", question=r["question"], context=r["context"],
                        choices=[r["choice_" + c] for c in "ABCD"], domain=r["domain"]),
                   dict(answer=r["answer"], sub_domain=r["sub_domain"],
                        difficulty=r["difficulty"], length=r["length"]))


def development(formal, counts):
    """Order by the salted ID hash, never by labels, lengths or difficulty."""
    train = ["train0.parquet", "train1.parquet"]
    candidates = [(r["id"], key(r["question"])) for r in hot_rows(train, ["id", "question"])]
    if len(candidates) != 90447 or len({i for i, q in candidates}) != len(candidates):
        raise ValueError("unexpected HotpotQA train release")
    blocked = {i for split in formal.values() for i, q in split}
    questions = {q for split in formal.values() for i, q in split}
    tokens = [set(q.split()) for q in questions]
    chosen = []
    counts["train_n"] = len(candidates)
    counts["train_normalized_q_matches"] = sum(q in questions for _, q in candidates)
    for i, q in sorted(candidates, key=lambda pair: hashlib.sha256((SEED + pair[0]).encode()).digest()):
        t = set(q.split())
        if i in blocked or not q or q in questions:
            counts["skipped_id_or_question"] += 1
            continue
        if any(5 * len(t & s) >= 4 * len(t | s) for s in tokens):
            counts["skipped_jaccard_ge_0.8"] += 1
            continue
        chosen.append(i)
        tokens.append(t)
        questions.add(q)
        if len(chosen) == SIZES["dev"]:
            break
    ids = set(chosen)
    rows = {r["id"]: hot_item(r) for r in hot_rows(train) if r["id"] in ids}
    for i in chosen:
        yield rows[i]


def write_split(name, items, info):
    qlist, labels, tasks, domains = [], [], Counter(), Counter()
    dest = DATA / (name + ".jsonl")
    tmp = dest.with_suffix(".part")
    with tmp.open("w", encoding="utf8", newline="\n") as f:
        for x, y in items:
            if not isinstance(x["id"], str) or not x["id"] or not x["question"]:
                raise ValueError("invalid id or question in " + name)
            if not set(x) <= {"id", "question", "task", "context", "docs", "choices", "domain"}:
                raise ValueError("unexpected field in solver input")
            qlist.append((x["id"], key(x["question"])))
            labels.append(dict(id=x["id"], task=x["task"], **y))
            tasks[x["task"]] += 1
            if "domain" in x:
                labels[-1]["domain"] = x["domain"]
                domains[x["domain"]] += 1
            f.write(json.dumps(x, ensure_ascii=False, separators=(",", ":")) + "\n")
    if len(qlist) != SIZES[name] or len({i for i, q in qlist}) != len(qlist):
        raise ValueError("unexpected count or duplicate source id in " + name)
    if (name == "lb1" and tasks != TASKS) or (name == "lb2" and domains[MULTI] != 125):
        raise ValueError("invalid benchmark distribution")
    dest_gold = GOLD / (name + ".json")
    dest_gold.write_text(json.dumps(labels, ensure_ascii=False), encoding="utf8")
    tmp.replace(dest)
    info[name] = dict(n=len(qlist), tasks=tasks, domains=domains, input_sha256=sha(dest),
                      key_sha256=sha(dest_gold), distinct_questions=len({q for i, q in qlist}))
    print(name, len(qlist), "ready", flush=True)
    return qlist


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="download missing release files before building")
    args = parser.parse_args()
    os.umask(0o077)
    ensure_files(args.fetch)
    GOLD.mkdir(exist_ok=True)
    info = {"sources": SOURCES, "dev_seed": SEED, "development": Counter()}
    parts = {"lb1": write_split("lb1", v1(), info),
             "hot": write_split("hot", map(hot_item, hot_rows(["hot.parquet"])), info),
             "lb2": write_split("lb2", v2(), info)}
    parts["dev"] = write_split("dev", development(parts, info["development"]), info)
    info["overlap_n"] = {}
    overlap = {}
    for name, rows in parts.items():
        other = {s: {q for _, q in values} for s, values in parts.items() if s != name}
        overlap[name] = {s: [i for i, q in rows if q in keys] for s, keys in other.items()}
        info["overlap_n"][name] = {s: len(ids) for s, ids in overlap[name].items()}
    hot_q = {q for i, q in parts["hot"]}
    info["lb1_by_task_in_hot"] = Counter(label["task"] for label, (_, q) in
        zip(json.loads((GOLD / "lb1.json").read_text(encoding="utf8")), parts["lb1"], strict=True) if q in hot_q)
    (GOLD / "overlap.json").write_text(json.dumps(overlap), encoding="utf8")
    info["overlap_sha256"] = sha(GOLD / "overlap.json")
    (DATA / "manifest.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    print(json.dumps(info["overlap_n"]))


if __name__ == "__main__":
    main()
