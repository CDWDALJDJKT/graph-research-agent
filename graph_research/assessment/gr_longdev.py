"""Prepare and score a private long-context training-split diagnostic. Never a benchmark submission.

Question selection uses only source IDs, questions, original context, and the local tokenizer.
QASPER uses title, abstract, ordered sections and captions. MuSiQue uses every supplied
paragraph in source order. Neither annotations nor decomposition labels determine retrieval.
After freezing input IDs, map QASPER's unanswerable flag to "unanswerable", yes/no to
"yes" or "no", free-form answers verbatim, or extractive spans to a comma-separated string.
MuSiQue uses its original answer and published aliases. The diagnostic uses the highest
official LongBench v1 English token F1 across these references, not either source's leaderboard.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
from tempfile import NamedTemporaryFile

if __package__:
    from .gr_data import DATA, GOLD, key, sha
else:
    from gr_data import DATA, GOLD, key, sha


RAW = DATA / "longdev_raw"
INPUT = DATA / "longdev.jsonl"
INFO = DATA / "longdev_manifest.json"
LABELS = GOLD / "longdev.json"
SOURCES = {
    "qasper_train.parquet": (
        "allenai/qasper/resolve/06806e4608976fc2fac0a090ac425d5b2b29caf4/qasper/train/0000.parquet",
        "9af08092ee26c4f700202c1f90d1592b662926f23f3a308a10ff0a53345e37fe"),
    "musique_ans_v1.0_train.jsonl": (
        "dgslibisey/MuSiQue/resolve/c8f4f8c9465fb69d31a8eae894c3fd509c4ca321/musique_ans_v1.0_train.jsonl",
        "83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a"),
}
TOKENIZER_SHA = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
SALT = "graphresearch-longdev-v1:"
N = 48
MIN_TOKENS = 3000


def write(path, obj, lines=False):
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf8", newline="\n",
                            prefix="longdev-", delete=False) as f:
        if lines:
            for row in obj:
                f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        else:
            json.dump(obj, f, ensure_ascii=False, indent=2)
    Path(f.name).replace(path)


def qasper():
    import pyarrow.parquet as pq
    columns = ["id", "qas.question_id", "qas.question", "title", "abstract", "full_text",
               "figures_and_tables.caption"]
    papers = pq.read_table(RAW / "qasper_train.parquet", columns=columns)
    for p in papers.to_pylist():
        text = [p["title"], p["abstract"]]
        doc = p["full_text"]
        for header, paras in zip(doc["section_name"], doc["paragraphs"], strict=True):
            text.extend([header, *paras])
        text.extend(p["caption"])
        context = "\n\n".join(x for x in text if x)
        for i, q in zip(p["question_id"], p["question"], strict=True):
            yield p["id"], dict(id=i, task="qasper", question=q, context=context)


def musique():
    with (RAW / "musique_ans_v1.0_train.jsonl").open(encoding="utf8") as f:
        for line in f:
            r = json.loads(line)
            context = "\n\n".join(f"Paragraph {n}: {p['title']}\n{p['paragraph_text']}"
                                  for n, p in enumerate(r["paragraphs"], 1))
            yield r["id"], dict(id=r["id"], task="musique", question=r["question"], context=context)


def select(task, candidates, tokenizer, used_ids, questions):
    candidates = list(candidates)
    expected = {"qasper": 2593, "musique": 19938}[task]
    if len(candidates) != expected:
        raise ValueError("unexpected training release for " + task)
    candidates.sort(key=lambda item: hashlib.sha256((SALT + item[1]["id"]).encode()).digest())
    documents, rows, lengths = set(), [], []
    token_sets = [set(q.split()) for q in questions]
    for source, row in candidates:
        q = key(row["question"])
        if not q or q in questions or row["id"] in used_ids or source in documents:
            continue
        length = len(tokenizer.encode(row["context"], add_special_tokens=False).ids)
        if length <= MIN_TOKENS:
            continue
        tokens = set(q.split())
        if any(5 * len(tokens & t) >= 4 * len(tokens | t) for t in token_sets):
            continue
        documents.add(source)
        used_ids.add(row["id"])
        questions.add(q)
        token_sets.append(tokens)
        rows.append(row)
        lengths.append(length)
        if len(rows) == N:
            break
    if len(rows) != N:
        raise ValueError("insufficient long contexts for " + task)
    return rows, dict(train=expected, n=N, min=min(lengths), median=median(lengths), max=max(lengths))


def qasper_text(answer):
    if answer["unanswerable"]:
        return "unanswerable"
    if answer["yes_no"] is not None:
        return "yes" if answer["yes_no"] else "no"
    if answer["free_form_answer"]:
        return answer["free_form_answer"]
    return ", ".join(answer["extractive_spans"])


def extract_labels(frozen):
    import pyarrow.parquet as pq
    ids = {r["id"] for r in frozen}
    refs = {}
    q = pq.read_table(RAW / "qasper_train.parquet", columns=["qas.question_id", "qas.answers"])
    for p in q.to_pylist():
        for i, annotations in zip(p["question_id"], p["answers"], strict=True):
            if i in ids:
                refs[i] = [qasper_text(a) for a in annotations["answer"]]
    with (RAW / "musique_ans_v1.0_train.jsonl").open(encoding="utf8") as f:
        for line in f:
            item = json.loads(line)
            if item["id"] in ids:
                refs[item["id"]] = [item["answer"], *item["answer_aliases"]]
    if set(refs) != ids or any(not answers or not all(isinstance(v, str) and v.strip() for v in answers)
                               for answers in refs.values()):
        raise ValueError("missing reference text on fixed sample")
    return [dict(id=r["id"], task=r["task"], answers=list(dict.fromkeys(refs[r["id"]]))) for r in frozen]


def build(fetch):
    from tokenizers import Tokenizer
    import urllib.request
    RAW.mkdir(exist_ok=True)
    for name, (url, digest) in SOURCES.items():
        path = RAW / name
        if fetch and not path.exists():
            part = path.with_suffix(".part")
            urllib.request.urlretrieve("https://huggingface.co/datasets/" + url, part)
            if sha(part) != digest:
                raise ValueError("wrong download " + name)
            part.replace(path)
        if sha(path) != digest:
            raise ValueError("wrong data version " + name)
        path.chmod(0o600)
    tokenizer = Path(os.environ["MODEL"]) / "tokenizer.json"
    if sha(tokenizer) != TOKENIZER_SHA:
        raise ValueError("wrong Qwen3 tokenizer")
    tok = Tokenizer.from_file(str(tokenizer))
    used_ids, questions = set(), set()
    manifest = json.loads((DATA / "manifest.json").read_text())
    meta = dict(sources=SOURCES, seed=SALT, tokenizer_sha256=TOKENIZER_SHA, excluded_inputs={},
                token_filter="context > 3000 Qwen3 tokens, no special tokens", tasks={})
    for name in ["lb1", "lb2", "dev", "hot"]:
        path = DATA / (name + ".jsonl")
        fingerprint = sha(path)
        if fingerprint != manifest[name]["input_sha256"]:
            raise ValueError("changed exclusion set " + name)
        meta["excluded_inputs"][name] = fingerprint
        with path.open(encoding="utf8") as f:
            for line in f:
                r = json.loads(line)
                used_ids.add(r["id"])
                questions.add(key(r["question"]))
    a, meta["tasks"]["qasper"] = select("qasper", qasper(), tok, used_ids, questions)
    b, meta["tasks"]["musique"] = select("musique", musique(), tok, used_ids, questions)
    rows = [r for pair in zip(a, b, strict=True) for r in pair]
    write(INPUT, rows, lines=True)
    meta["input_sha256"] = sha(INPUT)
    meta["n"] = len(rows)
    print("Frozen inputs:", json.dumps(meta["tasks"]), flush=True)
    write(LABELS, extract_labels(rows))
    meta["key_sha256"] = sha(LABELS)
    write(INFO, meta)


def score(a):
    upstream = Path(__file__).resolve().with_name("gr_official") / "lb1"
    expected = "e22e2a2662e0f7e683137fa3541f64edb6a801e9138d16d2f3459a6ab9941323"
    if sha(upstream / "metrics.py") != expected:
        raise ValueError("changed LongBench metrics")
    sys.path[:0] = [str(upstream), str(DATA / "deps")]
    from metrics import qa_f1_score

    meta = json.loads(INFO.read_text(encoding="utf8"))
    if sha(INPUT) != meta["input_sha256"] or sha(LABELS) != meta["key_sha256"]:
        raise ValueError("changed diagnostic data")
    labels = json.loads(LABELS.read_text(encoding="utf8"))
    known = {r["id"] for r in labels}
    if not 1 <= a.n <= 2*N or len(labels) != len(known) or len(known) != 2*N:
        raise ValueError("invalid diagnostic sample size")
    pred = {}
    digest = sha(a.pred)
    with a.pred.open(encoding="utf-8-sig") as f:
        for n, line in enumerate(f, 1):
            row = json.loads(line)
            i = row["id"]
            if i not in known or i in pred or not isinstance(row["pred"], str):
                raise ValueError(f"invalid prediction at line {n}")
            pred[i] = row["pred"]
    if sha(a.pred) != digest:
        raise ValueError("predictions changed during scoring")
    rows = []
    for r in labels[:a.n]:
        answer = pred.get(r["id"], "")
        f1 = max(qa_f1_score(answer, ref) for ref in r["answers"])
        rows.append(dict(id=r["id"], task=r["task"], score=f1, f1=f1))
    tasks, counts = {}, {}
    for task in sorted({r["task"] for r in rows}):
        scores = [r["score"] for r in rows if r["task"] == task]
        counts[task] = len(scores)
        tasks[task] = 100 * sum(scores) / len(scores)
    macro = sum(tasks.values()) / len(tasks)
    summary = dict(n=a.n, tasks=tasks, task_counts=counts, score=macro, macro_f1=macro,
                   missing=sum(r["id"] not in pred for r in rows),
                   blank=sum(not pred.get(r["id"], "").strip() for r in rows))
    if (a.out.resolve() == a.pred.resolve() or a.out.suffix != ".json"
            or a.out.resolve().is_relative_to(GOLD) or a.out.resolve().is_relative_to(RAW)
            or a.out.resolve() in [INFO, DATA / "manifest.json"]):
        raise ValueError("choose a separate .json output")
    a.out.parent.mkdir(exist_ok=True, parents=True)
    write(a.out, dict(split="longdev", diagnostic_only=True, pred_sha256=digest,
                      input_sha256=meta["input_sha256"], summary=summary, rows=rows))
    print("TRAINING SPLIT DIAGNOSTIC ONLY", json.dumps(summary))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="action", required=True)
    prepare = cmds.add_parser("build")
    prepare.add_argument("--fetch", action="store_true")
    evaluate = cmds.add_parser("score")
    evaluate.add_argument("--n", "--dev-n", type=int, default=2*N)
    evaluate.add_argument("--pred", type=Path, required=True)
    evaluate.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "build":
        build(args.fetch)
    else:
        score(args)
