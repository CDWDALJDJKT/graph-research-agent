"""MuSiQue-Ans train-only retrieval diagnostic, never a benchmark submission.

python -m v2lab.multidev prepare
python -m v2lab.multidev score TAG... [--rows]

Source: Trivedi et al., MuSiQue (TACL 2022, CC BY 4.0).
https://github.com/StonyBrookNLP/musique
Preserve question and paragraph text, pool articles, hide source IDs from the solver.
The answer metric follows metrics/answer.py from the authors' repository.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import string
import sys
from tempfile import NamedTemporaryFile

from graph_research.assessment import gr_longdev
from graph_research.assessment.gr_data import key, sha

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "private/gr2"
QUESTIONS = BASE / "multidev.jsonl"
DOCUMENTS = BASE / "multidocs.jsonl"
KEYS = BASE / "devkeys/multi.json"
TRAIN = gr_longdev.RAW / "musique_ans_v1.0_train.jsonl"
SALT = "graphresearch-musique-train-v1:"
N = 48


def read_rows(file):
    with file.open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def hashed(text):
    return sha256(text.encode("utf8")).hexdigest()


def select():
    # Select only by source ID, hop stratum and normalized question identity.
    exclude = list(read_rows(gr_longdev.INPUT))
    ids = {r["id"] for r in exclude}
    questions = {key(r["question"]) for r in exclude}
    pool = []
    for r in read_rows(TRAIN):
        i = r["id"]
        if i.startswith(("3hop", "4hop")) and i not in ids:
            pool.append((hashed(SALT + i), i, r["question"]))
    chosen = {3: [], 4: []}
    for token, i, q in sorted(pool):
        group = chosen[int(i[0])]
        question = key(q)
        if len(group) == N or i in ids or not question or question in questions:
            continue
        group.append((i, dict(qid=token[:24], question=q)))
        ids.add(i)
        questions.add(question)
    if any(len(group) != N for group in chosen.values()):
        raise ValueError("insufficient distinct three- or four-hop questions")
    selected = [entry for pair in zip(chosen[3], chosen[4], strict=True) for entry in pair]
    if len({r["qid"] for _, r in selected}) != 2*N:
        raise ValueError("ambiguous question hash")
    return selected


def build():
    source_sha = sha(TRAIN)
    excluded_sha = sha(gr_longdev.INPUT)
    if source_sha != gr_longdev.SOURCES[TRAIN.name][1]:
        raise ValueError("unexpected MuSiQue release")
    if excluded_sha != json.loads(gr_longdev.INFO.read_text(encoding="utf8"))["input_sha256"]:
        raise ValueError("longdev input changed")
    selected = select()
    wanted = dict(selected)
    docs, labels = {}, {}
    for r in read_rows(TRAIN):
        i = r["id"]
        if i not in wanted:
            continue
        hops = int(i[0])
        if i in labels or not r["answerable"] or len(r["question_decomposition"]) != hops:
            raise ValueError("inconsistent MuSiQue training record")
        support = set()
        for p in r["paragraphs"]:
            text = p["title"] + "\n" + p["paragraph_text"]
            docid = str(int(hashed(text)[:12], 16))
            if docs.setdefault(docid, text) != text:
                raise ValueError("document hash collision")
            if p["is_supporting"]:
                support.add(docid)
        answers = list(dict.fromkeys([r["answer"], *r["answer_aliases"]]))
        if len(support) != hops or not all(isinstance(a, str) and a.strip() for a in answers):
            raise ValueError("incomplete training annotations for " + i)
        labels[i] = dict(qid=wanted[i]["qid"], source_id=i, hops=hops, answers=answers,
                         supporting_docids=sorted(support))
    # Hash order keeps articles from the same question apart. No support flags in this file.
    documents = [dict(docid=d, text=docs[d]) for d in sorted(docs)]
    keys = dict(dataset="MuSiQue-Ans v1.0 train", salt=SALT, train_sha256=source_sha,
                longdev_sha256=excluded_sha, rows=[labels[i] for i, _ in selected])
    return [x for _, x in selected], documents, keys


def publish(path, data, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf8", dir=path.parent, newline="\n", delete=False) as f:
        for obj in data if lines else [data]:
            f.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n")
    Path(f.name).replace(path)
    return sha(path)


def prepare():
    questions, docs, keys = build()
    keys["input_sha256"] = publish(QUESTIONS, questions, True)
    keys["docs_sha256"] = publish(DOCUMENTS, docs, True)
    keys_sha = publish(KEYS, keys, False)
    print(json.dumps(dict(train_only=True, per_hop=N, n=len(questions), docs=len(docs),
                          input_sha256=keys["input_sha256"], docs_sha256=keys["docs_sha256"],
                          key_sha256=keys_sha)))


def tokens(text):
    clean = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(?:a|an|the)\b", " ", clean).split()


def answer_score(pred, answers):
    # Explicitly score malformed or missing Exact Answer fields as zero.
    if not pred:
        return 0, 0.
    sequence = tokens(pred)
    counts = Counter(sequence)
    em, f1 = 0, 0.
    for alias in answers:
        reference = tokens(alias)
        em = max(em, int(sequence == reference))
        size = len(sequence) + len(reference)
        overlap = sum((counts & Counter(reference)).values())
        f1 = max(f1, 2 * overlap / size if size else 1.)
    return em, f1


def item_metrics(row, label, folder, docids):
    from graph_research.graph.common import citation_ids, exact
    qid = label["qid"]
    response = json.loads((folder / "answers" / (qid + ".json")).read_text(encoding="utf8"))
    if response["query_id"] != qid or response["pred"] != row["pred"]:
        raise ValueError("stale search output " + qid)
    answer = exact(row["pred"])
    em, f1 = answer_score(answer, label["answers"])
    gold = set(label["supporting_docids"])
    seen = set(map(str, response["retrieved_docids"]))
    if not (seen | gold) <= docids or not gold:
        raise ValueError("foreign or missing documents " + qid)
    cited = set(citation_ids(row["pred"]))
    return dict(id=qid, hops=label["hops"], em=em, f1=f1, parsed=bool(answer),
                doc_recall=len(gold & seen) / len(gold), all_docs=gold <= seen,
                cited_recall=len(gold & seen & cited) / len(gold),
                unobserved_cites=bool(cited - seen))


def summarize(rows, details):
    from graph_research.runtime.devscore import pct, costs
    names = ("em", "f1", "doc_recall", "all_docs", "cited_recall")
    return dict(n=len(rows), metrics_pct={m: pct(s[m] for s in details) for m in names},
                unparsed=sum(not t["parsed"] for t in details),
                items_with_unobserved_cites=sum(t["unobserved_cites"] for t in details), **costs(rows))


def inventory():
    keys = json.loads(KEYS.read_text(encoding="utf8"))
    if (keys["salt"] != SALT or keys["train_sha256"] != gr_longdev.SOURCES[TRAIN.name][1]
            or sha(QUESTIONS) != keys["input_sha256"] or sha(DOCUMENTS) != keys["docs_sha256"]):
        raise ValueError("diagnostic inputs changed")
    qids = [q["qid"] for q in read_rows(QUESTIONS)]
    labels = {k["qid"]: k for k in keys["rows"]}
    if (len(labels) != 2*N or len(keys["rows"]) != 2*N or list(labels) != qids
            or any(not re.fullmatch("[0-9a-f]{24}", i) for i in qids)):
        raise ValueError("invalid label alignment")
    return keys, labels, {d["docid"] for d in read_rows(DOCUMENTS)}


def report(tag, data, show_rows):
    from graph_research.runtime.devscore import RUNS, snapshot, load
    if not re.fullmatch(r"[\w-]+", tag):
        raise ValueError("invalid tag")
    folder = RUNS / tag
    conf = load(folder / "manifest.json")
    if conf["split"] != "multidev" or conf["tag"] != tag:
        raise ValueError("only multidev training runs are allowed")
    keys, labels, docids = data
    ids = list(labels)[conf["offset"]:][:conf["limit"] or None]
    path = str(DOCUMENTS.relative_to(ROOT.parent))
    if (not ids or ids != conf["ids"] or conf["source_sha256"] != keys["input_sha256"]
            or conf["ingredients"].get(path) != keys["docs_sha256"]):
        raise ValueError("wrong corpus or training slice")
    snapshot_rows = snapshot(folder / "pred.jsonl")
    index = {r["id"]: r for r in snapshot_rows}
    if len(index) != len(snapshot_rows) or not index.keys() <= set(ids):
        raise ValueError("unknown or duplicate run ids")
    rows = [index[i] for i in ids if i in index]
    result = dict(tag=tag, split="multidev", model=conf["model"], method=conf["method"],
                  train_only=True, n=len(rows), planned=len(ids), offset=conf["offset"],
                  partial=len(rows) != len(ids), scored_ids_sha256=hashed(json.dumps([r["id"] for r in rows])))
    if not rows:
        return result
    details = [item_metrics(r, labels[r["id"]], folder, docids) for r in rows]
    result.update(summarize(rows, details))
    result["by_hop"] = {}
    for hop in (3, 4):
        group = [j for j, s in enumerate(details) if s["hops"] == hop]
        if group:
            result["by_hop"][hop] = summarize([rows[j] for j in group], [details[j] for j in group])
    times = snapshot(folder / "time.jsonl")
    if times and not result["partial"]:
        result["last_invocation"] = {k: times[-1][k] for k in ("resumed", "completed", "wall_s")}
    if show_rows:
        result["rows"] = [dict(s, **{k: r[k] for k in ("ipt", "opt", "latency", "searches", "cuts", "limit", "unclosed")})
                          for r, s in zip(rows, details, strict=True)]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    score = commands.add_parser("score")
    score.add_argument("tags", nargs="+")
    score.add_argument("--rows", action="store_true", help="Include per-ID metrics in 0..1, no labels")
    args = parser.parse_args()
    if args.command == "prepare":
        os.umask(0o077)
        prepare()
        return 0
    data = inventory()
    failed = False
    for tag in args.tags:
        try:
            print(json.dumps(report(tag, data, args.rows), allow_nan=False), flush=True)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            print(f"{tag}: {exc}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
