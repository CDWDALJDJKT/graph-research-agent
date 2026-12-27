"""Offline train-only diagnostics. One JSON summary per tag, percentages on finished rows.

Run python -m v2lab.devscore tag1 tag2 ... [--rows]. No inference, no test keys.
A partial snapshot is explicitly labelled and must not be compared as a final run.
"""
import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import re
from statistics import fmean, median
import sys
from tempfile import TemporaryDirectory

from graph_research.assessment import gr_mcdev, gr_score
from graph_research.assessment.gr_data import DATA, GOLD, sha
from graph_research.anchors.inputs import digest, read
from graph_research.runtime.run import DEV, RUNS, SIZES

ALLOWED = frozenset(("dev", "mcdev", "longdev", "searchdev")) & DEV


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


@lru_cache(None)
def inventory(split):
    if split not in ALLOWED:
        raise ValueError("training diagnostics only")
    name = "dev" if split == "searchdev" else split
    meta = (load(DATA / "manifest.json")["dev"] if name == "dev"
            else load(DATA / (name + "_manifest.json")))
    key = GOLD / (name + ".json")
    if sha(key) != meta["key_sha256"] or sha(DATA / (name + ".jsonl")) != meta["input_sha256"]:
        raise ValueError("modified training data: " + name)
    labels = load(key)
    ids = [k["id"] for k in labels]
    if len(ids) != SIZES[split] or len(set(ids)) != len(ids) or ids != [x["id"] for x in read(name)]:
        raise ValueError("misaligned training labels")
    return meta["input_sha256"], ids, {k["id"]: k for k in labels}


@lru_cache(None)
def official(name):
    # Verify and load externally installed official benchmark evaluators.
    import importlib.util
    hashes = {path: h for h, path in (line.split() for line in
              (gr_score.OFFICIAL / "SHA256SUMS").read_text().splitlines())}
    target = gr_score.OFFICIAL / name
    if sha(target) != hashes[name]:
        raise ValueError("modified official metric " + name)
    spec = importlib.util.spec_from_file_location(f"official_{target.stem}", target)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pct(values):
    return round(100 * fmean(values), 4)


def score_mc(keys, rows):
    env, judge = gr_mcdev.upstream()
    stats = []
    for k, r in zip(keys, rows, strict=True):
        item = {"answer": k["answer"]}
        exec(judge, env, {"item": item, "response": r["pred"].strip()})
        stats.append(dict(correct=int(item["judge"]), parsed=item["pred"] is not None))
    hits = sum(t["correct"] for t in stats)
    return dict(correct=hits, accuracy=round(100 * hits / len(keys), 4),
                unparsed=sum(not t["parsed"] for t in stats)), stats


def score_long(keys, rows):
    metric = official("lb1/metrics.py").qa_f1_score
    stats = [dict(task=k["task"], f1=max(metric(r["pred"], t) for t in k["answers"]))
             for k, r in zip(keys, rows, strict=True)]
    tasks = {t: [s["f1"] for s in stats if s["task"] == t]
             for t in sorted({s["task"] for s in stats})}
    return dict(macro_f1=pct(fmean(v) for v in tasks.values()),
                task_f1={t: pct(v) for t, v in tasks.items()},
                task_counts={t: len(v) for t, v in tasks.items()}), stats


def score_hot(keys, rows):
    hot = official("hot/hotpot_evaluate_v1.py")
    preds = [(r["pred"], r["sp"]) for r in rows]
    with TemporaryDirectory(dir=DATA) as tmp:
        stats, summary = gr_score.score_hot(keys, preds, Path(tmp))
    for k, r, s in zip(keys, rows, stats, strict=True):
        _, s["sp_precision"], s["sp_recall"] = hot.update_sp(
            Counter(), r["sp"], k["supporting_facts"])
    for metric in ("sp_precision", "sp_recall"):
        summary[metric] = pct(t[metric] for t in stats)
    return {key: round(v, 4) for key, v in summary.items() if key != "score"}, stats


@lru_cache(None)
def document_ids():
    # Same title/newline/sentence digest as v2lab.runtime.train_documents.
    return {x["id"]: {title: str(int(digest(title + "\n" + "".join(ss))[:12], 16))
                      for title, ss in x["docs"]} for x in read("dev")}


def score_search(keys, rows, folder):
    from graph_research.graph.common import citation_ids, exact
    hot = official("hot/hotpot_evaluate_v1.py")
    stats = []
    for k, r in zip(keys, rows, strict=True):
        i = k["id"]
        if not re.fullmatch(r"[\w-]+", i):
            raise ValueError("invalid query id")
        response = load(folder / "answers" / (i + ".json"))
        if response["query_id"] != i or response["pred"] != r["pred"]:
            raise ValueError("stale search record " + i)
        answer = exact(r["pred"])
        score = Counter()
        if answer:
            hot.update_answer(score, answer, k["answer"])
        target = {document_ids()[i][title] for title, _ in k["supporting_facts"]}
        seen = set(map(str, response["retrieved_docids"]))
        cited = set(citation_ids(r["pred"]))
        stats.append(dict(em=score["em"], f1=score["f1"], parsed=bool(answer),
                          doc_recall=len(seen & target) / len(target), all_docs=target <= seen,
                          cited_recall=len(cited & seen & target) / len(target),
                          unobserved_cites=bool(cited - seen)))
    summary = {m: pct(t[m] for t in stats) for m in ("em", "f1", "doc_recall", "all_docs", "cited_recall")}
    summary.update(unparsed=sum(not t["parsed"] for t in stats),
                   items_with_unobserved_cites=sum(t["unobserved_cites"] for t in stats))
    return summary, stats


def snapshot(file):
    if not file.exists():
        return []
    # The writer publishes each JSON line with a trailing newline. Ignore an in-flight tail.
    with file.open("rb") as f:
        return [json.loads(line) for line in f if line.endswith(b"\n")]


def costs(rows):
    totals = {k: sum(r[k] for r in rows) for k in
              ("ipt", "opt", "calls", "searches", "verify", "cuts", "limit", "unclosed")}
    latency = sorted(r["latency"] for r in rows)
    return dict(totals=totals, mean={k: round(totals[k] / len(rows), 2)
                                    for k in ("ipt", "opt", "calls", "searches", "verify")},
                latency_s=dict(mean=round(fmean(latency), 3), median=round(median(latency), 3),
                               p95=round(latency[(95 * len(rows) - 1) // 100], 3)),
                affected_items={k: sum(r[k] > 0 for r in rows) for k in ("cuts", "limit", "unclosed")})


def report(tag, show_rows=False):
    if not re.fullmatch(r"[\w-]+", tag):
        raise ValueError("invalid run tag")
    folder = RUNS / tag
    conf = load(folder / "manifest.json")
    split = conf["split"]
    if split not in ALLOWED or conf["tag"] != tag:
        raise ValueError("training tags only: " + tag)
    source, ids, gold = inventory(split)
    expected = ids[conf["offset"]:][:conf["limit"] or None]
    if not expected or source != conf["source_sha256"] or conf["ids"] != expected:
        raise ValueError("wrong input hash or slice: " + tag)
    rows = snapshot(folder / "pred.jsonl")
    idx = {r["id"]: r for r in rows}
    if len(idx) != len(rows) or not idx.keys() <= set(expected):
        raise ValueError("duplicate or foreign predictions: " + tag)
    rows = [idx[i] for i in expected if i in idx]
    result = dict(tag=tag, split=split, model=conf["model"], method=conf["method"],
                  train_only=True, offset=conf["offset"], n=len(rows), planned=len(expected),
                  partial=len(rows) != len(expected), scored_ids_sha256=digest(json.dumps([r["id"] for r in rows])))
    if not rows:
        return result
    keys = [gold[r["id"]] for r in rows]
    if split == "mcdev":
        scores, details = score_mc(keys, rows)
    elif split == "longdev":
        scores, details = score_long(keys, rows)
    elif split == "searchdev":
        scores, details = score_search(keys, rows, folder)
    else:
        scores, details = score_hot(keys, rows)
    for key in ("correct", "task_counts", "unparsed", "items_with_unobserved_cites"):
        if key in scores:
            result[key] = scores.pop(key)
    result.update(metrics_pct=scores, blank=sum(not r["pred"].strip() for r in rows), **costs(rows))
    # Runtime logs contain the last completed invocation only when a run was resumed.
    times = snapshot(folder / "time.jsonl")
    if times and not result["partial"]:
        result["last_invocation"] = {k: times[-1][k] for k in ("resumed", "completed", "wall_s")}
    if show_rows:
        fields = ("id", "ipt", "opt", "latency", "searches", "calls", "limit", "cuts", "unclosed")
        result["rows"] = [dict(**{k: r[k] for k in fields}, metrics=s)
                          for r, s in zip(rows, details, strict=True)]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+")
    parser.add_argument("--rows", action="store_true", help="Include per-ID raw metrics (0..1), no gold text")
    args = parser.parse_args()
    failed = False
    for tag in args.tags:
        try:
            print(json.dumps(report(tag, args.rows), ensure_ascii=False, allow_nan=False), flush=True)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            failed = True
            print(f"{tag}: {exc}", file=sys.stderr)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
