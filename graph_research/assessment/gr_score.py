"""Offline single-answer scoring for GraphResearch. All reported percentages use fixed denominators."""
import argparse
import ast
from contextlib import redirect_stdout
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

if __package__:
    from .gr_data import DATA, GOLD, MULTI, SIZES, TASKS, sha
else:
    from gr_data import DATA, GOLD, MULTI, SIZES, TASKS, sha

OFFICIAL = Path(__file__).resolve().with_name("gr_official")
sys.path.insert(0, str(DATA / "deps"))
SINGLE, MULTI1 = tuple(TASKS)[:3], tuple(TASKS)[3:]
HOT_METRICS = ("em", "f1", "sp_em", "sp_f1", "joint_em", "joint_f1")
SEED = 20261218


def load_keys(a):
    for line in (OFFICIAL / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        if sha(OFFICIAL / name) != digest:
            raise ValueError("official file checksum failed: " + name)
    manifest = json.loads((DATA / "manifest.json").read_text())
    path = GOLD / (a.split + ".json")
    if (sha(path) != manifest[a.split]["key_sha256"]
            or sha(DATA / (a.split + ".jsonl")) != manifest[a.split]["input_sha256"]
            or sha(GOLD / "overlap.json") != manifest["overlap_sha256"]):
        raise ValueError("dataset checksum failed")
    rows = json.loads(path.read_text(encoding="utf8"))
    known = {r["id"] for r in rows}
    if len(known) != len(rows) or len(rows) != SIZES[a.split]:
        raise ValueError("invalid source IDs")
    if a.dev_n:
        rows = rows[:a.dev_n]
    elif a.lb1_multi:
        rows = [r for r in rows if r["task"] in MULTI1]
        if len(rows) != 600:
            raise ValueError("wrong LongBench v1 subset")
    elif a.v2_multi:
        rows = [r for r in rows if r["domain"] == MULTI]
        if len(rows) != 125:
            raise ValueError("wrong LongBench v2 subset")
    return rows, known, manifest[a.split]["input_sha256"]


def predictions(path, known, rows):
    by_id = {}
    h = sha(path)
    with path.open(encoding="utf-8-sig") as f:
        for n, line in enumerate(f, 1):
            p = json.loads(line)
            i = p.get("id")
            if i not in known or i in by_id:
                raise ValueError(f"unknown or duplicate ID at prediction line {n}")
            pred, sp = p["pred"], p.get("sp", [])
            if not isinstance(pred, str) or not isinstance(sp, list) or any(
                    not isinstance(v, list) or len(v) != 2 or not isinstance(v[0], str)
                    or type(v[1]) is not int for v in sp):
                raise ValueError(f"invalid answer or supporting facts at prediction line {n}")
            by_id[i] = (pred, sp)
    if sha(path) != h:
        raise ValueError("predictions changed during scoring")
    result = [by_id.get(r["id"], ("", [])) for r in rows]
    missing = sum(r["id"] not in by_id for r in rows)
    return result, dict(n=len(rows), submitted=len(rows) - missing, missing=missing,
                        blank=sum(not p.strip() for p, _ in result), pred_sha256=h,
                        ignored_outside_subset=len(by_id) + missing - len(rows))


def score_lb1(keys, pred):
    sys.path.insert(0, str(OFFICIAL / "lb1"))
    import eval as official
    results, tasks = [], {}
    for k, (answer, _) in zip(keys, pred, strict=True):
        metric = official.dataset2metric[k["task"]]
        f1 = max(metric(answer, truth, all_classes=k["all_classes"]) for truth in k["answers"])
        results.append(dict(id=k["id"], task=k["task"], f1=f1, score=f1))
    for task in TASKS:
        group = [i for i, k in enumerate(keys) if k["task"] == task]
        if not group:
            continue
        if len(group) != TASKS[task]:
            raise ValueError("truncated task " + task)
        tasks[task] = official.scorer(task, [pred[i][0] for i in group],
                                      [keys[i]["answers"] for i in group], keys[group[0]]["all_classes"])
        if tasks[task] != round(100 * sum(results[i]["score"] for i in group) / len(group), 2):
            raise ValueError("v1 per-item and official totals disagree")
    summary = {"tasks": tasks}
    for name, group in (("single_f1", SINGLE), ("multi_f1", MULTI1), ("macro_f1", tuple(tasks))):
        if set(group) <= tasks.keys():
            summary[name] = round(sum(tasks[t] for t in group) / len(group), 4)
    summary["score"] = summary["macro_f1"]
    return results, summary


def score_lb2(keys, pred, tmp):
    # Loading pred.py wholesale initializes model-side resources. Evaluate only the
    # exact upstream extractor and answer-judgement lines from the verified file.
    file = OFFICIAL / "lb2/pred.py"
    source = file.read_text(encoding="utf8")
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)
                and n.name == "extract_answer")
    env = {"re": re}
    exec(compile(ast.get_source_segment(source, node), str(file), "exec"), env)
    judge = compile("\n".join(s.strip() for s in source.splitlines()
                              if s.strip().startswith(("item['pred'] =", "item['judge'] ="))),
                    str(file), "exec")
    result = []
    work = tmp / "results"
    work.mkdir()
    with (work / "graph.jsonl").open("w", encoding="utf8") as f:
        for k, (answer, _) in zip(keys, pred, strict=True):
            item = {"answer": k["answer"]}
            exec(judge, env, {"item": item, "response": answer.strip()})
            f.write(json.dumps(dict(judge=item["judge"], pred=item["pred"],
                                    difficulty=k["difficulty"], length=k["length"])) + "\n")
            result.append(dict(id=k["id"], task=k["task"], domain=k["domain"],
                               sub_domain=k["sub_domain"], score=int(item["judge"]),
                               parsed=item["pred"] is not None))
    subprocess.run([sys.executable, "-I", str(OFFICIAL / "lb2/result.py")], cwd=tmp, check=True)
    header, row = (tmp / "result.txt").read_text().splitlines()
    official = dict(zip(header.split("\t")[1:], map(float, row.split("\t")[1:]), strict=True))
    overall = accuracy(result)
    if round(100 * overall["correct"] / len(result), 1) != official["Overall"]:
        raise ValueError("v2 per-item and official totals disagree")
    by_domain = {name: accuracy([r for r in result if r["domain"] == name])
                 for name in sorted({r["domain"] for r in result})}
    by_subdomain = {name: accuracy([r for r in result if r["sub_domain"] == name])
                    for name in sorted({r["sub_domain"] for r in result})}
    return result, dict(**overall, score=overall["accuracy"], domains=by_domain,
                        sub_domains=by_subdomain, official=official, unparsed=sum(not r["parsed"] for r in result))


def accuracy(rows):
    correct = sum(r["score"] for r in rows)
    return dict(n=len(rows), correct=correct, accuracy=100 * correct / len(rows))


def score_hot(keys, pred, tmp):
    sys.path.insert(0, str(OFFICIAL / "hot"))
    from hotpot_evaluate_v1 import eval as official_eval
    pp, gp = tmp / "submission.json", tmp / "labels.json"

    def evaluate(labels, answers, facts):
        pp.write_text(json.dumps({"answer": answers, "sp": facts}, ensure_ascii=False), encoding="utf8")
        gp.write_text(json.dumps(labels, ensure_ascii=False), encoding="utf8")
        with redirect_stdout(io.StringIO()) as output:
            official_eval(pp, gp)
        metrics = ast.literal_eval(output.getvalue().splitlines()[-1])
        return {m: metrics[m] for m in HOT_METRICS}

    labels, answers, facts, results = [], {}, {}, []
    for k, (answer, sp) in zip(keys, pred, strict=True):
        i = k["id"]
        label = dict(_id=i, answer=k["answer"], supporting_facts=k["supporting_facts"])
        # A blank is a missing answer, including when normalization erases the reference.
        one = {i: answer} if answer.strip() else {}
        answers.update(one)
        facts[i] = sp
        labels.append(label)
        stats = evaluate([label], one, {i: sp})
        results.append(dict(id=i, task=k["task"], score=stats["joint_f1"], **stats))
    full = evaluate(labels, answers, facts)
    if any(not math.isclose(x, sum(r[m] for r in results) / len(results), abs_tol=1e-12)
           for m, x in full.items()):
        raise ValueError("HotpotQA per-item and official totals disagree")
    return results, dict(score=100 * full["joint_f1"], **{m: 100 * x for m, x in full.items()})


def score(split, path, known, keys):
    pred, coverage = predictions(path, known, keys)
    scorer = {"lb1": score_lb1, "lb2": score_lb2}.get(split, score_hot)
    with tempfile.TemporaryDirectory(dir=DATA) as dirname:
        rows, summary = scorer(keys, pred) if split == "lb1" else scorer(keys, pred, Path(dirname))
    summary.update(coverage)
    if split in ("lb1", "hot"):
        other = "hot" if split == "lb1" else "lb1"
        overlap = set(json.loads((GOLD / "overlap.json").read_text())[split][other])
        for r in rows:
            r["overlap"] = r["id"] in overlap
        for flag, group in ((True, "overlap"), (False, "non_overlap")):
            subset = [r for r in rows if r["overlap"] == flag]
            if subset:
                ms = HOT_METRICS if split == "hot" else ("f1",)
                summary[group] = dict(n=len(subset), **{
                    m: 100 * sum(r[m] for r in subset) / len(subset) for m in ms})
    return rows, summary


def paired(split, rows, base, repeats):
    """Paired question bootstrap. LongBench-v1 samples within task, then averages tasks."""
    rng = np.random.default_rng(SEED)
    metrics = HOT_METRICS if split in ("hot", "dev") else ("score",)
    for r, b in zip(rows, base, strict=True):
        if r["id"] != b["id"]:
            raise ValueError("unpaired rows")
        r["baseline"] = {k: b[k] for k in ("score", *metrics)}
        r["delta"] = {k: r[k] - v for k, v in r["baseline"].items()}

    def compare(subset):
        strata = [[r for r in subset if r["task"] == t] for t in sorted({r["task"] for r in subset})]
        arrays = [np.array([[r["delta"][m] for m in metrics] for r in group], dtype=float)
                  for group in strata]
        means = np.mean([arr.mean(axis=0) for arr in arrays], axis=0) * 100
        samples = np.zeros((repeats, len(metrics)))
        for arr in arrays:
            for start in range(0, repeats, 64):
                batch = samples[start:start+64]
                indices = rng.integers(len(arr), size=(len(batch), len(arr)))
                batch += arr[indices].mean(axis=1) * (100 / len(arrays))
        ci = np.quantile(samples, [0.025, 0.975], axis=0)
        delta = np.concatenate(arrays)
        detail = {}
        for j, m in enumerate(metrics):
            d = delta[:, j]
            detail[m] = dict(delta_pp=float(means[j]), ci95_pp=ci[:, j].tolist(),
                             gain=int((d > 0).sum()), loss=int((d < 0).sum()), tie=int((d == 0).sum()))
        return dict(n=len(subset), **detail)

    groups = {"all": compare(rows)}
    if split == "lb1":
        for t in dict.fromkeys(r["task"] for r in rows):
            groups[t] = compare([r for r in rows if r["task"] == t])
        for label, tasks in (("single", SINGLE), ("multi", MULTI1)):
            part = [r for r in rows if r["task"] in tasks]
            if part:
                groups[label] = groups["all"] if len(part) == len(rows) else compare(part)
    elif split == "lb2":
        for domain in sorted({r["domain"] for r in rows}):
            part = [r for r in rows if r["domain"] == domain]
            groups[domain] = groups["all"] if len(part) == len(rows) else compare(part)
    if split in ("hot", "lb1"):
        for flag, label in ((True, "overlap"), (False, "non_overlap")):
            groups[label] = compare([r for r in rows if r["overlap"] == flag])
    return dict(seed=SEED, bootstrap=repeats, groups=groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SIZES, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--bootstrap", type=int, default=2000)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dev-n", type=int)
    group.add_argument("--lb1-multi", action="store_true")
    group.add_argument("--v2-multi", action="store_true")
    a = parser.parse_args()
    if ((a.dev_n is not None and (a.split != "dev" or not 1 <= a.dev_n <= SIZES["dev"]))
            or (a.lb1_multi and a.split != "lb1") or (a.v2_multi and a.split != "lb2")
            or a.bootstrap < 1):
        parser.error("invalid subset or bootstrap size")
    if (a.out.resolve() in {p.resolve() for p in (a.pred, a.baseline) if p}
            or a.out.resolve().is_relative_to(OFFICIAL)
            or a.out.resolve().is_relative_to(GOLD)
            or a.out.resolve().is_relative_to(DATA / "raw")
            or a.out.resolve() == DATA / "manifest.json" or a.out.suffix != ".json"):
        parser.error("choose a separate .json output file")
    os.umask(0o077)
    keys, known, input_hash = load_keys(a)
    rows, summary = score(a.split, a.pred, known, keys)
    report = dict(split=a.split, input_sha256=input_hash, summary=summary, rows=rows,
                  subset="multi" if a.lb1_multi or a.v2_multi else "prefix" if a.dev_n else "full",
                  primary={"lb1": "macro_f1", "lb2": "accuracy"}.get(a.split, "joint_f1"),
                  scoring_sha256=sha(Path(__file__)), upstream_sha256=sha(OFFICIAL / "SHA256SUMS"))
    if a.baseline:
        base, report["baseline"] = score(a.split, a.baseline, known, keys)
        report["paired"] = paired(a.split, rows, base, a.bootstrap)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=a.out.parent, encoding="utf8", delete=False) as f:
        json.dump(report, f, allow_nan=False, ensure_ascii=False)
    Path(f.name).replace(a.out)
    print(json.dumps(summary, ensure_ascii=False))
    if a.baseline:
        print(json.dumps(report["paired"]["groups"]["all"]))


if __name__ == "__main__":
    main()
