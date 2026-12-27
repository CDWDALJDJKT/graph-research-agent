"""CPU-only comparison of fully scored, frozen GraphResearch V2 runs.

python -m v2lab.compare MAIN [CONTROL ...] [--holm] [--multi] [--out STEM]
Use --variant to select a nondefault BrowseComp-Plus judge. No model imports.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SIZES = {"bcp": 830, "lb1": 1150, "lb2": 503, "hot": 7405}
TASKS = {"narrativeqa": 200, "qasper": 200, "multifieldqa_en": 150,
         "hotpotqa": 200, "2wikimqa": 200, "musique": 200}
MULTI = tuple(TASKS)[3:]
MULTI_DOMAIN = "Multi-Document QA"
METRICS = {"lb1": ("f1",), "lb2": ("accuracy",),
           "hot": ("joint_f1", "joint_em", "f1", "em", "sp_f1", "sp_em"),
           "bcp": ("accuracy", "retrieval_recall", "citation_coverage")}
COUNTS = ("ipt", "opt", "calls", "searches", "verify", "cuts", "limit", "unclosed")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def bcp(folder, tag, variant, preds):
    report = read(ROOT / "reports/gr2/bcp" / variant / tag / "summary.json")
    path = ROOT / "private/gr2/evals" / variant / "gr2" / tag / "answers/scores.json"
    raw = read(path)
    require(report["run"] == tag and report["variant"] == variant and
            report["n"] == len(raw) == 830 and raw.keys() == preds.keys(), "BCP scoring scope mismatch")
    # Match the content identity produced by v2bench.score_bcp.inventory().
    hashes = {}
    for path in (folder / "answers").glob("*.json"):
        data = path.read_bytes()
        answer = json.loads(data)
        i = str(answer["query_id"])
        require(i in preds and i not in hashes and answer["pred"] == preds[i]["pred"] and
                answer["tool_call_counts"]["search"] == preds[i]["searches"], "BCP response mismatch")
        hashes[i] = (path.name, digest(data))
    require(raw.keys() == hashes.keys() and
            digest(json.dumps(hashes, sort_keys=True, ensure_ascii=False).encode()) == report["input_sha256"],
            "BCP answers changed after scoring")
    rows = {i: dict(task="bcp", accuracy=int(r["correct"]), retrieval_recall=r["recall"],
                    citation_coverage=int(r["citations"] > 0)) for i, r in raw.items()}
    require(sum(r["accuracy"] for r in rows.values()) == report["correct"] and
            sum(r["citation_coverage"] for r in rows.values()) == report["cited_responses"] and
            math.isclose(float(np.mean([r["retrieval_recall"] for r in rows.values()])) * 100,
                         report["retrieval_recall_pct"], abs_tol=.005001), "BCP totals mismatch")
    details = {k: report[k] for k in (
        "judge_model", "variant", "judge_usage", "correct", "calibration_error_pct",
        "cited_responses", "citation_precision_cited_pct", "citation_recall_cited_pct",
        "citations_per_cited_response", "judge_parse_errors", "unjudged_incomplete_or_empty")}
    return rows, report["accuracy_pct"], [report["scorer_sha256"], variant, report["judge_model"]], details


def load(tag, variant):
    folder = ROOT / "runs/gr2" / tag
    conf = read(folder / "manifest.json")
    split = conf["split"]
    require(conf["tag"] == tag and split in SIZES, "Expected a formal V2 tag")
    subset = conf["multi"]
    n = {"lb1": 600, "lb2": 125}[split] if subset else SIZES[split]
    ids = set(conf["ids"])
    require(len(ids) == len(conf["ids"]) == n, "Manifest missing official IDs")
    data = (folder / "pred.jsonl").read_bytes()
    pred_hash = digest(data)
    preds = {}
    for line in data.splitlines():
        p = json.loads(line)
        i = p["id"]
        require(i in ids and i not in preds, "Duplicate or unexpected prediction")
        require(all(isinstance(p[k], int) and p[k] >= 0 for k in COUNTS) and p["calls"] > 0 and
                all(p[k] <= conf[k] for k in ("ipt", "opt", "searches")) and
                math.isfinite(p["latency"]) and p["latency"] >= 0, "Invalid costs or exceeded cap")
        preds[i] = p
    require(preds.keys() == ids, f"{tag}: incomplete run ({len(preds)}/{n})")
    if split == "bcp":
        rows, score, protocol, details = bcp(folder, tag, variant, preds)
    else:
        report = read(folder / "score.json")
        summary = report["summary"]
        require(report["split"] == split and report["subset"] == ("multi" if subset else "full") and
                report["input_sha256"] == conf["source_sha256"] and summary["pred_sha256"] == pred_hash
                and summary["missing"] == 0 and summary["n"] == n, "Stale or mismatched scoring file")
        rows = {r["id"]: r for r in report["rows"]}
        require(len(report["rows"]) == n and rows.keys() == ids, "Score IDs missing or duplicated")
        protocol = [report["scoring_sha256"], report["upstream_sha256"]]
        score, details = summary["score"], {}
        if split == "lb2":
            for r in rows.values():
                r["accuracy"] = r["score"]
            require(sum(r["domain"] == MULTI_DOMAIN for r in rows.values()) == 125,
                    "Expected 125 LongBench v2 multi-document questions")
        if split == "lb1":
            expected = {t: TASKS[t] for t in (MULTI if subset else TASKS)}
            require(Counter(r["task"] for r in rows.values()) == expected, "Wrong LongBench v1 task sizes")
    for i, row in rows.items():
        require(row["task"] == preds[i]["task"] and all(0 <= row[k] <= 1 for k in METRICS[split]),
                "Invalid item score or task")
    actual = metrics(split, rows, sorted(rows), "all")[METRICS[split][0]]
    require(math.isclose(score, actual, abs_tol=.005001 if split == "bcp" else .0001),
            "Official primary score and per-question scores disagree")
    timing = folder / "time.jsonl"
    last = None
    if timing.is_file():
        t = json.loads(timing.read_bytes().splitlines()[-1])
        require(t["sha"] == pred_hash and t["completed"] + t["resumed"] == n, "Stale timing log")
        last = {k: t[k] for k in ("resumed", "completed", "wall_s", "concurrent", "ports")}
    return dict(conf=conf, rows=rows, preds=preds, protocol=protocol, details=details,
                pred_sha256=pred_hash, last=last, source_score_pct=score)


def groups(split, rows, multi):
    ids = sorted(rows)
    out = {"all": ids}
    if split == "lb1":
        out.update({t: [i for i in ids if rows[i]["task"] == t] for t in TASKS})
        out["single"] = [i for i in ids if rows[i]["task"] not in MULTI]
        out["multi"] = [i for i in ids if rows[i]["task"] in MULTI]
    elif split == "lb2":
        for domain in sorted({r["domain"] for r in rows.values()}):
            name = "multi" if domain == MULTI_DOMAIN else domain
            out[name] = [i for i in ids if rows[i]["domain"] == domain]
    if multi:
        require(split in ("lb1", "lb2") and len(out["multi"]) == (600 if split == "lb1" else 125),
                "Expected the announced multi-document subset")
        out["all"] = out.pop("multi")
        if split == "lb1":
            out.pop("single")
        out = {k: v for k, v in out.items() if k == "all" or k in MULTI}
    if split in ("hot", "lb1"):
        for key, flag in (("overlap", True), ("non_overlap", False)):
            out[key] = [i for i in out["all"] if rows[i]["overlap"] == flag]
    return {k: v for k, v in out.items() if v}


def strata(split, rows, ids, name):
    if split == "lb1" and name not in ("overlap", "non_overlap"):
        return [[i for i in ids if rows[i]["task"] == t] for t in sorted({rows[i]["task"] for i in ids})]
    return [ids]


def metrics(split, rows, ids, name):
    parts = strata(split, rows, ids, name)
    if split == "lb1" and name not in ("overlap", "non_overlap"):
        # gr_score uses the upstream rounded per-task F1s in the reported macro.
        task = [round(100 * sum(rows[i]["f1"] for i in part) / len(part), 2) for part in parts]
        return {"f1": round(sum(task) / len(task), 4)}
    return {m: 100 * sum(rows[i][m] for i in ids) / len(ids) for m in METRICS[split]}


def costs(preds, ids):
    rows = [preds[i] for i in ids]
    total = {k: sum(r[k] for r in rows) for k in COUNTS}
    total["tokens"] = total["ipt"] + total["opt"]
    latency = [r["latency"] for r in rows]
    return dict(total=total, mean={k: v / len(ids) for k, v in total.items()},
                latency_s=dict(mean=float(np.mean(latency)), p50=float(np.median(latency)),
                               p95=float(np.quantile(latency, .95))),
                backends=dict(Counter(r["backend"] for r in rows)),
                blank=sum(not r["pred"].strip() for r in rows))


def paired(split, a, b, ids, name, args):
    """Resample paired questions. Equal task weights for LB1, micro for overlap checks."""
    keys = METRICS[split]
    parts = strata(split, a, ids, name)
    rng = np.random.default_rng(args.seed)
    boot = np.zeros((args.bootstrap, len(keys)))
    diffs, weighted = [], []
    for part in parts:
        d = np.array([[float(a[i][k]) - float(b[i][k]) for k in keys] for i in part])
        diffs.append(d)
        weighted.append(d[:, 0] / len(part) / len(parts))
        for start in range(0, args.bootstrap, 64):
            batch = boot[start:start + 64]
            idx = rng.integers(len(part), size=(len(batch), len(part)))
            batch += d[idx].mean(axis=1) * (100 / len(parts))
    ci = np.quantile(boot, [.025, .975], axis=0)
    delta = np.mean([d.mean(axis=0) for d in diffs], axis=0) * 100
    flat = np.concatenate(diffs)
    detail = {k: dict(delta_pp=float(delta[j]), ci95_pp=ci[:, j].tolist(),
                      wins=int((flat[:, j] > 0).sum()), ties=int((flat[:, j] == 0).sum()),
                      losses=int((flat[:, j] < 0).sum())) for j, k in enumerate(keys)}
    if args.holm and name == "all":
        # Two-sided random swaps within pairs under the exchangeability null.
        d = np.concatenate(weighted)
        d = d[d != 0]
        observed = abs(d.sum())
        extreme = 0
        for start in range(0, args.permutations, 128):
            size = min(128, args.permutations - start)
            signs = 2 * rng.integers(2, size=(size, len(d)), dtype=np.int8) - 1
            extreme += int((np.abs((signs * d).sum(axis=1)) >= observed - 1e-14).sum())
        detail[keys[0]]["p"] = (1 + extreme) / (args.permutations + 1)
    return detail


def compare(args):
    runs = [load(t, args.variant) for t in args.tags]
    ref = runs[0]
    conf = ref["conf"]
    split = conf["split"]
    require(not args.split or args.split == split, "Wrong split")
    multi = args.multi or all(r["conf"]["multi"] for r in runs)
    parts = groups(split, ref["rows"], multi)
    ids = parts["all"]
    primary = METRICS[split][0]
    result = dict(split=split, subset="multi" if multi else "full", primary=primary, n=len(ids),
                  tags=args.tags, input_sha256=conf["source_sha256"], protocol=ref["protocol"],
                  seed=args.seed, bootstrap=args.bootstrap, holm=args.holm,
                  permutations=args.permutations if args.holm else 0, runs=[], comparisons=[])
    for run in runs:
        cfg = run["conf"]
        require(cfg["split"] == split and cfg["source_sha256"] == conf["source_sha256"] and
                run["protocol"] == ref["protocol"], "Different datasets, scorers or judges")
        require(groups(split, run["rows"], multi) == parts, "Unpaired IDs or strata. Use --multi for mixed scopes")
        stats = {}
        for name, group in parts.items():
            stats[name] = dict(n=len(group), metrics_pct=metrics(split, run["rows"], group, name),
                               cost=costs(run["preds"], group))
        cost = stats["all"]["cost"]
        if split in ("lb2", "bcp"):
            correct = sum(run["rows"][i]["accuracy"] for i in ids)
            cost["tokens_per_correct"] = cost["total"]["tokens"] / correct if correct else None
        if split == "lb2":
            run["details"]["unparsed"] = sum(not run["rows"][i]["parsed"] for i in ids)
        last = run["last"] if len(run["rows"]) == len(ids) else None
        if last and last["wall_s"] > 0 and not last["resumed"]:
            cost["wall_s"] = last["wall_s"]
            cost["questions_per_s"] = len(ids) / last["wall_s"]
        record = {k: cfg[k] for k in ("tag", "method", "model", "weights", "tokenizer", "seed")}
        record.update(caps={k: cfg[k] for k in ("ipt", "opt", "searches", "window")}, groups=stats,
                      pred_sha256=run["pred_sha256"], last_invocation=last, details=run["details"],
                      source_subset="multi" if cfg["multi"] else "full", source_score_pct=run["source_score_pct"])
        result["runs"].append(record)
        if run is ref:
            continue
        first = result["runs"][0]
        main = first["groups"]["all"]["cost"]
        pair = dict(control=cfg["tag"], same_model=all(first[k] == record[k] for k in ("weights", "tokenizer")),
                    same_caps=first["caps"] == record["caps"], same_seed=first["seed"] == cfg["seed"],
                    same_backend=all(ref["preds"][i]["backend"] == run["preds"][i]["backend"] for i in ids),
                    actual_ratio={k: main["total"][k] / v if v else None for k, v in cost["total"].items()},
                    groups={k: paired(split, ref["rows"], run["rows"], group, k, args)
                            for k, group in parts.items()})
        result["comparisons"].append(pair)
    if args.holm:
        tests = [p["groups"]["all"][primary] for p in result["comparisons"]]
        floor = 0.
        for j, test in enumerate(sorted(tests, key=lambda t: t["p"])):
            floor = min(1., max(floor, (len(tests) - j) * test["p"]))
            test["p_holm"] = floor
    return result


def fmt(x, n=2):
    return "—" if x is None else f"{x:.{n}f}"


def markdown(result):
    split, primary = result["split"], result["primary"]
    runs = result["runs"]
    out = [f"# GraphResearch V2 · {split} · {result['subset']} · {result['n']} 题", "",
           f"主方案为 `{result['tags'][0]}`。主指标为 {primary}，得分列以百分数表示。", ""]

    def table(headers, rows):
        out.append("| " + " | ".join(headers) + " |")
        out.append("|" + "---|" * len(headers))
        for row in rows:
            out.append("| " + " | ".join(str(v).replace("|", "\\|") for v in row) + " |")
        out.append("")

    if split == "lb1":
        out += ["六项、单文档和多文档 F1 按任务等权平均，沿用官方逐任务舍入。重合与非重合行按题平均。", ""]
    if split in ("lb1", "hot"):
        out += ["overlap 表示与另一基准 LongBench v1 或 HotpotQA 的同源重合题。这些子集不能视为独立复验。", ""]
    if split == "lb2":
        out += ["multi 对应 Multi-Document QA，按题统计正确率。", ""]
    if split == "bcp":
        judge = runs[0]["details"]
        out += [f"裁判配置为 `{judge['variant']}`，服务别名为 `{judge['judge_model']}`。"
                "检索召回与引用覆盖均使用全量分母，引用精确率与召回率仅在存在引用的回答上统计。", ""]
    table(["运行", "方法", "模型", "分组", "题数", *METRICS[split]],
          ([r["tag"], r["method"], r["model"], k, g["n"], *[fmt(v) for v in g["metrics_pct"].values()]]
           for r in runs for k, g in r["groups"].items()))
    if split == "bcp":
        table(["运行", "答对", "有引用", "引用精确率", "引用召回率", "裁判解析失败", "未完成或空答"],
              ([r["tag"], d["correct"], d["cited_responses"], fmt(d["citation_precision_cited_pct"]),
                fmt(d["citation_recall_cited_pct"]), d["judge_parse_errors"], d["unjudged_incomplete_or_empty"]]
               for r in runs for d in [r["details"]]))
    out += ["## 实际资源消耗", "",
            "输入、输出、模型调用和搜索均为每题均值。总 Token 为生成答案的输入加输出，单独核算裁判。"
            "时延按题统计，单位为秒。仅完整单次执行报告吞吐，续跑的末次耗时见 JSON。", ""]
    table(["运行", "总 Token", "输入", "输出", "模型调用", "搜索", "平均时延", "P50", "P95", "题/秒", "空答"],
          ([r["tag"], c["total"]["tokens"], *[fmt(c["mean"][k]) for k in ("ipt", "opt", "calls", "searches")],
            *[fmt(c["latency_s"][k], 3) for k in ("mean", "p50", "p95")], fmt(c.get("questions_per_s"), 3),
            c["blank"]] for r in runs for c in [r["groups"]["all"]["cost"]]))
    pairs = result["comparisons"]
    if not pairs:
        return "\n".join(out)
    out += ["## 主方案减对照", "",
            "资源比为主方案用量除以对照用量。上限核对输入、输出、搜索次数与上下文窗口，后端按题核对日志。"
            "同上限无法保证实际消耗一致，换模结果也不能单独证明算法收益。", ""]
    table(["对照", "同权重及分词器", "同上限", "同后端", "同种子", "输入比", "输出比", "总 Token 比"],
          ([p["control"], *["是" if p[k] else "否" for k in ("same_model", "same_caps", "same_backend", "same_seed")],
            *[fmt(p["actual_ratio"][k], 3) for k in ("ipt", "opt", "tokens")]] for p in pairs))
    out += [f"差值和 95% 区间单位为百分点。按题配对 bootstrap {result['bootstrap']} 次，"
            f"种子 {result['seed']}。LongBench v1 宏平均按任务分层重采样，差值使用未舍入分数。", ""]
    extra = ["p", "Holm p"] if result["holm"] else []
    if extra:
        out += [f"仅检验本次所选范围内主指标的 {len(pairs)} 个对照。配对双侧随机置换 "
                f"{result['permutations']} 次并作 Holm 校正。子组和次指标区间为描述性结果。", ""]
    table(["对照", "分组", "指标", "差值", "95% 区间", "胜/平/负", *extra],
          ([p["control"], group, name, fmt(t["delta_pp"]),
            "[" + ", ".join(fmt(v) for v in t["ci95_pp"]) + "]",
            f"{t['wins']}/{t['ties']}/{t['losses']}",
            *([fmt(t.get("p"), 5), fmt(t.get("p_holm"), 5)] if extra else [])]
           for p in pairs for group, tests in p["groups"].items() for name, t in tests.items()))
    return "\n".join(out)


def write(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf8", dir=path.parent, delete=False) as f:
        f.write(body)
    Path(f.name).replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags", nargs="+", help="Target first, then zero or more controls")
    p.add_argument("--split", choices=SIZES, help="Optional assertion, inferred from manifest")
    p.add_argument("--variant", default="qwen3-32b-bf16")
    p.add_argument("--multi", action="store_true", help="Select only LongBench multi-document items")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--holm", action="store_true", help="Test primary deltas and Holm-adjust across controls")
    p.add_argument("--permutations", type=int, default=10000)
    p.add_argument("--seed", type=int, default=20261218)
    p.add_argument("--out", type=Path, help="Output stem, .md or .json")
    args = p.parse_args()
    if len(set(args.tags)) != len(args.tags) or not all(re.fullmatch(r"[\w-]+", t) for t in args.tags):
        p.error("Use distinct V2 tags")
    if not re.fullmatch(r"[\w-][\w.-]*", args.variant) or min(args.bootstrap, args.permutations) < 1 or args.seed < 0:
        p.error("Invalid variant, seed or sample count")
    result = compare(args)
    stem = args.out
    if stem is None:
        label = "__".join(args.tags)
        if len(label.encode()) > 140:
            label = args.tags[0] + "__" + digest(label.encode())[:16]
        stem = ROOT / "reports/gr2/compare" / f"{result['split']}_{result['subset']}__{label}"
        if result["split"] == "bcp":
            stem = stem.parent / args.variant / stem.name
    elif stem.suffix in (".md", ".json"):
        stem = stem.with_suffix("")
    js, md = Path(str(stem) + ".json"), Path(str(stem) + ".md")
    if any(js.resolve().is_relative_to(ROOT / folder) for folder in ("private", "runs", "reports/gr2/bcp")):
        p.error("Use an output separate from source runs and scoring data")
    write(js, json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    write(md, markdown(result))
    print(js, md, sep="\n")


if __name__ == "__main__":
    main()
