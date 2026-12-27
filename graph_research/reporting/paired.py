"""Frozen BCP repetitions, clustered by question, using only existing score artifacts.

python -m v3report.paired --group graph=v3_main,v3_main43 \
  --group native=v3_qwen,v3_qwen43 --out reports/gr3/paired
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from graph_research.runtime.compare import ROOT, costs, digest, load, read, require, write

N = 830
FIXED = ("model", "weights", "tokenizer", "source_sha256", "opt", "searches", "window", "retriever")
VARIABLE = {"tag", "freeze", "seed"}
TOL = .05


def tool_mode(conf):
    if "v3lab/run.py" not in conf["code"]:
        require(not conf["tag"].startswith("v3_"), "V3 tool code not registered")
        return "prefix"
    mode, _, ctrl = conf["method"].removeprefix("recover_").partition("_")
    require(mode in ("prefix", "auto", "manual") and ctrl and
            (mode != "manual" or ctrl.startswith("mask")), "Unknown V3 reading mode")
    return mode


def sealed(tag, variant):
    # Refuse before reading an answer if the official summary has not yet been published.
    summary = ROOT / "reports/gr2/bcp" / variant / tag / "summary.json"
    manifest = ROOT / "runs/gr2" / tag / "manifest.json"
    require(summary.is_file() and read(summary)["n"] == N, f"{tag}: missing completed BCP score")
    cfg = read(manifest)
    require(cfg["split"] == "bcp" and not cfg["multi"] and not cfg["offset"] and
            not cfg["limit"] and re.fullmatch(r"[\w-]+", cfg["freeze"]), f"{tag}: invalid scope")
    plan = ROOT / "reports/gr2" / (cfg["freeze"] + ".json")
    require(read(plan)["runs"][tag] == cfg, f"{tag}: manifest changed since registration")
    record = load(tag, variant)
    require(record["conf"] == cfg, f"{tag}: manifest changed while loading")
    ids = sorted(record["rows"])
    require(len(ids) == N and {p["backend"] for p in record["preds"].values()} == {"agentir4-prefix"},
            f"{tag}: expected all 830 AgentIR questions")
    src = ROOT / "private/gr2/evals" / variant / "gr2" / tag / "answers/scores.json"
    raw = read(src)
    require(set(raw) == set(ids) and all(type(r["judged"]) is bool and
            (r["judged"] or not r["correct"]) for r in raw.values()), f"{tag}: invalid judgment flags")
    judged = np.array([raw[q]["judged"] for q in ids])
    require(int((~judged).sum()) == record["details"]["unjudged_incomplete_or_empty"],
            f"{tag}: unmatched submission flags")
    matched = {k: v for k, v in cfg["ingredients"].items()
               if "/agentir/" in k or "/models/" in k or "/qwen_tokenizer/" in k}
    require(any(k.endswith("/agentir/verified.sha256") for k in matched), f"{tag}: unpinned retrieval")
    c = costs(record["preds"], ids)
    t = record["last"]
    wall = t["wall_s"] if t and not t["resumed"] and t["completed"] == N else None
    acc = np.array([record["rows"][q]["accuracy"] for q in ids], dtype=np.int32)
    lat = [record["preds"][q]["latency"] for q in ids]
    totals = c["total"]
    info = dict(tag=tag, seed=cfg["seed"], correct=int(acc.sum()), judged=int(judged.sum()),
                missing=int((~judged).sum()), accuracy_pct=100*float(acc.mean()),
                cost=c, wall_s_if_uninterrupted=wall, freeze=cfg["freeze"],
                pred_sha256=record["pred_sha256"], manifest_sha256=digest(manifest.read_bytes()),
                score_sha256=digest(src.read_bytes()), details=record["details"])
    return dict(ids=ids, config=cfg, tool=tool_mode(cfg), assets=matched, protocol=record["protocol"],
                ok=acc, judged=judged, latency=lat, tokens=totals["tokens"], stats=info)


def check_match(ref, run, args):
    a, b = ref["config"], run["config"]
    for key in FIXED:
        require(a[key] == b[key], f"{b['tag']}: different {key}")
    require(ref["protocol"] == run["protocol"] and ref["ids"] == run["ids"] and
            ref["assets"] == run["assets"], f"{b['tag']}: different judge, IDs or assets")
    require(a["ipt"] == b["ipt"] or args.allow_input_gap,
            f"{b['tag']}: input cap differs, use --allow-input-gap for a cost diagnostic")
    require(ref["tool"] == run["tool"] or args.allow_tool_gap,
            f"{b['tag']}: tool mode differs, use --allow-tool-gap for a permissions diagnostic")


def stats(runs):
    cfg = runs[0]["config"]
    ok = np.stack([r["ok"] for r in runs])
    n = ok.size
    stats = [r["stats"] for r in runs]
    counts = {k: sum(s["cost"]["total"][k] for s in stats) for k in stats[0]["cost"]["total"]}
    latency = np.array([r["latency"] for r in runs])
    return dict(tags=[s["tag"] for s in stats], method=cfg["method"], tool=runs[0]["tool"],
                caps={k: cfg[k] for k in ("ipt", "opt", "window", "searches")},
                correct=ok.sum(axis=1).tolist(), per_seed_accuracy=(100*ok.mean(axis=1)).tolist(),
                mean_accuracy=100*float(ok.mean()), changed_correctness=int((np.ptp(ok, axis=0)>0).sum()),
                missing=[s["missing"] for s in stats], totals=counts, mean={k:v/n for k,v in counts.items()},
                mean_tokens=counts["tokens"]/n, per_seed_tokens=[r["tokens"]/N for r in runs],
                tokens_per_correct=counts["tokens"]/int(ok.sum()) if ok.sum() else None,
                p95_s=float(np.quantile(latency,.95)), per_seed=stats)


def decomposition(a, b):
    x, y = a["judged"], b["judged"]
    diff = a["ok"] - b["ok"]
    def tally(mask):
        d = diff[mask]
        return dict(n=len(d),wins=int((d>0).sum()),ties=int((d==0).sum()),
                    losses=int((d<0).sum()),net=int(d.sum()))
    both, left, right = tally(x&y), tally(x&~y), tally(~x&y)
    total = tally(np.ones(N,dtype=bool))
    one = left["net"]+right["net"]
    require(one+both["net"] == total["net"], "Decomposition did not reconcile")
    return dict(seed=a["config"]["seed"], **total, delta_pp=100*total["net"]/N, both=both,
                target_only=left, control_only=right, neither=int((~x&~y).sum()), one_side_net=one)


def paired(a, b, args):
    # Match the V2 replicates convention. A bootstrap draw always contains 830 questions.
    by_seed = np.stack([x["ok"]-y["ok"] for x,y in zip(a,b)])
    d = by_seed.sum(axis=0)
    pp = (100.*by_seed).mean(axis=0)
    rng = np.random.default_rng(args.seed)
    bootstrap = np.empty(args.bootstrap)
    for start in range(0,len(bootstrap),128):
        batch = bootstrap[start:start+128]
        batch[:] = pp[rng.integers(N,size=(len(batch),N))].mean(axis=1)
    # Exchange the entire seed vector for each question. Integer contrasts avoid roundoff ties.
    nz = d[d != 0]
    extreme, observed = 0, abs(d.sum())
    for start in range(0,args.permutations,128):
        size = min(args.permutations-start,128)
        signs = 2*rng.integers(2,size=(size,len(nz)),dtype=np.int8)-1
        extreme += int((np.abs((signs*nz).sum(axis=1)) >= observed).sum())
    atm, btm = [[x["tokens"] for x in group] for group in (a,b)]
    require(min(btm)>0, "Zero control token cost")
    ratio = sum(atm)/sum(btm)
    ratios = [x/y for x,y in zip(atm,btm)]
    match = lambda x: abs(x-1) <= TOL+1e-12
    return dict(delta_pp=float(pp.mean()), ci95_pp=np.quantile(bootstrap,[.025,.975]).tolist(),
                wins=int((d>0).sum()), ties=int((d==0).sum()), losses=int((d<0).sum()),
                p=(1+extreme)/(1+args.permutations), seed_deltas=(100.*by_seed).mean(axis=1).tolist(),
                same_input_cap=a[0]["config"]["ipt"] == b[0]["config"]["ipt"],
                same_tool=a[0]["tool"] == b[0]["tool"], tokens_saved=100*(1-ratio),
                token_ratio=ratio, per_seed_ratios=ratios, mean_within_5pct=match(ratio),
                all_seeds_within_5pct=all(map(match,ratios)),
                per_seed=[decomposition(x,y) for x,y in zip(a,b)])


def compare(args):
    groups = {}
    tags_used = set()
    reference = None
    for group in args.group:
        name, _, labels = group.partition("=")
        require(name not in groups and re.fullmatch(r"[\w-]+",name), "Invalid or repeated group name")
        runs = {}
        for tag in labels.split(","):
            require(re.fullmatch(r"[\w-]+",tag) and tag not in tags_used, "Invalid or repeated tag")
            tags_used.add(tag)
            run = sealed(tag,args.variant)
            cfg = run["config"]
            seed = cfg["seed"]
            require(type(seed) is int and seed not in runs, f"{name}: invalid or duplicate seed")
            if reference is None:
                reference = run
            check_match(reference,run,args)
            if runs:
                first = next(iter(runs.values()))["config"]
                differing = {k for k in cfg.keys() | first.keys() if cfg.get(k)!=first.get(k)}
                require(differing <= VARIABLE, f"{name}: changed settings across seeds {differing-VARIABLE}")
            runs[seed] = run
        if not groups:
            target, seeds = name,sorted(runs)
        require(sorted(runs)==seeds, f"{name}: expected paired seeds {seeds}")
        groups[name] = [runs[s] for s in seeds]
    pairs = {k:paired(groups[target],v,args) for k,v in groups.items() if k!=target}
    floor = 0.
    for j,item in enumerate(sorted(pairs.values(),key=lambda x:x["p"])):
        floor = min(1.,max(floor,(len(pairs)-j)*item["p"]))
        item["p_holm"] = floor
    return dict(n_questions=N, target=target, seeds=seeds, protocol=reference["protocol"],
                common={k:reference["config"][k] for k in FIXED}, asset_hashes=reference["assets"],
                bootstrap=args.bootstrap, permutations=args.permutations, rng_seed=args.seed,
                groups={k:stats(v) for k,v in groups.items()}, comparisons=pairs,
                note="Question clusters, not independent seeds. Missing means not judged. Token ratios are target/control.")


def markdown(r):
    out=[f"# BrowseComp-Plus · {N} 题配对报告", "",
         f"主组为 `{r['target']}`，生成模型 `{r['common']['model']}`，裁判 `{r['protocol'][1]}`。"
         f"生成种子为 {', '.join(map(str,r['seeds']))}。各组共享题目、权重、分词器、检索器和评分协议。",""]
    def table(headers,rows):
        out.extend(["| "+" | ".join(headers)+" |","|"+"---|"*len(headers)])
        out.extend("| "+" | ".join(map(str,row))+" |" for row in rows)
        out.append("")
    groups, pairs = r["groups"],r["comparisons"]
    if any(not (p["same_tool"] and p["same_input_cap"]) for p in pairs.values()):
        out.extend(["**存在输入上限或工具权限差异。** 对应比较只作诊断，不能单独归因于协作算法。",""])
    table(["组","方法","工具","输入上限","平均准确率","正确性变化题数","每题 Token","每题搜索","P95 秒"],
          ([k,g["method"],g["tool"],g["caps"]["ipt"],f"{g['mean_accuracy']:.2f}%",
            g["changed_correctness"],f"{g['mean_tokens']:,.0f}",f"{g['mean']['searches']:.2f}",
            f"{g['p95_s']:.2f}"] for k,g in groups.items()))
    out.extend([f"窗口 {r['common']['window']}，最多输出 {r['common']['opt']} Token、搜索 {r['common']['searches']} 次。"
                "正确性变化统计至少一次对、一次错的题数。Token 计生成模型调用的输入加输出，不含裁判。",""])
    table(["运行","种子","正确","缺答","裁判解析失败","输入/题","输出/题","调用/题","检索/题","P95 秒"],
          ([s["tag"],s["seed"],s["correct"],s["missing"],s["details"]["judge_parse_errors"],
            *(f"{s['cost']['mean'][k]:.2f}" for k in ("ipt","opt","calls","searches")),
            f"{s['cost']['latency_s']['p95']:.2f}"] for g in groups.values() for s in g["per_seed"]))
    out.extend(["## 主组减对照","",
                f"先对同题各个种子的正确标记取平均，再对 {N} 题配对重采样 {r['bootstrap']:,} 次。"
                f"双侧置换以整题交换全部种子，共 {r['permutations']:,} 次。随机种子 {r['rng_seed']}。"
                f"Holm 校正覆盖本次 {len(pairs)} 个准确率比较。95% 区间逐项计算，结论仅适用于所列种子。",""])
    table(["对照","准确率差（百分点）","95% 区间","题均胜/平/负","p","Holm p","Token 节省","均值匹配","各轮均匹配"],
          ([k,f"{p['delta_pp']:+.2f}","["+", ".join(f"{v:.2f}" for v in p["ci95_pp"])+"]",
            f"{p['wins']}/{p['ties']}/{p['losses']}",f"{p['p']:.5f}",f"{p['p_holm']:.5f}",
            f"{p['tokens_saved']:.2f}%",*("是" if p[t] else "否" for t in ("mean_within_5pct","all_seeds_within_5pct"))]
           for k,p in pairs.items()))
    out.extend(["实耗匹配要求主组与对照的平均总 Token 比在 0.95～1.05 之间。各轮匹配要求每个种子都满足该条件。"
                "同上限不保证实耗匹配，Token 匹配也无法保证 GPU 成本相同。","",
                "## 每轮胜负与交卷情况","",
                "缺答沿用官方未进入裁判的未完成或空答记录。裁判解析失败另列。双方交卷子集随策略变化，只用于诊断。"
                "单方净增等于仅主组交卷且正确的题数减去仅对照交卷且正确的题数。",""])
    table(["对照","种子","全量胜/平/负","净胜","双方交卷","双方胜/平/负","双方净增","单方净增","均未交卷"],
          ([k,s["seed"],f"{s['wins']}/{s['ties']}/{s['losses']}",s["net"],b["n"],
            f"{b['wins']}/{b['ties']}/{b['losses']}",b["net"],s["one_side_net"],s["neither"]]
           for k,p in pairs.items() for s in p["per_seed"] for b in [s["both"]]))
    return "\n".join(out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", action="append", required=True, metavar="NAME=TAG[,TAG...]")
    parser.add_argument("--variant", default="qwen3-32b-bf16")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--permutations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--allow-input-gap", action="store_true")
    parser.add_argument("--allow-tool-gap", action="store_true")
    args=parser.parse_args()
    if len(args.group)<2 or not re.fullmatch(r"[\w-][\w.-]*",args.variant):
        parser.error("Require a target, at least one control and a valid judge variant")
    if min(args.permutations,args.bootstrap)<1 or args.seed<0:
        parser.error("Invalid bootstrap, permutations or seed")
    stem=args.out.with_suffix("") if args.out.suffix in (".md",".json") else args.out
    paths=[Path(str(stem)+ext).resolve() for ext in (".json",".md")]
    for path in paths:
        if path.exists() or any(path.is_relative_to(ROOT / d) for d in
               ("runs","reports/gr2","private/gr2","private/gr3/horizon","private/gr3/eq")):
            parser.error(f"Use a new output outside scoring and input files: {path}")
    try:
        result=compare(args)
    except (KeyError, ValueError, OSError) as err:
        parser.error(str(err))
    text=markdown(result)
    write(paths[0],json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    write(paths[1],text)
    print(*paths,sep="\n")


if __name__=="__main__":
    main()
