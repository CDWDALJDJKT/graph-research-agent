"""Paired 2x2 analysis of four formal V2 tags, in the order 11, 10, 01, 00.

python -m v2lab.effects b4graph b4dag b4memory b4fixed --split bcp
python -m v2lab.effects FULL NO_VERIFY NO_GAP FIXED --multi
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np

if __package__:
    from . import compare as c
else:
    import compare as c


CELLS = ("11", "10", "01", "00")
SEARCH = ("fusion", "dag", "memory", "fixed")
READER = ("v2full", "v2noverify", "v2nogap", "v2fixed")
# Each contrast multiplies the same vector [Y11, Y10, Y01, Y00].
CONTRASTS = {
    "dynamic_given_verify_off": ("A 在 B 关闭时", [0, 1, 0, -1]),
    "dynamic_given_verify_on": ("A 在 B 开启时", [1, 0, -1, 0]),
    "verify_given_dynamic_off": ("B 在 A 关闭时", [0, 0, 1, -1]),
    "verify_given_dynamic_on": ("B 在 A 开启时", [1, -1, 0, 0]),
    "dynamic_main": ("A 平均主效应", [.5, .5, -.5, -.5]),
    "verify_main": ("B 平均主效应", [.5, -.5, .5, -.5]),
    "interaction": ("A × B 交互", [1, -1, -1, 1]),
    "full_minus_fixed": ("全开减全关", [1, 0, 0, -1]),
}
MATRIX = np.asarray([weights for _, weights in CONTRASTS.values()])


def estimate(split, rows, name, ids, repeats, seed):
    """Sample question IDs jointly for all four cells and all metrics."""
    keys = c.METRICS[split]
    parts = c.strata(split, rows[0], ids, name)
    rng = np.random.default_rng(seed)
    mean = np.zeros((4, len(keys)))
    boot = np.zeros((repeats, 4, len(keys)))
    for part in parts:
        values = np.asarray([[[r[i][k] for k in keys] for r in rows] for i in part], dtype=float)
        n = len(part)
        scale = 100 / len(parts)
        mean += values.mean(axis=0) * scale
        for start in range(0, repeats, 64):
            batch = boot[start:start + 64]
            # Count draws once per question instead of copying four full run arrays.
            idx = rng.integers(n, size=(len(batch), n))
            idx += np.arange(len(batch))[:, None] * n
            counts = np.bincount(idx.ravel(), minlength=idx.size).reshape(idx.shape)
            batch += np.einsum("bi,icm->bcm", counts.astype(float), values) * (scale / n)
    point = np.einsum("jc,cm->jm", MATRIX, mean)
    draws = np.einsum("jc,bcm->bjm", MATRIX, boot)
    lo, hi = np.quantile(draws, [.025, .975], axis=0)
    return {
        "n": len(ids),
        "metrics_pct": {cell: c.metrics(split, r, ids, name) for cell, r in zip(CELLS, rows)},
        "effects": {
            k: {key: dict(delta_pp=float(point[j, m]), ci95_pp=[float(lo[j, m]), float(hi[j, m])])
                for j, key in enumerate(CONTRASTS)}
            for m, k in enumerate(keys)
        },
    }


def analyze(args):
    runs = [c.load(t, args.variant) for t in args.tags]
    configs = [r["conf"] for r in runs]
    split = configs[0]["split"]
    c.require(not args.split or args.split == split, "Unexpected benchmark")
    methods = SEARCH if split == "bcp" else READER
    if split == "bcp" and configs[0]["method"] == "recover_fusion":
        methods = tuple("recover_" + m for m in SEARCH)
    if split in ("lb1", "lb2") and configs[0]["method"] == "contrast":
        methods = ("contrast", "contrast_noverify", "contrast_nogap", "contrast_fixed")
    if split == "lb2" and configs[0]["method"] == "brief":
        methods = ("brief", "brief_noverify", "brief_nogap", "brief_fixed")
    c.require(tuple(cfg["method"] for cfg in configs) == methods,
              "Expected tags with methods in this order: " + ", ".join(methods))
    multi = args.multi or all(cfg["multi"] for cfg in configs)
    parts = c.groups(split, runs[0]["rows"], multi)
    ids = parts["all"]
    shared = ("split", "source_sha256", "weights", "tokenizer", "seed", "ipt", "opt", "window", "searches")
    for run in runs[1:]:
        for k in shared:
            c.require(run["conf"][k] == configs[0][k], f"Four-cell experiment differs in {k}")
        c.require(run["protocol"] == runs[0]["protocol"], "Scoring protocols or judge models differ")
        c.require(c.groups(split, run["rows"], multi) == parts, "Unpaired groups. Use --multi for mixed scopes")
        c.require(all(run["preds"][i]["backend"] == runs[0]["preds"][i]["backend"] for i in ids),
                  "Four-cell experiment has inconsistent backends")
    cells = {}
    for key, cfg, run in zip(CELLS, configs, runs):
        cells[key] = dict(tag=cfg["tag"], model=cfg["model"], method=cfg["method"],
                          source_subset="multi" if cfg["multi"] else "full",
                          pred_sha256=run["pred_sha256"], cost=c.costs(run["preds"], ids))
    factors = ({"A": "动态搜索扩展", "B": "自适应停止与风险触发校验"} if split == "bcp" else
               {"A": "按证据缺口扩展", "B": "条件校验"})
    return dict(split=split, subset="multi" if multi else "full", n=len(ids), primary=c.METRICS[split][0],
                cells=cells, factors=factors, cell_order=CELLS, protocol=runs[0]["protocol"],
                settings={k: configs[0][k] for k in shared},
                same_code=all(cfg.get("code") == configs[0].get("code") for cfg in configs),
                bootstrap=args.bootstrap, bootstrap_seed=args.seed,
                contrasts={k: w for k, (_, w) in CONTRASTS.items()},
                groups={name: estimate(split, [r["rows"] for r in runs], name, group, args.bootstrap, args.seed)
                        for name, group in parts.items()})


def markdown(doc):
    out = [f"# 四格消融 · {doc['split']} · {doc['subset']} · {doc['n']} 题", "",
           f"第一位 A 控制{doc['factors']['A']}，第二位 B 控制{doc['factors']['B']}。1 表示开启，0 表示关闭。",
           f"主指标为 {doc['primary']}。所有方案按题配对，输入和输出 Token、搜索均为每题实耗均值。", ""]
    if doc["split"] == "bcp":
        out += [f"裁判配置为 `{doc['protocol'][1]}`。B 同时影响检索停止和校验，无法单独识别校验的贡献。"
                "引用覆盖以全量题目为分母。", ""]
    if not doc["same_code"]:
        out += ["四组代码指纹存在差异，需核对其他实现变化后再解释开关效应。", ""]
    out += ["| 组合 | 运行 | 方法 | 模型 | 输入 | 输出 | 搜索 |", "|---|---|---|---|---|---|---|"]
    for cell, row in doc["cells"].items():
        cost = row["cost"]["mean"]
        out.append(f"| {cell} | {row['tag']} | {row['method']} | {row['model']} | "
                   f"{cost['ipt']:.1f} | {cost['opt']:.1f} | {cost['searches']:.2f} |")
    out += ["", "## 分组成绩（%）", "", "| 分组 | 题数 | 指标 | 11 | 10 | 01 | 00 |",
            "|---|---|---|---|---|---|---|"]
    for name, g in doc["groups"].items():
        for k in g["effects"]:
            cells = " | ".join(c.fmt(g["metrics_pct"][cell][k]) for cell in CELLS)
            out.append(f"| {name} | {g['n']} | {k} | {cells} |")
    out += ["", "## 条件效应、主效应与交互项（百分点）", "",
            "条件效应为另一开关固定时开启减关闭。主效应取两个条件效应的等权平均。"
            "交互项为 11 − 10 − 01 + 00，正值表示联合增益高于两个单开增益之和。",
            f"各组按题配对 bootstrap {doc['bootstrap']} 次，随机种子 {doc['bootstrap_seed']}。"
            "四格共享每次抽样，方括号内为逐项 95% 百分位区间，未做多重比较校正。", ""]
    if doc["split"] == "lb1":
        out += ["六项、单文档及多文档按任务分层抽样、等权平均。展示分数沿用官方逐任务舍入，"
                "差值使用未舍入分数。与 HotpotQA 重合及非重合子集按题平均。", ""]
    for metric in c.METRICS[doc["split"]]:
        out += [f"### {metric}", "", "| 分组 | 比较 | 差值 [95% 区间] |", "|---|---|---|"]
        for name, g in doc["groups"].items():
            for key, value in g["effects"][metric].items():
                lo, hi = value["ci95_pp"]
                out.append(f"| {name} | {CONTRASTS[key][0]} | {value['delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
        out.append("")
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags", nargs=4, help="Full, dynamic-only, verify-only, fixed")
    p.add_argument("--split", choices=c.SIZES)
    p.add_argument("--multi", action="store_true", help="LongBench multi-document questions only")
    p.add_argument("--variant", default="qwen3-32b-bf16")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=20261218)
    p.add_argument("--out", type=Path, help="Output stem, .md or .json")
    args = p.parse_args()
    if len(set(args.tags)) != 4 or not all(re.fullmatch(r"[\w-]+", t) for t in args.tags):
        p.error("Supply four distinct formal tags")
    if args.bootstrap < 1 or args.seed < 0 or not re.fullmatch(r"[\w-][\w.-]*", args.variant):
        p.error("Invalid bootstrap size, seed or judge variant")
    doc = analyze(args)
    stem = args.out
    if stem is None:
        folder = c.ROOT / "reports/gr2/effects"
        if doc["split"] == "bcp":
            folder /= args.variant
        label = "__".join(args.tags)
        if len(label.encode()) > 140:
            label = c.digest(label.encode())[:20]
        stem = folder / f"{doc['split']}_{doc['subset']}__{label}"
    elif stem.suffix in (".md", ".json"):
        stem = stem.with_suffix("")
    js, md = Path(str(stem) + ".json"), Path(str(stem) + ".md")
    if any(js.resolve().is_relative_to(c.ROOT / folder) for folder in ("private", "runs", "reports/gr2/bcp")):
        p.error("Use separate report and scoring paths")
    c.write(js, json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    c.write(md, markdown(doc))
    print(js, md, sep="\n")


if __name__ == "__main__":
    main()
