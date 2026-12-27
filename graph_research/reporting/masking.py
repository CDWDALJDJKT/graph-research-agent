"""Aggregate V3 observation masking after all 36 BCP prediction sets are sealed.

Run on the local host with python -B -m v3report.masking. No model, grader,
reference answers, original questions, or network services are required.
"""
from collections import Counter
from hashlib import sha256
import json
from math import ceil
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "reports/gr2/v3_search.json"
RUNS = ROOT / "runs/gr2"
OUT = ROOT / "reports/gr3/masking.json"
N = 830
EXPECTED = {(f"auto_mask{k}", seed) for k in (2, 5) for seed in (42, 43)} | {
    ("prefix_mask5", 42), ("auto_mask0", 42), ("manual_mask2", 42), ("manual_mask5", 42)}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sealed():
    """Check every completion marker before opening even the first prediction."""
    raw = REGISTRY.read_bytes()
    runs = json.loads(raw)["runs"]
    require(len(runs) == 36, "incomplete formal registry")
    reference = next(iter(runs.values()))
    masks = {}
    seals = {}
    for tag, cfg in runs.items():
        require(re.fullmatch(r"v3_\w+", tag) and cfg["tag"] == tag and cfg["split"] == "bcp"
                and cfg["freeze"] == "v3_search" and not (cfg["multi"] or cfg["offset"] or cfg["limit"]),
                f"{tag}: not a complete registered BCP run")
        require(len(cfg["ids"]) == len(set(cfg["ids"])) == N and cfg["ids"] == reference["ids"]
                and cfg["source_sha256"] == reference["source_sha256"], f"{tag}: inconsistent questions")
        directory = RUNS / tag
        require(json.loads((directory / "manifest.json").read_bytes()) == cfg, f"{tag}: registration changed")
        last = json.loads((directory / "time.jsonl").read_bytes().splitlines()[-1])
        require(last["resumed"] + last["completed"] == N, f"{tag}: run incomplete")
        seals[tag] = last["sha"]
        if "mask" in cfg["method"]:
            masks[tag] = cfg
    require(len(masks) == len(EXPECTED) and
            {(c["method"], c["seed"]) for c in masks.values()} == EXPECTED,
            "expected all predeclared auto, manual and prefix masking variants")
    # Match the full prediction digest and ID set of every arm before processing traces.
    expected_ids = set(reference["ids"])
    for tag, signature in seals.items():
        data = (RUNS / tag / "pred.jsonl").read_bytes()
        require(sha256(data).hexdigest() == signature, f"{tag}: prediction seal mismatch")
        ids = [json.loads(line)["id"] for line in data.splitlines()]
        require(len(ids) == N and set(ids) == expected_ids, f"{tag}: missing or duplicate predictions")
    return masks, seals, sha256(raw).hexdigest()


def one(events, kind, tag):
    matches = [e for e in events if e["kind"] == kind]
    require(len(matches) == 1, f"{tag}: expected one {kind}")
    return matches[0]


def track(events, pred, cfg, hist):
    """Reconstruct consuming calls independently of mask_summary, then reconcile."""
    tag = cfg["tag"]
    mode, window = cfg["method"].split("_mask")
    config = one(events, "mask_config", tag)
    stats = one(events, "mask_summary", tag)
    final = one(events, "search_final", tag)
    require(config["keep"] == stats["keep"] == int(window)
            and config["readback"] == stats["readback"] == (mode == "manual")
            and pred["details"]["mask"] == {k: v for k, v in stats.items() if k != "kind"},
            f"{tag}: inconsistent mask configuration or summary")
    counts = Counter()
    step = 0
    restored = None
    for e in events:
        kind = e["kind"]
        if kind == "mask_archive":
            turn = e["turn"]
            require(turn == step + 1 and e["removed"] > 0 and config["keep"] > 0,
                    f"{tag}: inconsistent archive step")
            if not counts["replaced_observations"]:
                hist["first_replacement"][turn] += 1
            hist["replaced_observations"][turn] += e["removed"]
            counts["replacement_events"] += 1
            counts["replaced_observations"] += e["removed"]
        elif kind == "search_close":
            require(e["method"] == "mask", f"{tag}: non-mask close")
            step += 1
        elif kind == "reserved_close":
            restored = e["restored"]
            counts["ledger_fallback"] += int(restored)
        elif kind == "recovery":
            counts["recovery_attempts"] += 1
        elif kind == "read_window":
            counts["window_attempts"] += 1
            counts["window_hits"] += int(e["hit"])
        elif kind == "retrieval":
            counts["searches"] += 1
        elif kind == "llm":
            role = e["role"]
            require(role in ("mask_act", "mask_close", "finalize_incomplete"),
                    f"{tag}: unexpected call in masking trace")
            counts.update(ipt=e["ipt"], opt=e["opt"], calls=1)
            if role == "mask_act":
                step += 1
            if role == "mask_close":
                require(restored is not None, f"{tag}: missing terminal context decision")
            # Neither ledger reconstruction nor a later recovery uses working history.
            if counts["replaced_observations"] and (
                    role == "mask_act" or (role == "mask_close" and not restored)):
                if not counts["masked_forwards"]:
                    hist["first_masked_forward"][step] += 1
                hist["masked_forwards"][step] += 1
                counts["masked_forwards"] += 1
                counts["masked_act" if role == "mask_act" else "masked_close"] += 1
                counts["masked_forwards_with_input_cut"] += int(e["cut"] > 0)
    require(step > 0 and counts["replaced_observations"] == stats["archived"]
            and counts["masked_forwards"] == stats["forwards_after_mask"],
            f"{tag}: trace and masking counts disagree")
    require(all(counts[k] == pred[k] for k in ("ipt", "opt", "calls", "searches"))
            and final["searches"] == pred["searches"], f"{tag}: cost mismatch")
    counts.update(loop_turns_inferred=step, tool_errors=stats["tool_errors"],
                  blank=int(not pred["pred"].strip()),
                  nonblank_without_exact=int(bool(pred["pred"].strip()) and not final["has_exact"]),
                  tokens=pred["ipt"] + pred["opt"])
    return counts


def summarize(rows):
    n = len(rows)
    if not n:
        return {"n": 0}
    totals = Counter()
    for counts, _ in rows:
        totals.update(counts)
    latency = sorted(t for _, t in rows)
    return dict(n=n, blank=totals["blank"], nonblank_without_exact=totals["nonblank_without_exact"],
                mean={k: round(totals[k] / n, 4)
                      for k in ("ipt", "opt", "tokens", "calls", "searches", "window_attempts", "window_hits")},
                total_tokens=totals["tokens"], mean_latency_s=round(sum(latency) / n, 4),
                p95_latency_s=latency[ceil(.95 * n) - 1])


def aggregate(cfg, seal):
    tag = cfg["tag"]
    directory = RUNS / tag
    data = (directory / "pred.jsonl").read_bytes()
    require(sha256(data).hexdigest() == seal, f"{tag}: changed predictions")
    predictions = {r["id"]: r for r in map(json.loads, data.splitlines())}
    hist = {k: Counter() for k in ("first_replacement", "first_masked_forward",
                                  "replaced_observations", "masked_forwards")}
    totals, questions = Counter(), Counter()
    trace_hash = sha256()
    rows = []
    with (directory / "trace.jsonl").open("rb") as handle:
        for line in handle:
            trace_hash.update(line)
            record = json.loads(line)
            pred = predictions.pop(record["id"], None)
            require(pred is not None, f"{tag}: duplicate or unexpected trace")
            counts = track(record["events"], pred, cfg, hist)
            totals.update(counts)
            replaced = bool(counts["replaced_observations"])
            used = bool(counts["masked_forwards"])
            questions.update(replaced=int(replaced), masked_forward=int(used),
                             replaced_but_never_used=int(replaced and not used),
                             masked_act=int(counts["masked_act"] > 0),
                             masked_close_only=int(used and not counts["masked_act"]),
                             ledger_fallback=int(counts["ledger_fallback"] > 0),
                             recovery_attempted=int(counts["recovery_attempts"] > 0))
            rows.append((counts, pred["latency"]))
    require(not predictions and len(rows) == N, f"{tag}: incomplete traces")
    return dict(method=cfg["method"], seed=cfg["seed"], pred_sha256=seal,
                trace_sha256=trace_hash.hexdigest(), configured_questions=N, questions=questions,
                totals={k: totals[k] for k in (
                    "loop_turns_inferred", "replacement_events", "replaced_observations",
                    "masked_forwards", "masked_act", "masked_close", "masked_forwards_with_input_cut",
                    "window_attempts", "window_hits", "tool_errors", "recovery_attempts")},
                by_turn={k: dict(sorted(v.items())) for k, v in hist.items()},
                all=summarize(rows),
                with_masked_forward=summarize([r for r in rows if r[0]["masked_forwards"]]),
                without_masked_forward=summarize([r for r in rows if not r[0]["masked_forwards"]]))


def main():
    os.umask(0o077)
    masks, seals, registration = sealed()
    report = dict(registration_sha256=registration, sealed_groups=len(seals), questions_per_group=N,
                  definitions={
                      "loop_turns_inferred": "One per mask_act request or forced search_close, including K=0. "
                          "Zero-removal kernel calls have no dedicated event.",
                      "replaced": "At least one mask_archive removed an observation from working history.",
                      "masked_forward": "At least one mask_act or non-restored mask_close used masked history. "
                          "Excludes ledger fallback and missing-answer recovery. No claim of token attention.",
                      "by_turn": "One-based controller turn, not search count. Multiple actions may share a turn.",
                      "blank": "Empty stripped prediction. A non-empty answer lacking Exact Answer is separate. "
                          "Neither measure uses judge flags.",
                      "window_hits": "Successful read_window events including automatic and manual reads.",
                      "cost": "All model requests including recovery. Tokens are ipt plus opt. Latency is per "
                          "question in seconds. Subgroups are descriptive only, not causal contrasts.",
                      "trace_sha256": "Computed at aggregation. Only prediction files have a completion seal."},
                  groups={tag: aggregate(cfg, seals[tag]) for tag, cfg in sorted(masks.items())})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=OUT.parent, delete=False) as tmp:
        json.dump(report, tmp, indent=2, allow_nan=False)
        tmp.write("\n")
    Path(tmp.name).replace(OUT)
    print(f"{len(masks)} masking groups, {N} questions each. Saved {OUT}")


if __name__ == "__main__":
    main()
