"""Run the pinned BrowseComp-Plus scorer with a local Qwen3-32B vLLM server.

Source https://github.com/texttron/BrowseComp-Plus/tree/046949032b0328319cc9a02663a759ec601d9402
Upstream copyright (c) 2025 texttron, MIT. See LICENSE.score.texttron.
The official Python program, prompts and gold stay under private/gr2.

python -m v2bench.score_bcp --check
python -m v2bench.score_bcp run_a run_b --retrieval-only
python -m v2bench.score_bcp run_a run_b --port 18932 --parallel 8
python -m v2bench.score_bcp run_a run_b --cache-only

Use a dedicated vLLM instance with the official weights and chat template,
BF16, and no reasoning parser. The server alias does not verify the weights.
Keep the same --variant only when the server revision and configuration match.
Repeated identical judge requests share one stochastic draw. Judge token counts
describe logical work and new samples in this invocation, excluding HTTP retries.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "private/gr2"
SCRIPT = PRIVATE / "upstream/scripts_evaluation/evaluate_run.py"
GOLD = PRIVATE / "bcp/gold.jsonl"
QREL = PRIVATE / "upstream/topics-qrels/qrel_evidence.txt"
HASHES = {
    SCRIPT: "1a21233937c377ab6323c98ff9af67742756a57fbacab4ebf9bc30852eae530a",
    GOLD: "44b80cc9fcd9dd5a44aa09292c2165364b0c0e9df26c9cd6c11846165a0916b7",
    QREL: "a6f594975be57339de9e4e9f67f13c044f647feda77c0b84c45a1581e3041bd1",
}


def dump(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()


def save(path, obj, *, immutable=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        f.write(dump(obj) + b"\n")
    try:
        if immutable:
            try:
                os.link(temp, path)
            except FileExistsError:
                pass  # Another evaluator already committed its first sample.
        else:
            os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def read(path):
    return json.loads(path.read_bytes())


def official():
    for path, sha in HASHES.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Unexpected upstream or data revision: {path.name}")
    spec = importlib.util.spec_from_file_location("bcp_official", SCRIPT)
    scorer = importlib.util.module_from_spec(spec)
    # Import the original main() unchanged. Expose only the two vLLM interfaces it uses.
    shim = SimpleNamespace(LLM=None, SamplingParams=lambda **kw: kw)
    with patch.dict(sys.modules, {"vllm": shim}), patch.object(sys, "path", list(sys.path)):
        spec.loader.exec_module(scorer)
    gold = scorer.load_ground_truth(GOLD)
    qrels = scorer.load_qrel_data(QREL)
    if len(gold) != 830 or set(gold) != set(qrels) or not all(qrels.values()):
        raise ValueError("Expected all 830 official questions and evidence qrels")
    return scorer, qrels


def inventory(folder, qrels):
    """Validate inputs without dropping failures or relying on filename order."""
    hashes = {}
    for path in sorted(folder.glob("*.json")):
        data = path.read_bytes()
        row = json.loads(data)
        qid = str(row["query_id"])
        if qid not in qrels or qid in hashes:
            raise ValueError(f"Unknown or duplicate query in {folder}")
        if not isinstance(row["result"], list) or not isinstance(row["status"], str):
            raise ValueError(f"Invalid response schema in {folder}")
        docids = row["retrieved_docids"]
        if not isinstance(docids, list) or not all(isinstance(d, str) for d in docids):
            raise ValueError("retrieved_docids must be a list of string document IDs")
        hashes[qid] = (path.name, hashlib.sha256(data).hexdigest())
    if set(hashes) != set(qrels):
        raise ValueError(f"{folder}: {len(hashes)}/{len(qrels)}. No subset scoring.")
    return hashlib.sha256(dump(hashes)).hexdigest()


class LocalOnly(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class Judge:
    def __init__(self, args):
        self.args = args
        self.url = f"http://127.0.0.1:{args.port}/v1/chat/completions"
        self.cache = PRIVATE / "judge_cache" / args.variant
        self.counts = Counter()

    def request(self, payload):
        req = Request(self.url, data=dump(payload), headers={"Content-Type": "application/json"})
        client = build_opener(ProxyHandler({}), LocalOnly())
        for attempt in range(3):
            try:
                with client.open(req, timeout=self.args.timeout) as resp:
                    return json.load(resp)
            except HTTPError as exc:
                if exc.code not in (429, 502, 503, 504) or attempt == 2:
                    raise RuntimeError(f"Judge HTTP {exc.code}") from None
            except (URLError, TimeoutError, ConnectionError):
                if attempt == 2:
                    raise RuntimeError("Local judge transport unavailable") from None
            time.sleep(2 ** attempt)

    def one(self, payload):
        key = hashlib.sha256(dump([HASHES[SCRIPT], self.args.variant, payload])).hexdigest()
        path = self.cache / key[:2] / (key + ".json")
        hit = path.is_file()
        if not hit:
            if self.args.cache_only:
                raise RuntimeError("Missing judge cache entry")
            raw = self.request(payload)
            if not isinstance(raw["choices"][0]["message"]["content"], str):
                raise RuntimeError("Invalid judge response type")
            save(path, {"key": key, "raw": raw}, immutable=True)
        record = read(path)
        if record["key"] != key:
            raise RuntimeError("Judge cache identity mismatch")
        raw = record["raw"]
        return raw["choices"][0]["message"]["content"], hit, raw.get("usage") or {}

    def chat(self, messages_list, sampling_params, chat_template_kwargs):
        payloads = [dict(model=self.args.model, messages=m, **sampling_params,
                         chat_template_kwargs=chat_template_kwargs) for m in messages_list]
        outputs = []
        try:
            with ThreadPoolExecutor(max_workers=self.args.parallel) as workers:
                for text, hit, usage in workers.map(self.one, payloads):
                    self.counts["cache_hits" if hit else "new_samples"] += 1
                    for k in ("prompt_tokens", "completion_tokens"):
                        self.counts["logical_" + k] += usage.get(k, 0)
                        if not hit:
                            self.counts["new_" + k] += usage.get(k, 0)
                    outputs.append(SimpleNamespace(outputs=[SimpleNamespace(text=text)]))
        except Exception as exc:
            # Upstream continues after ordinary batch exceptions. A partial denominator
            # is invalid here, so abort without writing any new aggregate.
            msg = str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__
            raise SystemExit(f"Judge interrupted ({msg}). Resume with the same arguments.") from None
        return outputs


def summarize(out, folder, qrels):
    summary = read(out / "evaluation_summary.json")
    rows = summary.pop("per_query_metrics")
    if len(rows) != len(qrels) or {str(r["query_id"]) for r in rows} != set(qrels):
        raise ValueError("Official scorer did not evaluate every query")
    scores = {}
    for path in folder.glob("*.json"):
        row = read(out / (path.stem + "_eval.json"))
        qid = str(row["query_id"])
        judge = row["judge_result"]
        citation = row["citations"] or {}
        metrics = citation.get("metrics") or {}
        scores[qid] = dict(
            correct=bool(judge.get("correct")), judged=row["judge_response"] is not None,
            parse_error=bool(judge.get("parse_error")), recall=row["retrieval"]["recall"],
            citations=len(citation.get("cited_docids", [])),
            citation_precision=metrics.get("precision", 0), citation_recall=metrics.get("recall", 0),
        )
    if set(scores) != set(qrels) or any(
        scores[str(r["query_id"])]["correct"] != r["correct"] for r in rows
    ):
        raise ValueError("Missing or inconsistent official per-query results")
    save(out / "scores.json", scores)
    return {
        "n": len(rows), "correct": sum(r["correct"] for r in rows),
        "accuracy_pct": summary["Accuracy (%)"], "retrieval_recall_pct": summary["Recall (%)"],
        "calibration_error_pct": summary["Calibration Error (%)"],
        "avg_tool_stats": summary["avg_tool_stats"],
        "unjudged_incomplete_or_empty": sum(not r["judged"] for r in scores.values()),
        "judge_parse_errors": sum(r["judged"] and r["parse_error"] for r in scores.values()),
        **citation_summary(scores),
    }


def citation_summary(scores):
    # Official CLI reports mean precision and recall conditional on at least one citation.
    cited = [r for r in scores.values() if r["citations"]]
    n = len(cited)
    return {
        "cited_responses": n, "citation_coverage_pct": round(n / len(scores) * 100, 2),
        "citations_per_cited_response": round(sum(r["citations"] for r in cited) / (n or 1), 2),
        "citation_precision_cited_pct": round(sum(r["citation_precision"] for r in cited) / (n or 1) * 100, 2),
        "citation_recall_cited_pct": round(sum(r["citation_recall"] for r in cited) / (n or 1) * 100, 2),
    }


def retrieval_only(folder, scorer, qrels):
    """Compute deterministic metrics alone, never manufacture an answer score."""
    scores = {}
    for path in folder.glob("*.json"):
        row = read(path)
        qid = str(row["query_id"])
        positives = qrels[qid]
        last = row["result"][-1] if row["result"] else {}
        response = last["output"] if row["status"] == "completed" and last.get("type") == "output_text" else ""
        ids = scorer.extract_citations_from_response(response) if response else []
        metrics = scorer.compute_citation_metrics(ids, positives)
        scores[qid] = {
            "recall": len(set(row["retrieved_docids"]).intersection(positives)) / len(positives),
            "citations": len(ids), "citation_precision": metrics["precision"],
            "citation_recall": metrics["recall"],
        }
    return {
        "n": len(scores), "accuracy_pct": None,
        "retrieval_recall_pct": round(float(scorer.np.mean([r["recall"] for r in scores.values()])) * 100, 2),
        **citation_summary(scores),
    }


def evaluate(args, name, scorer, qrels):
    folder = ROOT / "runs/gr2" / name / "answers"
    digest = inventory(folder, qrels)
    print(f"{name}: verified {len(qrels)} files, sha256={digest}", flush=True)
    if args.check:
        return
    if args.retrieval_only:
        report = dict(run=name, input_sha256=digest, scorer_sha256=HASHES[SCRIPT],
                      mode="retrieval_only", **retrieval_only(folder, scorer, qrels))
        if digest != inventory(folder, qrels):
            raise ValueError("Input changed during evaluation")
        save(ROOT / "reports/gr2/bcp/retrieval_only" / name / "retrieval.json", report)
        print(json.dumps(report), flush=True)
        return
    dest = PRIVATE / "evals" / args.variant
    out = scorer.mirror_directory_structure(folder, dest)
    judge = Judge(args)
    argv = [str(SCRIPT), "--input_dir", str(folder), "--eval_dir", str(dest),
            "--ground_truth", str(GOLD), "--qrel_evidence", str(QREL), "--model", args.model,
            "--batch_size", str(args.batch_size), "--force"]
    with patch.object(scorer, "LLM", lambda **kwargs: judge), patch.object(sys, "argv", argv):
        scorer.main()
    if digest != inventory(folder, qrels):
        raise ValueError("Input changed during evaluation")
    metrics = summarize(out, folder, qrels)
    report = dict(run=name, input_sha256=digest, scorer_sha256=HASHES[SCRIPT],
                  judge_model=args.model, variant=args.variant, judge_usage=dict(judge.counts), **metrics)
    save(ROOT / "reports/gr2/bcp" / args.variant / name / "summary.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", help="Names directly under runs/gr2")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="Offline file and split checks only")
    modes.add_argument("--retrieval-only", action="store_true", help="Retrieval and citations only, no HTTP")
    modes.add_argument("--cache-only", action="store_true", help="Replay cached first samples, no HTTP")
    parser.add_argument("--model", default="Qwen/Qwen3-32B", help="Served model alias")
    parser.add_argument("--variant", default="qwen3-32b-bf16", help="Use a distinct tag for each judge revision")
    parser.add_argument("--port", type=int, default=18932)
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    if not args.runs and not args.check:
        parser.error("Provide at least one run")
    if min(args.parallel, args.batch_size, args.timeout) < 1 or not 1 <= args.port <= 65535:
        parser.error("Invalid concurrency, batch size, timeout or port")
    for name in [args.variant, *args.runs]:
        if not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*", name):
            parser.error("Provide a run name or variant without path components")
    scorer, qrels = official()
    print(f"Verified official script, gold and evidence qrels for {len(qrels)} queries", flush=True)
    for name in args.runs:
        evaluate(args, name, scorer, qrels)


if __name__ == "__main__":
    main()
