"""Budgeted, single-context Qwen loop with the original i-DeepSearch mask.

No live URLs or direct corpus access. Only the caller's retrieval ledger may
expose evidence. GraphResearch's structured close and recovery happen in the
same per-question input, output and search budgets as the tool loop.
"""
from __future__ import annotations

import json
import re

from graph_research.graph.common import ANSWER, pack, text_of
from .upstream import COMMIT, load_kernel


def _tool(name, description, *fields):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": {f: {"type": "string"} for f in fields},
                       "required": list(fields), "additionalProperties": False}}}


SEARCH = _tool("browser.search", "Search the collection and display the top five snippets.", "query")
OPEN = _tool("browser.open", "Read a focused passage in a previously retrieved docid. "
             "Supply keywords or the short phrase to locate as focus.", "docid", "focus")


def _request(reply):
    """Normalize Qwen function calls, including JSON tool blocks from the alternate template."""
    calls = reply.get("tool_calls") or []
    if not calls:
        for block in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text_of(reply), re.S):
            try:
                calls.append({"function": json.loads(block)})
            except ValueError:
                continue
    for call in calls:
        fn = call.get("function") if isinstance(call, dict) else None
        if not isinstance(fn, dict):
            continue
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                continue
        if not isinstance(args, dict):
            continue
        name = fn.get("name")
        if name in ("browser.search", "search"):
            q = args.get("query")
            if isinstance(q, str) and q.strip():
                yield "browser.search", {"query": q.strip()}
        elif name in ("browser.open", "open", "browser.find", "find"):
            key = args.get("docid", args.get("id"))
            focus = args.get("focus", args.get("pattern"))
            if type(key) in (str, int) and isinstance(focus, str) and focus.strip():
                yield "browser.open", {"docid": str(key).strip(), "focus": focus.strip()}


async def _observe(record, name, args, readback):
    """Calls within one turn see the same ledger, in the order generated."""
    if name == "browser.search":
        if record.ctx.left_search <= 0:
            return None, "search limit reached"
        return await record.retrieve(args["query"]), ""
    if not readback or record.remaining_windows <= 0:
        return None, "no reading windows available"
    if args["docid"] not in record.docs:
        return None, "supply a retrieved docid"
    passage = await record.open_window(args["docid"], args["focus"])
    if not passage:
        return None, "no matching passage"
    if str(passage["docid"]) != args["docid"]:
        raise ValueError("window ledger returned unexpected document")
    return {k: passage[k] for k in ("docid", "snippet", "start", "end")}, ""


async def _terminal(record, messages=None):
    """Use the shared JSON schema and never repair or rerank an emitted answer."""
    from graph_research.runtime import claims

    ctx = record.ctx
    if messages is None:
        role = "finalize_incomplete"
        tail = "Identify the target in the original sources. Answer briefly.\n" + claims.SPEC
        room = min(ctx.left_in - 96, ctx.window - 1060, 14600)
        prompt = None
    else:
        role = "mask_close"
        tail = "Search has ended. Give one answer using the most relevant snippets.\n" + claims.SPEC
        room = min(ctx.left_in - 128, ctx.window - 1050)
        prompt = [*messages, {"role": "user", "content": tail}]
        if ctx.count(prompt) > room:
            prompt = None
        ctx.events.append(dict(kind="reserved_close", evidence=len(record.docs),
                               remaining=ctx.left_in, restored=prompt is None))
    using_history = prompt is not None
    if not using_history:
        prompt = pack(ctx, "Question: " + record.question, record.rows(record.ordered()), tail, room)
    if ctx.left_out < 1 or ctx.count(prompt) > min(ctx.left_in, ctx.window - 900):
        return "", False
    reply = await ctx.ask(role, prompt, cap=min(900, ctx.left_out), schema=claims.FORM,
                          temperature=.25, top_p=.8)
    event = ctx.events[-1]
    final = ""
    if event["kind"] == "llm" and event["reason"] == "stop" and not event.get("unclosed"):
        final = claims.canonical(text_of(reply))
        event.update(structured_terminal=True, emitted=final)
    return final, using_history


async def run(record, *, readback=False, keep=5):
    """Run one public question. keep=0 disables masking in the identical control loop."""
    if type(keep) is not int or keep not in (0, 2, 5):
        raise ValueError("expected a pre-registered retention window of 0, 2, or 5")
    archive = load_kernel()
    ctx = record.ctx
    search_cap = ctx.left_search
    reserve = min(14800, ctx.left_in // 3)
    max_steps = search_cap * (3 if readback else 1)
    system = (f"Answer the research question by interleaving reasoning and tool calls. "
              f"You have up to {search_cap} searches. Use the provided collection. ")
    if readback:
        system += ("Every search grants two focused reads of retrieved documents. Use them before "
                   "the next search, which replaces unused reads. ")
    system += "Unless the final turn requests a JSON object, follow this response format.\n" + ANSWER
    history = [{"role": "system", "content": system}, {"role": "user", "content": record.question}]
    errors = set()
    masked = used = reads = actions = 0
    answer = ""
    close = ""
    ctx.events.append(dict(kind="mask_config", commit=COMMIT, keep=keep, readback=readback))
    for turn in range(1, max_steps + 2):
        # The source function modifies only the working tool observations.
        # Search records, retrieval IDs and exposed document windows stay intact.
        count = archive(history, turn, keep, errors)
        if count:
            masked += count
            ctx.events.append(dict(kind="mask_archive", turn=turn, removed=count))
        tools = [SEARCH] if ctx.left_search else []
        if readback and record.remaining_windows > 0:
            tools.append(OPEN)
        if not close and (not tools or turn > max_steps):
            close = "action_limit"
        if not close:
            # Same two reserves as v2lab.reserve.Context + v2search.baselines.qwen.
            remaining = ctx.left_in - reserve
            tail = min(6400, max(800, remaining // 4))
            size = ctx.count(history, tools=tools)
            cap = min(10000, ctx.left_out - 900 - 400, ctx.window - size - 16)
            if cap < 96 or size + tail + 16 > remaining:
                close = "context_budget"
        if close:
            ctx.events.append(dict(kind="search_close", method="mask", trigger=close))
            answer, consumed = await _terminal(record, history)
            used += int(consumed and masked > 0)
            break
        used += int(masked > 0)
        reply = await ctx.ask("mask_act", history, cap=cap, tools=tools,
                              thinking=False, temperature=.7, top_p=.8)
        message = text_of(reply)
        requests = list(_request(reply))[:max_steps - actions]
        if not requests:
            if message and "<tool_call>" not in message and not reply.get("tool_calls"):
                answer = message
                break
            close = "invalid_or_unclosed"
            continue
        calls, results = [], []
        for name, args in requests:
            actions += 1
            tid = f"mask_{turn}_{actions}"
            calls.append(dict(type="function", id=tid, function=dict(name=name, arguments=args)))
            data, error = await _observe(record, name, args, readback)
            if error:
                errors.add(tid)
                content = f"Error executing {name}: {error}"
            else:
                reads += int(name == "browser.open")
                content = json.dumps(data, ensure_ascii=False)
            results.append(dict(role="tool", name=name, tool_call_id=tid, content=content))
        history.append(dict(role="assistant", content=message.split("<tool_call>")[0].strip(),
                            tool_calls=calls))
        history.extend(results)
        if actions >= max_steps:
            close = "action_limit"
    stats = dict(keep=keep, readback=readback, archived=masked, forwards_after_mask=used,
                 attempts=actions, tool_errors=len(errors), reads=reads)
    ctx.events.append(dict(kind="mask_summary", **stats))
    result = record.finish(answer)
    if not result["pred"] and record.searches and ctx.left_in >= 1500 and ctx.left_out >= 360:
        if ctx.events[-1]["kind"] != "search_final":
            raise ValueError("unexpected stop before recovery")
        ctx.events[-1]["kind"] = "no_submittable_draft"
        ctx.events.append(dict(kind="recovery", remaining_in=ctx.left_in, remaining_out=ctx.left_out))
        final, _ = await _terminal(record)
        result = record.finish(final)
    result.setdefault("details", {})["mask"] = stats
    return result
