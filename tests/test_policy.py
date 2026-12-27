"""Offline protocol tests. No real questions, model, grader, network or GPU."""
from __future__ import annotations

import copy
import json
import sys
import types
import unittest
from unittest.mock import patch

from graph_research.runtime.runtime import tool_message
from graph_research.graph.common import Run
from graph_research.masking import KERNEL, load_kernel, run


def retained_ids(turns, keep, errors):
    """Independent specification of the visibility rule for well-formed test calls."""
    eligible = [set(ids) - errors for ids in turns if set(ids) - errors]
    visible = eligible[-keep:] if keep else eligible
    return errors.union(*visible)


@unittest.skipUnless(KERNEL.exists(), "Requires external i-DeepSearch kernel (set IDEEPSEARCH_KERNEL)")
class KernelTest(unittest.TestCase):
    def test_window_counts_successful_turns(self):
        turns = [["a", "b"], ["c"], ["d", "e"], ["f"], ["g"], ["h"], ["i"]]
        errors = {"c", "d"}
        for keep in (0, 2, 5):
            history = []
            for i, group in enumerate(turns):
                calls = [dict(id=k, function={"name": "browser.search", "arguments": {"query": k}})
                         for k in group]
                history.append(dict(role="assistant", tool_calls=calls, content="plan"))
                history.extend(dict(role="tool", tool_call_id=k, content=k) for k in group)
                load_kernel()(history, i + 1, keep, errors)
                retained = {m["tool_call_id"] for m in history if m["role"] == "tool"
                            and m["content"] == m["tool_call_id"]}
                seen = set().union(*turns[:i + 1])
                self.assertEqual(retained, retained_ids(turns[:i + 1], keep, errors & seen))
                self.assertTrue(all(m["content"] == "plan" for m in history if m["role"] == "assistant"))
                self.assertEqual(load_kernel()(history, i + 1, keep, errors), 0)


def search(value):
    return (f"<tool_call><function=browser.search><parameter=query>{value}</parameter>"
            "</function></tool_call>")


def read(docid):
    return "<tool_call>" + json.dumps({"name": "browser.open",
        "arguments": {"docid": docid, "focus": "term"}}) + "</tool_call>"


JSON_FINAL = '{"evidence":"source [1]","answer":"entry","confidence":70}'
TEXT_FINAL = "Explanation: source [1]\nExact Answer: entry\nConfidence: 70%"


class Context:
    def __init__(self, replies, limit=6):
        self.window, self.left_in, self.left_out = 32768, 65536, 6144
        self.left_search = limit
        self.replies = iter(replies)
        self.calls, self.events = [], []

    def count(self, messages, tools=None):
        return 1 + len(json.dumps([messages, tools])) // 3

    async def search(self, query, k):
        assert k == 5 and self.left_search > 0
        self.left_search -= 1
        return [dict(docid=query, text="preview " + query)]

    async def ask(self, role, messages, cap, tools=None, **kwargs):
        raw, reason = next(self.replies)
        size = self.count(messages, tools)
        assert size <= self.left_in and size + cap <= self.window
        assert 0 < cap <= self.left_out
        self.left_in -= size
        self.left_out -= self.count(raw)
        self.calls.append((role, copy.deepcopy(messages)))
        self.events.append(dict(kind="llm", output=raw, reason=reason, role=role, unclosed=False))
        return tool_message(raw)


class Windows(Run):
    remaining_windows = 0

    async def retrieve(self, query):
        self.remaining_windows = 2
        return await super().retrieve(query)

    async def open_window(self, docid, focus):
        assert docid in self.docs and focus and self.remaining_windows > 0
        self.remaining_windows -= 1
        self.docs[docid] += " window"
        return dict(docid=docid, start=3, end=4, snippet="window")


ITEM = {"qid": "protocol", "question": "context routing check"}


@unittest.skipUnless(KERNEL.exists(), "Requires external i-DeepSearch kernel (set IDEEPSEARCH_KERNEL)")
class PolicyTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        if sys.platform == "win32":
            # The Linux-only v2lab.run launcher is imported by claims.py.
            # Its file locking is never called by these schema tests.
            self.enterContext(patch.dict(sys.modules, {"fcntl": types.ModuleType("fcntl")}))

    async def test_six_search_terminal_and_off_switch(self):
        for keep, archived in [(0, 0), (5, 1), (2, 4)]:
            steps = [(search(str(i)), "stop") for i in range(1, 7)]
            ctx = Context(steps + [(JSON_FINAL, "stop")])
            result = await run(Run(ITEM, ctx), keep=keep)
            self.assertEqual(result["pred"], TEXT_FINAL)
            self.assertEqual(result["details"]["mask"]["archived"], archived)
            self.assertEqual(result["details"]["mask"]["forwards_after_mask"], archived)
            self.assertEqual(result["retrieved_docids"], list("123456"))
            self.assertEqual(ctx.calls[-1][0], "mask_close")
            self.assertEqual(ctx.left_search, 0)

    async def test_readback_and_no_unseen_document(self):
        steps = [search("1"), read("99"), read("1"), search("2"), read("1"), read("2")]
        ctx = Context([(s, "stop") for s in steps] + [(JSON_FINAL, "stop")], limit=2)
        result = await run(Windows(ITEM, ctx), readback=True, keep=2)
        stats = result["details"]["mask"]
        self.assertEqual((stats["reads"], stats["tool_errors"]), (3, 1))
        self.assertEqual(result["retrieved_docids"], ["1", "2"])
        self.assertEqual(result["pred"], TEXT_FINAL)
        self.assertEqual(ctx.events[-1]["kind"], "search_final")

    async def test_length_recovery_once(self):
        ctx = Context([(search("1"), "stop"), (JSON_FINAL, "length"), (JSON_FINAL, "stop")], limit=1)
        result = await run(Run(ITEM, ctx))
        self.assertEqual(result["pred"], TEXT_FINAL)
        self.assertEqual([x[0] for x in ctx.calls], ["mask_act", "mask_close", "finalize_incomplete"])
        self.assertEqual(sum(e["kind"] == "search_final" for e in ctx.events), 1)

    async def test_no_recovery_on_completed_answer(self):
        ctx = Context([(search("1"), "stop"), (TEXT_FINAL, "stop")])
        result = await run(Run(ITEM, ctx))
        self.assertEqual(result["pred"], TEXT_FINAL)
        self.assertEqual(len(ctx.calls), 2)

    async def test_fallback_respects_window(self):
        ctx = Context([(search("1"), "stop"), (JSON_FINAL, "stop")], limit=1)
        ctx.window = 1600
        result = await run(Run(ITEM, ctx))
        self.assertEqual(result["pred"], TEXT_FINAL)
        self.assertTrue(any(e["kind"] == "reserved_close" and e["restored"] for e in ctx.events))


if __name__ == "__main__":
    unittest.main()
