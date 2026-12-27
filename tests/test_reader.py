"""Offline protocol checks. No benchmark text, answer keys or model services."""
from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from graph_research.anchors.inputs import chunks_for, instruction, question
from graph_research.reader_v2 import solve as v2
from graph_research.reader_v3 import solve
from graph_research.reader_v3.memory import Span, locate


TEXT = "one traceable piece of evidence"
MC = dict(task="choice", question="Which entry?", choices=["one", "two", "three", "four"],
          context=TEXT)
FREE = dict(task="musique", question="Which entry?", context=TEXT)
NUMBERED = dict(task="hotpot", question="Which entry?", docs=[
    ["First", [TEXT]], ["Second", ["two traceable pieces of evidence"]]])
A = "The correct answer is (A)"
B = "The correct answer is (B)"


class Context:
    def __init__(self, item, replies, input_limit=32000):
        self.item = item
        self.replies = iter(replies)
        self.question, self.format = question(item), instruction(item)
        self.window, self.left_in, self.left_out = 32768, input_limit, 1536
        self.chunks = chunks_for(item) if item.get("docs") else [item["context"]]
        self.indices = list(range(len(self.chunks)))
        self.order, self.events, self.vec = self.indices, [], None

    @staticmethod
    def count(text):
        return 1 + len(json.dumps(text)) // 3

    async def ask(self, role, prompt, cap):
        msg = next(self.replies)
        size = self.count([dict(role="user", content=prompt)])
        assert size <= self.left_in and size + cap <= self.window
        self.left_in -= size
        self.left_out -= self.count(msg)
        self.events.append(dict(kind="llm", role=role, output=msg, cut=0, reason="stop"))
        return msg


async def proposal(method, item, ctx):
    """Controlled V2 proposal for adoption checks; captures the actual shown prompt."""
    assert method == "v2full"
    await ctx.ask("lead", "\n".join(ctx.chunks), 120)
    ctx.events.append(dict(kind="node", node=0, sources=[(0, 0, len(TEXT))]))
    raw = await ctx.ask("resolve", "proposed", 120)
    from graph_research.anchors.evidence import reasoned_answer
    return reasoned_answer(item, raw)


class Check(unittest.IsolatedAsyncioTestCase):
    def test_position_and_cross_span(self):
        parts = [Span(8, 20, "v1", TEXT), Span(8, 20 + len(TEXT), "v1", "more text here")]
        pos = locate("Quote: traceable piece of evidence\n" + B, parts)
        self.assertEqual((pos["block"], pos["start"], pos["end"]), (8, 24, 20 + len(TEXT)))
        self.assertIsNone(locate("Quote: piece of evidence more\n" + B, parts))

    async def test_unmodified_first_read(self):
        a, b = Context(MC, [A]), Context(MC, [A])
        orig = await v2("v2full", MC, a)
        new = await solve("gr3read", MC, b)
        self.assertEqual(orig["pred"], new["pred"])
        self.assertEqual(a.left_in, b.left_in)
        self.assertEqual(a.left_out, b.left_out)

    @patch("graph_research.reader_v3.baseline", proposal)
    async def test_conflicts(self):
        for review, expected in [(f"Quote: {TEXT}\n{B}", B), (f"Quote: {TEXT}\n{A}", A),
                                 (f"Quote: invented source here\n{B}", A), (B, A)]:
            ctx = Context(MC, [A, B, review])
            out = await solve("gr3read", MC, ctx)
            self.assertEqual(out["pred"], expected)
            self.assertEqual(out["details"]["source_check"], True)

    @patch("graph_research.reader_v3.baseline", proposal)
    async def test_format_and_budget(self):
        restored = await solve("gr3read", MC, Context(MC, [A, "answer B"]))
        self.assertEqual(restored["pred"], A)
        recovered = await solve("gr3read", MC, Context(MC, ["A", "B", "full reply\n" + B]))
        self.assertEqual(recovered["pred"], "full reply\n" + B)
        tight = await solve("gr3read", MC, Context(MC, [A, B], input_limit=300))
        self.assertEqual(tight["pred"], A)
        self.assertEqual(tight["details"]["gate"], "budget")

    @patch("graph_research.reader_v3.baseline", proposal)
    async def test_hot_and_free(self):
        refs = "\nSources: 0:0, 1:0"
        old, new = "Answer: one", "Answer: two"
        review = f"Quote: {TEXT}\n{new}"
        hot = await solve("gr3read", NUMBERED, Context(NUMBERED, [old + refs, new + refs, review]))
        self.assertEqual(hot["pred"], "two")
        self.assertEqual(hot["sp"], [["First", 0], ["Second", 0]])
        free = await solve("gr3read", FREE, Context(FREE, [old, new, review]))
        self.assertEqual(free["pred"], "two")


if __name__ == "__main__":
    unittest.main()
