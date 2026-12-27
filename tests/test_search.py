"""Protocol checks only. No external services, task examples or gold labels."""
import asyncio
import json
import unittest

from graph_research.graph import METHODS, solve, upstream
from graph_research.graph.baselines import tool_request
from graph_research.graph.graph import Step


EXAMPLE = dict(qid="t", question="Which color matches the band from the blue album?")
FINAL = "Explanation: source [31]\nExact Answer: green\nConfidence: 70%"


class Context:
    def __init__(self, searches=3):
        self.window = 8192
        self.left_in = 32000
        self.left_out = 1536
        self.left_search = searches
        self.events = []
        self.records = []
        self.queries = []

    def count(self, messages, tools=None):
        return len(json.dumps([messages, tools])) // 3 + 1

    async def search(self, query, k=5):
        assert k == 5 and self.left_search > 0
        self.left_search -= 1
        self.queries.append(query)
        return [{"docid": str(30 + len(self.queries)), "text": "green singer album sample", "score": 1.}]

    async def ask(self, role, messages, cap=256, *, tools=None, **kwargs):
        assert 0 < cap <= self.left_out
        assert self.count(messages, tools=tools) + cap <= self.window
        self.records.append((role, list(messages), tools, kwargs))
        self.left_in -= self.count(messages, tools=tools)
        if role.endswith("_act") and not self.queries:
            res = {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "search", "arguments": '{"query":"band album"}'}}]}
        else:
            text = {
                "plan_queries": "blue album\nband musician\nvinyl song",
                "read_results": ("Quote: [31] green singer album\nCandidate: green\n"
                                 "Gap: unclear date\nNext: singer album sample"),
                "independent_read": FINAL.replace("green", "blue"),
            }.get(role, FINAL)
            res = {"role": "assistant", "content": text}
        self.left_out -= len(json.dumps(res)) // 4
        return res


class SearchTest(unittest.IsolatedAsyncioTestCase):
    async def test_methods(self):
        for method in METHODS:
            with self.subTest(method=method):
                ctx = Context()
                res = await solve(method, EXAMPLE, ctx)
                self.assertEqual(res["status"], "completed")
                self.assertEqual(res["pred"], FINAL)
                self.assertEqual(res["result"][-1], {"type": "output_text", "output": FINAL})
                self.assertEqual(res["tool_call_counts"]["search"], len(ctx.queries))
                self.assertEqual(len(res["retrieved_docids"]), len(ctx.queries))
                self.assertGreater(ctx.left_in, 0)
                self.assertGreater(ctx.left_out, 0)
                roles = [r[0] for r in ctx.records]
                if method.startswith("qwen"):
                    self.assertEqual(ctx.records[0][1], upstream.build_messages(
                        EXAMPLE["question"], query_template="QUERY_TEMPLATE_NO_GET_DOCUMENT"))
                    self.assertEqual(ctx.records[0][3]["thinking"], method == "qwen_think")
                    self.assertEqual(ctx.records[1][1][-1]["role"], "tool")
                    self.assertIn("snippet", ctx.records[1][1][-1]["content"])
                if method in ("fusion", "dag", "memory", "fixed"):
                    self.assertEqual(len(ctx.queries), 3)
                    nodes = [e for e in ctx.events if e["kind"] == "search_node"]
                    self.assertTrue(all(i < n["node"] for n in nodes for i in n["parents"]))
                    self.assertEqual(bool(nodes[-1]["parents"]), method in ("fusion", "dag"))
                    self.assertEqual("resolve_conflict" in roles, method in ("fusion", "memory"))
                    if "independent_read" in roles:
                        self.assertNotIn(FINAL, str(ctx.records[roles.index("independent_read")][1]))

    async def test_exhausted_search_budget(self):
        for method in METHODS:
            with self.subTest(method=method):
                ctx = Context(searches=1)
                await solve(method, EXAMPLE, ctx)
                self.assertEqual(len(ctx.queries), 1)
                self.assertEqual(ctx.left_search, 0)

    def test_reject_false_quote(self):
        step = Step.read(0, None, "example", {"31": "green singer album sample"},
                         "Quote: [31] blue singer album\nQuote: [99] green singer album\n"
                         "Candidate: red\nNext: none", "band")
        self.assertFalse(step.quotes)
        self.assertFalse(step.sources)
        self.assertEqual(step.next_query, "")

    def test_tool_formats(self):
        for body in ('{"name":"search","arguments":{"query":"rock band"}}',
                     "<function=search><parameter=query>rock band</parameter></function>"):
            msg = {"content": f"<tool_call>{body}</tool_call>"}
            self.assertEqual(list(tool_request(msg)), ["rock band"])
        self.assertEqual(list(tool_request({"content": "<tool_call>incomplete"})), [])


if __name__ == "__main__":
    unittest.main()
