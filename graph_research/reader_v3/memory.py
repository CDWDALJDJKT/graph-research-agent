"""Per-question evidence addresses. Only complete, previously displayed slices qualify."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re

from graph_research.anchors.inputs import bm25, digest, ordering, terms


@dataclass(frozen=True)
class Span:
    block: int
    start: int
    version: str
    text: str
    sentence: int | None = None
    title: str = ""

    def address(self, lo=0, hi=None):
        return dict(block=self.block, sentence=self.sentence, version=self.version,
                    start=self.start + lo, end=self.start + (len(self.text) if hi is None else hi))

    def label(self):
        if self.sentence is not None:
            return f"[{self.block}:{self.sentence}] {self.title}"
        return f"[Source {self.block}, offset {self.start}]"


class Visible:
    """Pass every request through unchanged. Record in-memory views for this question only."""
    def __init__(self, ctx):
        self.base = ctx
        self.views = []
        self.lead = None
        self.start = len(ctx.events)

    def __getattr__(self, name):
        return getattr(self.base, name)

    async def ask(self, role, prompt, *args, **kwargs):
        raw = await self.base.ask(role, prompt, *args, **kwargs)
        last = self.events[-1]
        if last["kind"] == "llm":
            if not last["cut"]:
                self.views.append(prompt)
            if role == "lead" and last["reason"] == "stop" and not last.get("unclosed"):
                self.lead = raw
        return raw

    def shown(self, text):
        return bool(text) and any(text in view for view in self.views)

    def spans(self, first, proposed):
        """Locate source rows by original sentence ID or original chunk and character range."""
        if self.item.get("docs"):
            refs = {tuple(p) for result in (first, proposed) for p in result.get("sp", ())}
            for i, (title, sentences) in enumerate(self.item["docs"]):
                for j, raw in enumerate(sentences):
                    if (title, j) not in refs:
                        continue
                    text = raw.strip()
                    if text and self.shown(f"[{i}:{j}] {text}"):
                        yield Span(i, len(raw) - len(raw.lstrip()), digest(raw), text, j, title)
            return

        sources = {tuple(loc) for e in self.events[self.start:] if e["kind"] == "node"
                   for loc in e.get("sources", ())}
        chunks = dict(zip(self.indices, self.chunks))
        versions = {}
        for block, start, end in sorted(sources):
            raw = chunks[block]
            if not (0 <= start < end <= len(raw)) or not self.shown(raw[start:end]):
                continue
            if block not in versions:
                versions[block] = digest(raw)
            # Keep the original offsets even when an input window has to be split.
            for lo in range(start, end, 520):
                yield Span(block, lo, versions[block], raw[lo:min(lo + 520, end)])


def priority(spans, question, proposals):
    """Alternate two candidate-conditioned rankings without revealing the drafts."""
    rows = [Counter(terms(s.text)) for s in spans]
    queries = sorted(set(proposals)) or [""]
    rankings = [ordering(bm25(rows, question + " " + q)) for q in queries]
    indices = dict.fromkeys(i for rank in zip(*rankings) for i in rank)
    return [spans[i] for i in indices]


def locate(raw, shown):
    """Validate one literal quote in one displayed slice, allowing whitespace changes."""
    line = re.search(r"(?im)^[ \t*]*Quote[ *]*:[ \t]*(.+)$", raw)
    if not line:
        return None
    words = line[1].strip().strip('"“”').split()
    if not 3 <= len(words) <= 18:
        return None
    pattern = re.compile(r"\s+".join(map(re.escape, words)))
    for span in shown:
        match = pattern.search(span.text)
        if match:
            return span.address(*match.span())
    return None
