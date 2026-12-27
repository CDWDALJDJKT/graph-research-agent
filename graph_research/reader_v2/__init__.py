"""GraphResearch V2: conditional evidence expansion x isolated verification."""
from __future__ import annotations

METHODS = ("v2full", "v2nogap", "v2noverify", "v2fixed")


async def solve(method, item, ctx):
    if method in ("v2official", "v2officialcot"):
        from .official import solve as reference
        return await reference(method, item, ctx)
    if method not in METHODS:
        raise ValueError(method)
    gap = method in ("v2full", "v2noverify")
    verify = method in ("v2full", "v2nogap")
    if item.get("docs"):
        from .sentence import solve_numbered as run
    else:
        from .text import solve_long as run
    result = await run(item, ctx, gap, verify)
    result.setdefault("details", {}).update(gap=gap, verify=verify)
    return result
