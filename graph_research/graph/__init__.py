"""Same-backbone search policies for BrowseComp-Plus. No global mutable state."""
from .common import Run
from .baselines import qwen
from .graph import graph

METHODS = ("qwen", "qwen_think", "solo", "fusion", "dag", "memory", "fixed")


async def solve(method, item, ctx):
    if method not in METHODS and method != "sdk":
        raise ValueError(f"unsupported search method: {method!r}")
    run = Run({"qid": item["qid"], "question": item["question"]}, ctx)
    if method == "sdk":
        from .sdk import sdk
        return await sdk(run, method)
    if method in ("qwen", "qwen_think", "solo"):
        return await qwen(run, method)
    return await graph(run, method)
