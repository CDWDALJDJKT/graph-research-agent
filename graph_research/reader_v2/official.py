"""Budgeted ports of the LongBench authors' direct and two-pass CoT predictors.

Source https://github.com/THUDM/LongBench/tree/2e00731f8d0bff23dc4325161044d0ed8af94c1e
MIT, THU-KEG & Zhipu AI. See LICENSE.longbench. The .jinja files retain
upstream placeholder syntax for exact substitution and run snapshotting.
lb1 templates are the decoded English QA strings from LongBench/config/dataset2prompt.json.
lb2 templates are byte-for-byte copies of prompts/{0shot,0shot_cot,0shot_cot_ans}.txt.

Adaptations relative to LongBench/pred.py and pred.py:
* Use the experiment's Qwen tokenizer, chat template, special-token filtering,
  stop rules and local vLLM Reader. No retrieval, hidden thinking or answer repair.
* The Reader drops middle tokens AFTER chat framing and before generation, with
  both the per-call context window and cumulative in/out limits enforced. Official
  predictors truncate the prompt before framing using model-specific limits.
* V1 greedy decoding is expressed as temperature 0. V2 retains temperature 0.1
  with Reader's top_k=20 and fixed sequence seeds. CoT reserves the second
  call's input and output. An empty generation stays in the denominator.
* Return the whole Reader response to the existing independent scoring process.
"""
from functools import lru_cache
from pathlib import Path

REVISION = "2e00731f8d0bff23dc4325161044d0ed8af94c1e"
METHODS = ("v2official", "v2officialcot")

# LongBench/config/dataset2maxlen.json. The three multihop prompts are identical.
V1 = {
    "narrativeqa": ("lb1_narrativeqa", 128),
    "qasper": ("lb1_qasper", 128),
    "multifieldqa_en": ("lb1_multifieldqa_en", 64),
    "hotpotqa": ("lb1_multihop", 32),
    "2wikimqa": ("lb1_multihop", 32),
    "musique": ("lb1_multihop", 32),
}


@lru_cache(None)
def template(name):
    return Path(__file__).with_name(name + ".jinja").read_text(encoding="utf8")


def multiple_choice(item, name, rationale=None):
    prompt = template(name)
    # The second CoT template deliberately omits the document.
    if "$DOC$" in prompt:
        prompt = prompt.replace("$DOC$", item["context"].strip())
    prompt = prompt.replace("$Q$", item["question"].strip())
    for label, choice in zip("ABCD", item["choices"], strict=True):
        prompt = prompt.replace("$C_" + label + "$", choice.strip())
    if rationale is not None:
        prompt = prompt.replace("$COT$", rationale.strip())
    return prompt


async def two_pass(item, ctx, details):
    # The Reader is query-local. Withhold only a slice of remaining input during
    # this sequential call, then release it without refunding any consumed tokens.
    answer_cap = 128
    empty = multiple_choice(item, "lb2_0shot_cot_ans", "")
    overhead = ctx.count([{"role": "user", "content": empty}])
    # Allow for token boundaries around the generated text after detokenization.
    first_cap = min(1024, ctx.left_out - answer_cap, ctx.left_in - overhead - 16 - 80)
    if first_cap < 1 or ctx.window < answer_cap + 80:
        raise ValueError("LongBench CoT needs room for two calls")
    reserve = min(ctx.window - answer_cap, overhead + first_cap + 16)
    details.update(reserved_input=reserve, draft_cap=first_cap)
    prompt = multiple_choice(item, "lb2_0shot_cot")
    ctx.left_in -= reserve
    try:
        rationale = await ctx.ask("lb2_cot", prompt, first_cap, temperature=0.1)
    finally:
        ctx.left_in += reserve
    if not rationale.strip():
        details["empty_draft"] = True
        return ""
    final = multiple_choice(item, "lb2_0shot_cot_ans", rationale)
    return await ctx.ask("lb2_cot_answer", final, answer_cap, temperature=0.1)


async def solve(method, item, ctx):
    if method not in METHODS:
        raise ValueError("unknown LongBench method " + str(method))
    cot = method == "v2officialcot"
    details = dict(upstream=REVISION, cot=cot, budgeted=True)
    if item.get("choices"):
        details["variant"] = "lb2"
        if cot:
            output = await two_pass(item, ctx, details)
        else:
            prompt = multiple_choice(item, "lb2_0shot")
            output = await ctx.ask("lb2_direct", prompt, 128, temperature=0.1)
        return dict(pred=output.strip(), details=details)
    if cot or item.get("task") not in V1:
        raise ValueError("expected a LongBench v2 choice item or a supported v1 QA task")
    details["variant"] = "lb1"
    name, cap = V1[item["task"]]
    prompt = template(name).format(context=item["context"], input=item["question"])
    output = await ctx.ask("lb1_direct", prompt, cap, temperature=0.)
    return dict(pred=output, details=details)
