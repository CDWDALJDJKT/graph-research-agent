"""Read only the numbered articles supplied in the current item."""
from graph_research.anchors.evidence import Links, alias, contains, norm, reasoned, subjects
from graph_research.anchors.inputs import resolve_refs, terms


def quoted_terms(x, refs):
    docs = dict(x["docs"])
    return set(terms(" ".join(docs[t][i] for t, i in refs)))


def risk(x, links, p):
    ids = subjects(x, p["sp"])
    why = []
    if len(ids) != 2 or not p["pred"]:
        why.append("missing")
    elif links.paths and tuple(ids) != links.paths[0]:
        why.append("alternative")
    value = norm(p["pred"])
    if value not in ("yes", "no") and not any(
        contains(links.texts[i], value) or contains(links.names[i], value) for i in ids
    ):
        why.append("ungrounded")
    return why


async def refine(ctx, x, result, parents):
    """Rebuild the minimum proof from the two source articles, blind to old citations."""
    sp = result["sp"]
    blocks = subjects(x, sp)
    if len(blocks) != 2 or not result["pred"]:
        return result
    documents = dict(x["docs"])
    required = set(terms(x["question"] + " " + result["pred"]))
    covered = quoted_terms(x, sp)
    missing = required - covered
    answer = norm(result["pred"])
    new_entity = answer not in ("", "yes", "no") and not any(
        contains(norm(documents[t][j]), answer) for t, j in sp)
    candidates = set()
    existing = set(map(tuple, sp))
    for i in blocks:
        title, sentences = x["docs"][i]
        for j, sentence in enumerate(sentences):
            # A single generic word such as "writer" is too weak to license another citation.
            matches = missing.intersection(terms(sentence))
            if (title, j) not in existing and (len(matches) >= 2 or
                    (matches and new_entity and contains(norm(sentence), answer))):
                candidates.add((title, j))
    # Short proofs with no uncovered lexical anchors need no extra inference.
    if not candidates and len(sp) <= 2:
        return result
    space = min(ctx.left_in, ctx.window - 96) - ctx.count(ctx.question + result["pred"]) - 256
    if space < 256 or ctx.left_out < 48:
        return result
    materials = ctx.passage_text(blocks, min(space, 5300))
    prompt = (
        f"{materials}\n\nQuestion: {ctx.question}\nAnswer: {result['pred']}\n"
        "Select the minimum complete proof of this answer using exact printed article:sentence IDs. "
        "Include both articles. Include the fact that identifies each requested subject, every bridge "
        "relation and its final attribute. A title alone is not evidence. If a pronoun hides the subject, "
        "also include its antecedent. Exclude tangential biography, repetitions and unrelated facts. "
        "Return only comma-separated IDs on one line. Copy the exact numeric pairs from the evidence."
    )
    raw = await ctx.ask("verify_proof", prompt, 78)
    refs = resolve_refs(x["docs"], raw)
    if subjects(x, refs) != blocks or len(refs) > 6:
        refs = []
    additions = [p for p in refs if p not in sp and tuple(p) in candidates]
    if len(additions) > 2:
        additions = []
    # Drop an unconfirmed extra sentence only when grouped citations already
    # cover its question/answer anchors and keep a premise for this subject.
    new = sp + additions
    if refs and len(sp) > 2:
        for t, j in sp:
            if [t, j] in refs or j == 0 or not any(s == t and n != j for s, n in new):
                continue
            other = [v for v in new if v != [t, j]]
            if (quoted_terms(x, new) - quoted_terms(x, other)) & required:
                continue
            if any(s != t and contains(norm(documents[t][j]), alias(s)) for s, _ in new):
                continue
            if not set(terms(documents[t][j])).intersection(required):
                new = other
    ctx.events.append(dict(kind="node", node=max(parents)+1, phase="proof", parents=parents,
                           blocks=blocks, independent_refs=refs, before=sp, refs=new))
    return dict(result, sp=new)


async def solve_numbered(x, ctx, gap, verify):
    links = Links(ctx)
    initial = await reasoned(ctx, ctx.passage_text(ctx.order, 7100), "lead")
    why = risk(x, links, initial)
    initial_ids = subjects(x, initial["sp"])
    ctx.events.append(dict(kind="node", node=0, parents=[], blocks=list(ctx.order),
                           claims=initial_ids, refs=initial["sp"], risks=why))
    final = initial
    parents = [0]
    if (gap or verify) and why and ctx.left_in >= 1500 and ctx.left_out >= 240:
        # No proposal text in the next reader. Only the unclosed article path
        # and a representative of every unexplored semantic cluster are used.
        order = links.frontier(initial) if gap else list(ctx.order)
        if gap and getattr(ctx, "vec", None) is not None:
            from baselines.external import cluster
            for group in cluster(ctx.vec, min(4, len(ctx.chunks))):
                if group and not set(group).intersection(order):
                    order.append(int(group[0]))
        other = await reasoned(ctx, ctx.passage_text(order, min(6400 if gap else 7100, ctx.left_in - 500)),
            "expand" if gap else "verify",
            "Trace the exact link between the two subjects. Check namesakes, comparison direction and dates.")
        ids = subjects(x, other["sp"])
        ctx.events.append(dict(kind="node", node=1, parents=[0] if gap else [], blocks=order,
                               claims=ids, refs=other["sp"], risks=risk(x, links, other)))
        parents = [0, 1]
        valid = len(ids) == 2 and bool(other["pred"])
        if valid:
            agree = norm(initial["pred"]) == norm(other["pred"])
            if "missing" in why or ("ungrounded" in why and "ungrounded" not in risk(x, links, other)):
                final = other
            elif agree and not risk(x, links, other):
                final = other
            if verify and (not agree or ids != initial_ids) and ctx.left_out >= 180 and ctx.left_in >= 1200:
                if gap:
                    order = list(dict.fromkeys(initial_ids + ids + order))
                hint = ("Resolve a disagreement by reconstructing both premises from the articles. "
                        "Choose exactly the two articles that prove the answer. Check entity identity and relation direction.")
                verdict = await reasoned(ctx, ctx.passage_text(order, min(6200, ctx.left_in - 500)), "resolve", hint)
                if len(subjects(x, verdict["sp"])) == 2 and verdict["pred"]:
                    if not agree or norm(verdict["pred"]) == norm(initial["pred"]):
                        final = verdict
                ctx.events.append(dict(kind="node", node=2, parents=parents, blocks=order, refs=verdict["sp"]))
                parents = [2]
    if verify:
        final = await refine(ctx, x, final, parents)
    final["details"] = dict(risks=why, changed=norm(initial["pred"]) != norm(final["pred"]),
                            nodes=sum(e.get("kind") == "node" for e in ctx.events))
    return final
