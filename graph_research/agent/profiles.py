"""Release choices. Experimental manifests and historical scores remain unchanged."""

SEARCH = {
    'rules': 'recover_auto_graph_legacy',
    'learned': 'recover_auto_graph_gain',
    'quality-cost': 'recover_auto_graph_raser',
}
DEFAULT_SEARCH = 'rules'


async def read_document(item, ctx, *, check_choice=False):
    """Retain the original reader on open answers. Choice checks are opt-in."""
    if check_choice and item.get('choices'):
        from graph_research.reader_v3 import solve
        return await solve('gr3read',item,ctx)
    from graph_research.reader_v2 import solve
    return await solve('v2full',item,ctx)
