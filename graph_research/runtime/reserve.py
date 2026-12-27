"""Externally implemented Qwen-Agent and native tool controls with a finalization reserve.

Let the agent terminate normally when possible. Before running out of resources,
deny the next action and, within the original ceilings, make one non-thinking
read of the sources. No verification, answer comparison or retries. Uses the same
terminal JSON schema as the graph trials and the same original evidence ledger.
Report separately from the raw SDK and unstructured native tool baselines.
"""
from graph_research.graph.baselines import qwen
from graph_research.graph.common import Run,ANSWER,pack,text_of
from graph_research.graph.sdk import sdk
from . import claims,transport

METHODS=('bounded_sdk','bounded_qwen')
class Context:
    def __init__(self,ctx):
        self.inner=ctx
        self.reserved=min(14800,ctx.left_in//3)
        self.final_invoked=False
    def __getattr__(self,name):
        return getattr(self.inner,name)
    @property
    def left_in(self):
        return max(0,self.inner.left_in-self.reserved) if self.inner.left_search else 0
    @property
    def left_out(self):
        return max(0,self.inner.left_out-900)
    async def ask(self,role,messages,cap=256,**kwargs):
        if role=='qwen_close':
            # The wrapper buys only one close request; the native fallback below
            # the same cap must not be paid for or sampled a second time.
            return await self.close()
        return await self.inner.ask(role,messages,cap,**kwargs)
    async def close(self):
        assert not self.final_invoked
        self.final_invoked=True
        base=self.inner
        base.events.append(dict(kind='reserved_close',evidence=len(self.run.docs),remaining=base.left_in))
        prompt=pack(base,'Question: '+self.question,self.run.rows(self.run.ordered()),
                    'Search has ended. Give one answer using the most relevant snippets.\n'+ANSWER,
                    min(base.left_in-128,base.window-1050))
        return await base.ask("synthesize",prompt,cap=900)
class Bound(transport.QwenTransport,claims.ClaimBudget):
    """Intercept thinking tool envelopes via transport, and JSON finals via ClaimBudget."""
    async def ask(self,role,messages,cap=256,**kwargs):
        if role=='synthesize':return await claims.ClaimBudget.ask(self,role,messages,cap,**kwargs)
        return await transport.QwenTransport.ask(self,role,messages,cap,**kwargs)

class Ledger(Run):
    def finish(self,answer):
        # Suppress the intermediate empty result from the resource limiter.
        return answer

async def solve(method,item,ctx):
    proxy=Context(ctx)
    record=proxy.run=Ledger(item,proxy)
    native=method=='bounded_qwen'
    answer=await qwen(record,'qwen') if native else await sdk(record,'sdk')
    # Only an exhausted SDK action loop can trigger the reserved final turn.
    # A completed answer is never re-sampled. Never recover a partial terminal.
    if not answer and not proxy.final_invoked:
        last=next((e for e in reversed(ctx.events) if e['kind']=='sdk_end'),{})
        if native or last.get('status')=='budget':
            answer=text_of(await proxy.close())
    return Run.finish(record,answer)
