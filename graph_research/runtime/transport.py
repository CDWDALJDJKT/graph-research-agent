"""Standalone, separately fingerprinted tool protocol for Qwen 3.5 and Qwen-Agent.

Some normal-stop completions contain a complete terminal tool call without a
</think> delimiter. Only hand the tool envelope to the SDK. Ignore everything
before the first complete trailing tool block. Never expose or grade a missing
final answer, recover a length stop, or synthesize a tool argument.
"""
import json,re,sys,os,asyncio
from pathlib import Path
from . import run
from .runtime import Search, tool_message
from graph_research.graph.baselines import tool_request
from graph_research.graph.common import Run
from graph_research.graph.sdk import sdk
import graph_research.graph as v2search

BLOCK=re.compile(r"<tool_call>(?:(?!</?tool_call>).)*?</tool_call>",re.S)
def envelope(raw, use_sdk):
    text=raw.removesuffix('<|im_end|>').removesuffix('<|endoftext|>').strip()
    chunks=list(BLOCK.finditer(text))
    if not chunks or text[chunks[-1].end():].strip():return ''
    idx=len(chunks)-1
    while idx and not text[chunks[idx-1].end():chunks[idx].start()].strip():
        idx-=1
    chosen=text[chunks[idx].start():]
    for m in chunks[idx:]:
        if use_sdk:
            try:
                obj=json.loads(m.group()[len('<tool_call>'):-len('</tool_call>')])
                if not isinstance(obj,dict) or obj.get('name')!='search-server-search':return ''
                args=obj['arguments']
                if isinstance(args,str):args=json.loads(args)
                if not isinstance(args,dict) or not isinstance(args.get('query'),str) or not args['query'].strip():return ''
            except (KeyError,ValueError,TypeError):return ''
        elif len(list(tool_request(tool_message(m.group()))))!=1:return ''
    return chosen

class QwenTransport(Search):
    _role=None
    _suffix=''
    async def _post(self,port,endpoint,payload):
        response=await super()._post(port,endpoint,payload)
        if self._role and endpoint=='v1/completions':
            ch=response['choices'][0]
            if ch['finish_reason']=='stop' and '</think>' not in ch['text']:
                self._suffix=envelope(ch['text'],self._role=='sdk_act')
        return response

    async def ask(self,role,messages,cap=256,*,tools=None,thinking=False,temperature=0.,top_p=1.,schema=None):
        if self.args.method=='sdkplain':thinking=False
        self._role=role if thinking and role in ('sdk_act','qwen_think_act') else None
        self._suffix=''
        try:
            reply=await super().ask(role,messages,cap,tools=tools,thinking=thinking,
                                    temperature=temperature,top_p=top_p,schema=schema)
            if self._suffix and not reply.get('content') and not reply.get('tool_calls'):
                assert self.events[-1]['kind']=='llm' and self.events[-1]['reason']=='stop'
                self.events[-1]['complete_terminal_tool']=True
                self.events[-1]['tool_envelope']=self._suffix
                return tool_message(self._suffix) if tools else dict(role='assistant',content=self._suffix)
            return reply
        finally:
            self._role=None
            self._suffix=''

original_fingerprint=run.fingerprint
original_solver=v2search.solve
def fingerprint(args):
    assert args.method in ('sdk','qwen_think','sdkplain') and args.split in run.SEARCH
    paths=original_fingerprint(args)
    paths['v2lab/transport.py']=run.sha(Path(__file__))
    return paths
base_ingredients=run.ingredients
def ingredients(args):
    files=base_ingredients(args)
    if args.method=='sdkplain':
        p=run.BASE/'qwen_agent-0.0.27-py3-none-any.whl'
        files[str(p.relative_to(run.ROOT.parent))]=run.sha(p)
    return files
async def solve(method,item,ctx):
    if method=='sdkplain':
        ctx.events.append(dict(kind='sdk_mode',thinking=False))
        return await sdk(Run(item,ctx),'sdk')
    return await original_solver(method,item,ctx)

def main():
    # Process-local dispatch. Other frozen generators use the original modules.
    run.Search=QwenTransport
    run.fingerprint=fingerprint
    run.ingredients=ingredients
    v2search.solve=solve
    from .batch import freeze_files,run_batch
    mode,name,*files=sys.argv[1:]
    if mode=='freeze':freeze_files([Path(f) for f in files],name)
    elif mode=='run':
        for f in files:run_batch(Path(f),name)
    else:raise ValueError(mode)
if __name__=='__main__':
    os.umask(0o077)
    main()
