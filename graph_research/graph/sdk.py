"""BrowseComp-Plus Qwen client, using qwen-agent 0.0.27's own agent loop.

Assistant.run -> FnCallAgent -> BaseFnCallModel (Nous prompt and parser)
-> local text transport -> ctx.ask. The only registered BaseTool forwards
search-server-search to Run.retrieve -> ctx.search. There is no second tool
template, tool parser, answer prompt, reranker or retry policy here.

Differences from texttron's client: the local backbone, shared resource caps,
nonstreaming transport, JSON results instead of MCP transport and an isolated
SDK process. The SDK never receives an evaluator, task ID or reference answer.
"""
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
from weakref import WeakKeyDictionary


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "private/gr2"
VERSION = "0.0.27"
TOOL = "search-server-search"


def _worker():
    """Use the library unmodified. No provider clients or remote MCP servers."""
    def local_only(event, args):
        if event in {"socket.connect", "socket.bind", "socket.getaddrinfo",
                     "subprocess.Popen", "os.system"}:
            raise PermissionError("offline SDK worker")
        if event == "open" and isinstance(args[0], (str, bytes)):
            name = os.path.basename(os.fsdecode(args[0]))
            if name == ".env" or name.startswith(".env."):
                raise PermissionError("no credentials in SDK worker")

    sys.addaudithook(local_only)
    pipe = sys.stdout
    sys.stdout = sys.stderr
    import qwen_agent
    from qwen_agent.agents import Assistant
    from qwen_agent.llm.function_calling import BaseFnCallModel
    from qwen_agent.llm.schema import Message
    from qwen_agent.log import logger
    from qwen_agent.tools import BaseTool

    if qwen_agent.__version__ != VERSION:
        raise RuntimeError("Expected qwen-agent " + VERSION)
    logger.disabled = True

    class StopRun(Exception):
        pass

    def send(**data):
        print(json.dumps(data, ensure_ascii=False), file=pipe, flush=True)

    def call(**data):
        send(**data)
        reply = json.loads(sys.stdin.readline())
        if "stop" in reply:
            raise StopRun(reply["stop"])
        return reply["value"]

    class LocalChat(BaseFnCallModel):
        def _postprocess_messages(self, messages, fncall_mode, generate_cfg):
            try:
                return super()._postprocess_messages(messages, fncall_mode, generate_cfg)
            except (KeyError, ValueError, TypeError, IndexError) as exc:
                # In 0.0.27 valid JSON with a missing "arguments" or "name"
                # raises inside Nous. Count that item as failed, never repair it.
                if fncall_mode and any("<tool_call>" in str(m.content) for m in messages):
                    raise StopRun("sdk_parse_error:" + type(exc).__name__) from None
                raise

        def _chat_no_stream(self, messages, generate_cfg):
            # BaseFnCallModel has already formatted system tools and tool results.
            text = call(op="ask", messages=[m.model_dump() for m in messages])
            return [Message(role="assistant", content=text)]

        def _chat_stream(self, messages, delta_stream, generate_cfg):
            yield self._chat_no_stream(messages, generate_cfg)

    class Search(BaseTool):
        name = TOOL
        parameters = {"type": "object", "properties": {"query": {"type": "string"}},
                      "required": ["query"]}

        def call(self, params, **kwargs):
            try:
                args = json.loads(params) if isinstance(params, str) else params
                q = args.get("query") if isinstance(args, dict) else None
            except ValueError:
                q = None
            if not isinstance(q, str) or not q.strip():
                return "Invalid search parameter: expected a nonempty query string."
            return call(op="search", query=q)

    for line in sys.stdin:
        req = json.loads(line)
        Search.description = req["description"]
        llm = LocalChat({"model": req["model"], "model_type": "local",
                         "generate_cfg": {"max_tokens": 10000, "temperature": .7, "top_p": .8,
                                          "extra_body": {"chat_template_kwargs": {"enable_thinking": True}}}})
        agent = Assistant(llm=llm, function_list=[Search()])
        response = []
        try:
            for response in agent.run(messages=req["messages"]):
                pass
        except StopRun as stop:
            send(op="end", status=str(stop), answer="")
            continue
        last = response[-1] if response else {}
        text = last.get("content") if last.get("role") == "assistant" and not last.get("function_call") else ""
        send(op="end", status="answer" if text else "incomplete", answer=text or "")


def _launch():
    # The distribution eagerly imports providers such as web_search. Do not
    # inherit the caller's credentials, home directory or general PYTHONPATH.
    env = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "WINDIR") if k in os.environ}
    env.update(PYTHONPATH=os.pathsep.join(map(str, (BASE / "sdklib", BASE / "sdk", ROOT))),
               PYTHONUTF8="1", PYTHONNOUSERSITE="1", PYTHON_DOTENV_DISABLED="1",
               HOME=str(BASE), USERPROFILE=str(BASE), QWEN_AGENT_DEFAULT_WORKSPACE=str(BASE / "tmp"))
    return subprocess.Popen([sys.executable, "-B", "-u", str(Path(__file__).resolve()), "--worker"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, cwd=BASE)


def _exchange(proc, payload):
    proc.stdin.write(json.dumps(payload, ensure_ascii=False).encode() + b"\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("Qwen-Agent worker exited unexpectedly")
    return json.loads(line)


def _close(proc):
    try:
        proc.stdin.close()
        proc.wait(timeout=3)
    except (BrokenPipeError, subprocess.TimeoutExpired):
        proc.kill()
        proc.wait()
    finally:
        proc.stdout.close()


# One subprocess per running v2lab worker task, reused across its questions.
# Only the Python imports persist. Every question gets a fresh Assistant.
_workers = {}
_limits = WeakKeyDictionary()


async def _acquire():
    task = asyncio.current_task()
    if task not in _workers:
        loop = asyncio.get_running_loop()
        slots = _limits.setdefault(loop, asyncio.Semaphore(24))
        await slots.acquire()
        try:
            _workers[task] = _launch()
        except BaseException:
            slots.release()
            raise

        def release(t):
            try:
                _close(_workers.pop(t))
            finally:
                slots.release()
        task.add_done_callback(release)
    return _workers[task]


async def sdk(run, method):
    from . import upstream
    if method != "sdk":
        raise ValueError(method)
    ctx = run.ctx
    proc = await _acquire()
    data = dict(messages=upstream.build_messages(
        run.question, query_template="QUERY_TEMPLATE_NO_GET_DOCUMENT"),
        model=ctx.model, description=upstream.search_description(None, 5))
    denied = 0
    ctx.events.append(dict(kind="sdk_start", version=VERSION, tool=TOOL, parser="nous"))
    while True:
        msg = await asyncio.to_thread(_exchange, proc, data)
        if msg["op"] == "ask":
            messages = msg["messages"]
            n = ctx.count(messages)
            cap = min(10000, ctx.left_out, ctx.window - n - 16)
            if cap < 1 or n + 16 > ctx.left_in:
                data = {"stop": "budget"}
                continue
            reply = await ctx.ask("sdk_act", messages, cap=cap, tools=None, thinking=True,
                                  temperature=.7, top_p=.8)
            text = (reply.get("content") or "").strip()
            if ctx.events[-1].get("reason") == "length" or not text:
                data = {"stop": "truncated_or_empty"}
            else:
                data = {"value": text}
        elif msg["op"] == "search":
            if ctx.left_search <= 0:
                denied += 1
                data = {"value": "Search budget exhausted."}
            else:
                hits = await run.retrieve(msg["query"])
                data = {"value": json.dumps(hits, ensure_ascii=False)}
        elif msg["op"] == "end":
            ctx.events.append(dict(kind="sdk_end", status=msg["status"], denied=denied))
            return run.finish(msg["answer"].strip())
        else:
            raise RuntimeError("Unexpected Qwen-Agent worker response")


if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    _worker()
