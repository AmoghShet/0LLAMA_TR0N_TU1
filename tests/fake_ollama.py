"""A scripted stand-in for Ollama's HTTP API.

Chat behaviour: if `script` has entries, each /api/chat call serves the next one (a list of
chunks). Otherwise keywords in the last user message pick a canned stream: SLOW, FAST, MIDERR,
EMPTY, or the default ANSWER.
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List

ANSWER = ["Use ", "arr[i] ", "then ", "[/code] ", "and ", "[bold]x", "[/] ", "done."]
REASONING = ["Weighing ", "the [options] ", "now."]


def done_chunk(prompt_tokens: int = 100, eval_tokens: int = 8, reason: str = "stop") -> Dict[str, Any]:
    return {
        "message": {"role": "assistant", "content": ""}, "done": True, "done_reason": reason,
        "prompt_eval_count": prompt_tokens, "prompt_eval_cached_count": 0,
        "eval_count": eval_tokens, "eval_duration": eval_tokens * 40_000_000,
    }


def text_reply(text: str, **kwargs: Any) -> List[Dict[str, Any]]:
    return [{"message": {"role": "assistant", "content": text}}, done_chunk(**kwargs)]


def tool_reply(*calls: Dict[str, Any], text: str = "", **kwargs: Any) -> List[Dict[str, Any]]:
    tool_calls = [
        {"id": f"call_{i}", "function": {"index": i, "name": c["name"], "arguments": c["args"]}}
        for i, c in enumerate(calls)
    ]
    return [{"message": {"role": "assistant", "content": text, "tool_calls": tool_calls}},
            done_chunk(**kwargs)]


class FakeOllama:
    def __init__(self) -> None:
        self.models = ["qwen3.5:4b", "ibm/granite4:3b-h", "mystery:2b", "ghost:1b"]
        self.capabilities = {"mystery:2b": ["completion", "tools", "thinking"]}
        self.loaded: Dict[str, int] = {}
        self.requests: List[Dict[str, Any]] = []
        self.unloads: List[str] = []
        self.script: List[List[Dict[str, Any]]] = []
        self.spoken: List[str] = []
        self.broken_show = ""
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def _json(self, code: int, obj: Any) -> None:
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/api/tags":
                    self._json(200, {"models": [{"name": m} for m in fake.models]})
                elif self.path == "/api/ps":
                    self._json(200, {"models": [{"name": n, "context_length": c}
                                                for n, c in fake.loaded.items()]})
                else:
                    self._json(404, {"error": "not found"})

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/api/show":
                    if body["model"] == fake.broken_show:
                        return self._json(500, {"error": "cannot read manifest"})
                    caps = fake.capabilities.get(body["model"], ["completion"])
                    self._json(200, {"capabilities": caps})
                elif self.path == "/api/generate":
                    fake.unloads.append(body["model"])
                    fake.loaded.pop(body["model"], None)
                    self._json(200, {"done": True, "done_reason": "unload"})
                elif self.path == "/api/chat":
                    self._chat(body)
                elif self.path == "/v1/audio/speech":
                    fake.spoken.append(body["input"])
                    samples = b"".join(int(8000 * ((i % 100) / 50 - 1)).to_bytes(2, "little", signed=True)
                                       for i in range(2400))
                    self.send_response(200)
                    self.send_header("Content-Type", "audio/pcm")
                    self.send_header("Content-Length", str(len(samples)))
                    self.end_headers()
                    self.wfile.write(samples)
                else:
                    self._json(404, {"error": "not found"})

            def _chat(self, req: Dict[str, Any]) -> None:
                fake.requests.append(req)
                if req["model"] == "ghost:1b":
                    return self._json(404, {"error": "model 'ghost:1b' not found"})
                # Keywords come from what the user typed, not from harness notes.
                last = next((m["content"] for m in reversed(req["messages"])
                             if m["role"] == "user"
                             and not m["content"].startswith("[ARES SYSTEM]")), "")
                delay = 0.15 if "SLOW" in last else 0.0 if "FAST" in last else 0.02
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()

                def emit(chunk: Dict[str, Any], pause: float = delay) -> None:
                    self.wfile.write((json.dumps(chunk) + "\n").encode())
                    self.wfile.flush()
                    time.sleep(pause)

                try:
                    if "STALL" in last:
                        time.sleep(1.5)
                    if fake.script:
                        for chunk in fake.script.pop(0):
                            emit(chunk)
                        return
                    if req.get("think"):
                        for piece in REASONING:
                            emit({"message": {"role": "assistant", "content": "", "thinking": piece}})
                    if "EMPTY" in last:
                        return emit(done_chunk(eval_tokens=0))
                    tokens = [f"w{i} " for i in range(200)] if "FAST" in last else ANSWER
                    for n, token in enumerate(tokens):
                        if "MIDERR" in last and n == 3:
                            return emit({"error": "model requires more system memory (5.1 GiB) "
                                                  "than is available (2.0 GiB)"})
                        emit({"message": {"role": "assistant", "content": token}})
                    emit(done_chunk(eval_tokens=len(tokens)))
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
