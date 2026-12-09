from __future__ import annotations

import json
from typing import Any, AsyncIterator, Dict, List, Optional

import httpx

from . import config


class OllamaError(RuntimeError):
    """Raised when the Ollama API reports an error."""


class OllamaClient:
    def __init__(self, base_url: str = config.DEFAULT_BASE_URL) -> None:
        self.base_url = base_url.rstrip("/")
        # No read timeout: a cold model load or a long prompt eval sends nothing
        # for minutes. Connecting still fails fast.
        self._http = httpx.AsyncClient(
            base_url=self.base_url, timeout=httpx.Timeout(None, connect=5.0)
        )

    async def aclose(self) -> None:
        await self._http.aclose()

    async def _call(self, method: str, path: str, **kwargs: Any) -> Dict[str, Any]:
        resp = await self._http.request(method, path, timeout=10.0, **kwargs)
        if resp.is_error:
            raise OllamaError(f"Ollama returned HTTP {resp.status_code}: {resp.text}")
        return resp.json()

    async def list_models(self) -> List[str]:
        data = await self._call("GET", "/api/tags")
        return [m["name"] for m in data.get("models", [])]

    async def capabilities(self, model: str) -> List[str]:
        data = await self._call("POST", "/api/show", json={"model": model})
        return list(data.get("capabilities", []))

    async def loaded(self) -> Dict[str, int]:
        """Loaded models and the context size each was loaded with."""
        data = await self._call("GET", "/api/ps")
        return {m["name"]: int(m.get("context_length", 0)) for m in data.get("models", [])}

    async def unload(self, model: str) -> None:
        resp = await self._http.post(
            "/api/generate", json={"model": model, "keep_alive": 0}, timeout=10.0
        )
        # 404: the model is gone, which is the state we wanted.
        if resp.is_error and resp.status_code != 404:
            raise OllamaError(f"Ollama returned HTTP {resp.status_code}: {resp.text}")

    async def chat(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        *,
        think: Optional[bool],
        tools: Optional[List[Dict[str, Any]]],
        num_predict: int,
    ) -> AsyncIterator[Dict[str, Any]]:
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "keep_alive": config.KEEP_ALIVE,
            "options": {"num_ctx": config.NUM_CTX, "num_predict": num_predict},
        }
        if think is not None:
            payload["think"] = think
        if tools:
            payload["tools"] = tools

        async with self._http.stream("POST", "/api/chat", json=payload) as resp:
            if resp.is_error:
                body = (await resp.aread()).decode(errors="replace")
                raise OllamaError(f"Ollama returned HTTP {resp.status_code}: {body}")
            async for line in resp.aiter_lines():
                if not line:
                    continue
                data = json.loads(line)
                # Failures mid-generation (e.g. out of memory) arrive as an
                # error object inside the 200 stream.
                if "error" in data:
                    raise OllamaError(str(data["error"]))
                yield data

    async def speech(self, text: str) -> bytes:
        resp = await self._http.post(
            "/v1/audio/speech",
            json={"model": config.SPEECH_MODEL, "input": text, "response_format": "pcm"},
            timeout=60.0,
        )
        if resp.is_error:
            raise OllamaError(f"Ollama returned HTTP {resp.status_code}: {resp.text}")
        return resp.content
