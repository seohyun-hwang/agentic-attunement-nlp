"""Minimal async client for a local Ollama server."""
from __future__ import annotations

import base64
from typing import Any

import httpx


class LLMError(RuntimeError):
    """The local model could not answer; the message is safe to show to the user."""

    def __init__(self, message: str, status: int = 502):
        super().__init__(message)
        self.status = status


KEEP_ALIVE = "30m"  # keep models in memory between requests so replies stay fast


class Ollama:
    def __init__(self, base_url: str, client: httpx.AsyncClient | None = None):
        self.base_url = base_url.rstrip("/")
        self.client = client or httpx.AsyncClient()
        self._capabilities: dict[str, list[str]] = {}

    async def close(self) -> None:
        await self.client.aclose()

    async def _request(self, method: str, path: str, timeout: float, **kwargs: Any) -> Any:
        try:
            response = await self.client.request(method, self.base_url + path, timeout=timeout, **kwargs)
        except httpx.TimeoutException:
            raise LLMError("The local model took too long. Try again.", 504) from None
        except httpx.HTTPError:
            raise LLMError(
                "Couldn’t reach Ollama at " + self.base_url + ". Start it with `ollama serve`.", 503
            ) from None
        if response.status_code == 404:
            raise LLMError("That model isn’t installed in Ollama. Run `ollama pull <model>`.", 503)
        if response.status_code >= 400:
            raise LLMError("Ollama returned HTTP " + str(response.status_code) + ".", 502)
        try:
            return response.json()
        except ValueError:
            raise LLMError("Ollama returned a response that wasn’t JSON.", 502) from None

    async def models(self) -> list[str]:
        payload = await self._request("GET", "/api/tags", 5)
        return [m["name"] for m in payload.get("models", []) if isinstance(m.get("name"), str)]

    async def capabilities(self, model: str) -> list[str]:
        if model not in self._capabilities:
            payload = await self._request("POST", "/api/show", 10, json={"model": model})
            caps = payload.get("capabilities")
            self._capabilities[model] = [c for c in caps if isinstance(c, str)] if isinstance(caps, list) else []
        return self._capabilities[model]

    @staticmethod
    def match(wanted: str, installed: list[str]) -> str | None:
        """Find an installed model for a requested name, treating a bare name as `name:latest`."""
        if wanted in installed:
            return wanted
        if ":" not in wanted:
            if wanted + ":latest" in installed:
                return wanted + ":latest"
            for name in installed:  # e.g. "llama3" also accepts "llama3:8b"
                if name.split(":")[0] == wanted:
                    return name
        return None

    async def pick_model(self, preferred: str, capability: str) -> tuple[str, bool]:
        """Return (model, is_preferred). Falls back to any installed model with the capability."""
        installed = await self.models()
        if preferred:
            found = self.match(preferred, installed)
            if found:
                return found, True
        for name in installed:
            try:
                caps = await self.capabilities(name)
            except LLMError:
                continue
            if capability in caps and "embedding" not in caps:
                return name, False
        if preferred:
            raise LLMError("The model “" + preferred + "” isn’t installed. Run `ollama pull " + preferred + "`.", 503)
        raise LLMError("No installed Ollama model supports " + capability + ".", 503)

    async def warm(self, model: str) -> None:
        """Load a model into memory ahead of the first request."""
        await self._request("POST", "/api/generate", 180, json={"model": model, "keep_alive": KEEP_ALIVE})

    async def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        timeout: float,
        images: list[bytes] | None = None,
        schema: dict[str, Any] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 700,
    ) -> str:
        messages = [dict(m) for m in messages]
        if images:
            messages[-1]["images"] = [base64.b64encode(i).decode("ascii") for i in images]
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "keep_alive": KEEP_ALIVE,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        if schema:
            body["format"] = schema
        try:
            if "thinking" in await self.capabilities(model):
                body["think"] = False  # reasoning traces only slow a short reply down
        except LLMError:
            pass
        payload = await self._request("POST", "/api/chat", timeout, json=body)
        text = (payload.get("message") or {}).get("content")
        if not isinstance(text, str) or not text.strip():
            raise LLMError("The local model returned an empty reply. Try again.", 502)
        return text.strip()
