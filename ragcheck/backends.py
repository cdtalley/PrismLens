"""Pluggable LLM backends for PrismLens judge calls.

Backends read credentials exclusively from environment variables.
Default path is free/local via Ollama (http://localhost:11434).
"""

from __future__ import annotations

import json
import os
import re
import time
from abc import ABC, abstractmethod
from typing import Any

import requests

# Strip common markdown fences before json.loads; models often wrap JSON.
_FENCE_RE = re.compile(
    r"^\s*```(?:json|JSON)?\s*\n?(.*?)\n?\s*```\s*$",
    re.DOTALL,
)


def strip_json_fences(text: str) -> str:
    """Remove surrounding markdown code fences from a model response."""
    cleaned = text.strip()
    match = _FENCE_RE.match(cleaned)
    if match:
        return match.group(1).strip()
    # Also handle leading fence without a clean trailing close
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


def parse_json_response(text: str) -> Any:
    """Parse JSON from a model response, tolerating markdown fences."""
    return json.loads(strip_json_fences(text))


class LLMBackend(ABC):
    """Common interface: complete(prompt) -> str."""

    def __init__(
        self,
        model: str,
        temperature: float = 0.0,
        timeout: float = 120.0,
        max_retries: int = 3,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries

    @abstractmethod
    def _complete_once(self, prompt: str) -> str:
        """Single completion attempt; raise on transport/API errors."""

    def complete(self, prompt: str) -> str:
        """Complete with exponential backoff (max ``max_retries`` attempts)."""
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                return self._complete_once(prompt)
            except (requests.RequestException, TimeoutError, OSError) as exc:
                last_error = exc
                if attempt + 1 >= self.max_retries:
                    break
                # Exponential backoff: 1s, 2s, 4s ...
                time.sleep(2**attempt)
        assert last_error is not None
        raise RuntimeError(
            f"{type(self).__name__} failed after {self.max_retries} attempts: "
            f"{last_error}"
        ) from last_error

    def complete_json(self, prompt: str) -> Any:
        """complete() then parse JSON; one correction retry on parse failure."""
        raw = self.complete(prompt)
        try:
            return parse_json_response(raw)
        except (json.JSONDecodeError, ValueError):
            correction = (
                "Your last response was not valid JSON. "
                "Return ONLY the JSON object or array — no markdown fences, "
                "no commentary.\n\n"
                f"Original instruction:\n{prompt}\n\n"
                f"Your invalid response was:\n{raw}\n\n"
                "Respond now with ONLY valid JSON:"
            )
            raw2 = self.complete(correction)
            try:
                return parse_json_response(raw2)
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(
                    f"Judge returned non-JSON after correction prompt. "
                    f"Last response: {raw2[:500]!r}"
                ) from exc


class OllamaBackend(LLMBackend):
    """Local Ollama HTTP API — default free backend."""

    def __init__(
        self,
        model: str = "llama3.1",
        base_url: str | None = None,
        temperature: float = 0.0,
        timeout: float = 120.0,
        max_retries: int = 3,
    ) -> None:
        super().__init__(
            model=model,
            temperature=temperature,
            timeout=timeout,
            max_retries=max_retries,
        )
        self.base_url = (
            base_url
            or os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
        ).rstrip("/")

    def _complete_once(self, prompt: str) -> str:
        url = f"{self.base_url}/api/generate"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        resp = requests.post(url, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        text = data.get("response")
        if not isinstance(text, str):
            raise RuntimeError(f"Unexpected Ollama response shape: {data!r}")
        return text


class AnthropicBackend(LLMBackend):
    """Anthropic Messages API — requires ANTHROPIC_API_KEY."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        api_key: str | None = None,
        temperature: float = 0.0,
        timeout: float = 120.0,
        max_retries: int = 3,
        max_tokens: int = 4096,
    ) -> None:
        super().__init__(
            model=model,
            temperature=temperature,
            timeout=timeout,
            max_retries=max_retries,
        )
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise EnvironmentError(
                "ANTHROPIC_API_KEY is not set. Export it or use --backend ollama."
            )
        self.max_tokens = max_tokens
        self.base_url = os.environ.get(
            "ANTHROPIC_BASE_URL", "https://api.anthropic.com"
        ).rstrip("/")

    def _complete_once(self, prompt: str) -> str:
        url = f"{self.base_url}/v1/messages"
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        payload = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        resp = requests.post(
            url, headers=headers, json=payload, timeout=self.timeout
        )
        resp.raise_for_status()
        data = resp.json()
        blocks = data.get("content") or []
        texts = [
            b.get("text", "")
            for b in blocks
            if isinstance(b, dict) and b.get("type") == "text"
        ]
        if not texts:
            raise RuntimeError(f"Unexpected Anthropic response: {data!r}")
        return "\n".join(texts)


class OpenAIBackend(LLMBackend):
    """OpenAI Chat Completions (and compatible) — requires OPENAI_API_KEY."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.0,
        timeout: float = 120.0,
        max_retries: int = 3,
    ) -> None:
        super().__init__(
            model=model,
            temperature=temperature,
            timeout=timeout,
            max_retries=max_retries,
        )
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise EnvironmentError(
                "OPENAI_API_KEY is not set. Export it or use --backend ollama."
            )
        self.base_url = (
            base_url
            or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")

    def _complete_once(self, prompt: str) -> str:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        resp = requests.post(
            url, headers=headers, json=payload, timeout=self.timeout
        )
        resp.raise_for_status()
        data = resp.json()
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected OpenAI response: {data!r}") from exc


def get_backend(
    name: str,
    model: str | None = None,
    **kwargs: Any,
) -> LLMBackend:
    """Factory: name in {ollama, anthropic, openai}."""
    key = name.strip().lower()
    if key == "ollama":
        return OllamaBackend(model=model or "llama3.1", **kwargs)
    if key == "anthropic":
        return AnthropicBackend(
            model=model or "claude-sonnet-4-20250514", **kwargs
        )
    if key in ("openai", "openai-compatible"):
        return OpenAIBackend(model=model or "gpt-4o-mini", **kwargs)
    raise ValueError(
        f"Unknown backend {name!r}. Choose: ollama, anthropic, openai."
    )
