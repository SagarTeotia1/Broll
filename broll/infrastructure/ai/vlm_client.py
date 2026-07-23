"""
VLM client — the ONLY module that makes calls to the vLLM serving endpoint.
All other modules import and call this. No raw HTTP to vLLM anywhere else.

Phase 1: returns deterministic mock responses for testing.
Phase 3: full guided_json + Pydantic constrained decoding.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from typing import Any, Dict, Optional, Type, TypeVar

import httpx
from pydantic import BaseModel

log = logging.getLogger(__name__)

VLLM_ENDPOINT = os.environ.get("VLLM_ENDPOINT", "http://localhost:8100/v1")
VLLM_MODEL = os.environ.get("VLLM_MODEL", "qwen3-vl")
DEFAULT_TIMEOUT = 120.0

T = TypeVar("T", bound=BaseModel)


class VLMCallError(Exception):
    """Raised when the VLM endpoint returns an error or times out."""


class VLMClient:
    """
    Async client for the vLLM OpenAI-compatible endpoint.
    Constructs the provenance hash from the rendered prompt.
    """

    def __init__(
        self,
        endpoint: str = VLLM_ENDPOINT,
        model: str = VLLM_MODEL,
        timeout: float = DEFAULT_TIMEOUT,
        mock_mode: bool = False,
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.mock_mode = mock_mode
        self._client = httpx.AsyncClient(timeout=timeout)

    async def close(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> "VLMClient":
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.close()

    def _prompt_hash(self, messages: list[Dict[str, Any]]) -> str:
        raw = json.dumps(messages, sort_keys=True, ensure_ascii=False)
        return hashlib.blake2b(raw.encode(), digest_size=16).hexdigest()

    async def chat(
        self,
        messages: list[Dict[str, Any]],
        response_schema: Optional[Type[T]] = None,
        temperature: float = 0.0,
        max_tokens: int = 400,
        enable_thinking: bool = False,
        pass_name: str = "unknown",
        guided_json_dict: Optional[Dict[str, Any]] = None,
    ) -> tuple[str, str, float]:
        """
        Send a chat completion request.

        Returns: (response_text, prompt_hash, latency_ms)

        Args:
            messages: OpenAI-format message list
            response_schema: Pydantic model for guided JSON decoding (Phase 3+)
            temperature: must be 0.0 (reproducibility requirement)
            max_tokens: output token budget
            enable_thinking: must be False (always)
            pass_name: logged in provenance block
            guided_json_dict: raw JSON Schema dict (takes priority over response_schema
                              when both are provided — Phase 3 file-based schemas)

        Raises:
            VLMCallError on any HTTP or parse error
        """
        if enable_thinking:
            raise ValueError("enable_thinking must always be False. No exceptions.")
        if temperature != 0.0:
            log.warning("temperature %.2f != 0.0 — overriding to 0.0", temperature)
            temperature = 0.0

        prompt_hash = self._prompt_hash(messages)

        if self.mock_mode:
            return self._mock_response(response_schema, pass_name, guided_json_dict), prompt_hash, 0.0

        body: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }

        # guided_json_dict (raw JSON Schema file) takes priority over Pydantic schema.
        if guided_json_dict is not None:
            body["extra_body"] = {
                "guided_json": json.dumps(guided_json_dict),
                "guided_decoding_backend": "xgrammar",
            }
        elif response_schema is not None:
            body["extra_body"] = {
                "guided_json": response_schema.model_json_schema(),
                "guided_decoding_backend": "xgrammar",
            }

        t0 = time.perf_counter()
        try:
            resp = await self._client.post(
                f"{self.endpoint}/chat/completions",
                json=body,
                headers={"Content-Type": "application/json"},
            )
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise VLMCallError(f"VLM HTTP {exc.response.status_code}: {exc.response.text[:500]}") from exc
        except httpx.RequestError as exc:
            raise VLMCallError(f"VLM request error: {exc}") from exc

        latency_ms = (time.perf_counter() - t0) * 1000.0
        data = resp.json()
        text = data["choices"][0]["message"]["content"]
        log.debug(
            "VLM %s — %.0fms — %d tokens",
            pass_name,
            latency_ms,
            data.get("usage", {}).get("completion_tokens", 0),
        )
        return text, prompt_hash, latency_ms

    async def chat_structured(
        self,
        messages: list[Dict[str, Any]],
        response_model: Type[T],
        pass_name: str = "unknown",
        max_tokens: int = 400,
    ) -> tuple[T, str, float]:
        """
        Like chat() but parses the response into response_model.
        Guided JSON guarantees the response is valid — no retry needed.
        """
        text, prompt_hash, latency_ms = await self.chat(
            messages=messages,
            response_schema=response_model,
            temperature=0.0,
            max_tokens=max_tokens,
            enable_thinking=False,
            pass_name=pass_name,
        )
        try:
            parsed = response_model.model_validate_json(text)
        except Exception as exc:
            raise VLMCallError(
                f"Response parse failed for {response_model.__name__}: {exc}\nRaw: {text[:500]}"
            ) from exc
        return parsed, prompt_hash, latency_ms

    def _mock_response(
        self,
        response_schema: Optional[Type[T]],
        pass_name: str,
        guided_json_dict: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Return a minimal valid JSON for the given schema. Used in mock_mode.

        guided_json_dict (raw JSON Schema) takes priority over response_schema.
        """
        # Determine which schema to use for mock generation.
        if guided_json_dict is not None:
            schema = guided_json_dict
        elif response_schema is not None:
            schema = response_schema.model_json_schema()
        else:
            return json.dumps({"mock": True, "pass_name": pass_name})

        props = schema.get("properties", {})
        mock: Dict[str, Any] = {}
        for field, defn in props.items():
            t = defn.get("type")
            if "enum" in defn:
                mock[field] = defn["enum"][0]
            elif t == "string":
                mock[field] = f"mock_{field}"
            elif t == "boolean":
                mock[field] = False
            elif t == "number" or t == "integer":
                mock[field] = 0
            elif t == "array":
                mock[field] = []
            elif t == "object":
                mock[field] = {}
            else:
                mock[field] = None
        return json.dumps(mock)


_default_client: Optional[VLMClient] = None


def get_client(mock_mode: bool = False) -> VLMClient:
    """Return the process-level VLM client singleton."""
    global _default_client
    if _default_client is None or _default_client.mock_mode != mock_mode:
        _default_client = VLMClient(mock_mode=mock_mode)
    return _default_client
