"""Generate answers through the OpenAI-compatible API of llama-server or Gemini.

Citation handling is TOLERANT but safe: a small model sometimes cites a label
that was not in the prompt ("S7" with 5 sources) or writes "[S1]" in the text.
Unknown labels are dropped (and reported in ``dropped_citations``) instead of
turning a good answer into an HTTP 502; inline labels are removed from the text
and kept as citations. The safety rule stays: a complete or partial answer
that cites NO available source is still refused.

The status is then made consistent with the text (consistency.py): a
"complete" answer that only says the documents lack the information becomes
"not_found"; the original status is kept in ``status_adjusted_from``.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from openai import OpenAI, OpenAIError
from pydantic import ValidationError

from ..config import Settings
from .base import GenerationError, Generator
from .consistency import reconcile_status
from .models import BuiltPrompt, GeneratedAnswer, GenerationResult


class OpenAICompatibleGenerator(Generator):
    """Synchronous generator for the OpenAI-compatible Chat Completions API."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "local",
        temperature: float | None = 0.1,
        max_tokens: int = 300,
        timeout_seconds: float = 120.0,
        client: Any | None = None,
    ) -> None:
        if not base_url.strip():
            raise ValueError("base_url must not be blank.")
        if not model.strip():
            raise ValueError("model must not be blank.")
        if temperature is not None and not 0 <= temperature <= 2:
            raise ValueError("temperature must be between 0 and 2.")
        if max_tokens < 1:
            raise ValueError("max_tokens must be at least 1.")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")

        self.base_url = base_url.rstrip("/")
        self._model = model
        self._api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = client or OpenAI(
            base_url=self.base_url,
            api_key=api_key,
            timeout=timeout_seconds,
            max_retries=0,
        )

    @classmethod
    def from_settings(
        cls, settings: Settings, *, local_temperature: float | None = None
    ) -> OpenAICompatibleGenerator:
        if settings.llm_provider == "gemini":
            key = settings.gemini_api_key
            api_key = key.get_secret_value().strip() if key else ""
            if not api_key:
                raise GenerationError("Gemini requires GEMINI_API_KEY in the environment or .env.")
            return cls(
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                api_key=api_key,
                model=settings.gemini_model,
                temperature=None,
                max_tokens=settings.gemini_max_tokens,
                timeout_seconds=settings.llm_timeout_seconds,
            )
        return cls(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            temperature=(
                settings.llm_temperature if local_temperature is None else local_temperature
            ),
            max_tokens=settings.llm_max_tokens,
            timeout_seconds=settings.llm_timeout_seconds,
        )

    @property
    def model(self) -> str:
        return self._model

    def complete_json(self, prompt: BuiltPrompt) -> dict[str, Any]:
        """Request a JSON object. The caller validates its own response contract."""
        sampling = {"temperature": self.temperature} if self.temperature is not None else {}
        try:
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=[message.model_dump() for message in prompt.messages],
                max_tokens=self.max_tokens,
                response_format={"type": "json_object"},
                **sampling,
            )
        except OpenAIError as error:
            detail = str(error)
            if self._api_key and self._api_key != "local":
                detail = detail.replace(self._api_key, "[redacted]")
            raise GenerationError(f"generation server request failed: {detail}") from error

        if not completion.choices:
            raise GenerationError("generation server returned no choices.")
        content = completion.choices[0].message.content
        if not content or not content.strip():
            raise GenerationError("generation server returned empty content.")

        try:
            data = json.loads(content)
        except json.JSONDecodeError as error:
            raise GenerationError(
                f"generation server returned invalid answer JSON: {error}"
            ) from error
        if not isinstance(data, dict):
            raise GenerationError("generation server returned invalid answer JSON: not an object.")
        return data

    def generate(self, prompt: BuiltPrompt) -> GenerationResult:
        started = time.perf_counter()
        data = self.complete_json(prompt)
        data, dropped = _clean_citations(data, prompt.allowed_source_ids)
        data = _clean_calculations(data)
        if dropped and not data.get("citations") and data.get("status") != "not_found":
            raise GenerationError(f"answer cites only unavailable source label(s): {dropped}.")
        try:
            answer = GeneratedAnswer.model_validate(data)
        except ValidationError as error:
            raise GenerationError(
                f"generation server returned invalid answer JSON: {error}"
            ) from error

        answer, adjusted_from = reconcile_status(answer)
        return GenerationResult(
            answer=answer,
            model=self.model,
            elapsed_ms=int((time.perf_counter() - started) * 1000),
            dropped_citations=dropped,
            status_adjusted_from=adjusted_from,
        )


_INLINE_LABEL = re.compile(r"\s*\[(S[1-9]\d*)\]")


def _clean_calculations(data: dict) -> dict:
    """Keep the well-formed {"expression", "result"} entries; a malformed field must
    not turn an answer into an HTTP 502 (each kept one is verified before display)."""

    raw = data.get("calculations")
    if raw is None:
        return data
    kept = []
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            expression, result = item.get("expression"), item.get("result")
            if isinstance(expression, str) and expression.strip() and isinstance(
                result, str | int | float
            ) and not isinstance(result, bool):
                kept.append({"expression": expression.strip(), "result": str(result).strip()})
    return {**data, "calculations": kept}


def _clean_citations(data: dict, allowed: list[str]) -> tuple[dict, list[str]]:
    """Move inline [S1] labels to the citations list, drop labels not in the prompt."""

    answer = data.get("answer")
    citations = data.get("citations")
    if not isinstance(answer, str) or not isinstance(citations, list):
        return data, []  # left to the model validation, which explains the problem
    inline = _INLINE_LABEL.findall(answer)
    labels = [c for c in [*citations, *inline] if isinstance(c, str)]
    kept = [c for c in dict.fromkeys(labels) if c in allowed]
    dropped = sorted({c for c in labels if c not in allowed})
    cleaned = {**data, "answer": _INLINE_LABEL.sub("", answer).strip(), "citations": kept}
    if any(not isinstance(c, str) for c in citations):
        cleaned["citations"] = citations  # malformed: let the model validation report it
    return cleaned, dropped
