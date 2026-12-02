"""Tests for structured generation through an OpenAI-compatible client."""

import json
from datetime import date
from types import SimpleNamespace

import httpx
import pytest
from openai import OpenAI

from peopleknowledge.config import Settings
from peopleknowledge.generation import (
    BuiltContext,
    GenerationError,
    OpenAICompatibleGenerator,
    build_prompt,
    openai_compatible,
)


class FakeCompletions:
    def __init__(self, content: str | None, *, choices: bool = True) -> None:
        self.content = content
        self.with_choices = choices
        self.calls: list[dict] = []

    def create(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        result = []
        if self.with_choices:
            result.append(SimpleNamespace(message=SimpleNamespace(content=self.content)))
        return SimpleNamespace(choices=result)


class FakeClient:
    def __init__(self, completions: FakeCompletions) -> None:
        self.chat = SimpleNamespace(completions=completions)


def prompt_with_source() -> object:
    context = BuiltContext.model_validate(
        {
            "text": "--- SOURCE [S1] ---\nContent:\nTest evidence\n--- END SOURCE [S1] ---",
            "sources": [
                {
                    "source_id": "S1",
                    "rank": 1,
                    "score": 0.8,
                    "chunk_id": "HR-005-v1.2#4.2",
                    "source": {"document_id": "HR-005", "section": "4.2"},
                    "title": "Annual leave policy",
                    "version": "1.2",
                    "lifecycle_status": "active",
                    "effective_from": "2026-01-01",
                    "pages": [3],
                }
            ],
        }
    )
    return build_prompt(
        "Puis-je poser des congés ?",
        context,
        reference_date=date(2026, 11, 4),
    )


def generator_with(content: str | None, *, choices: bool = True) -> tuple:
    completions = FakeCompletions(content, choices=choices)
    generator = OpenAICompatibleGenerator(
        base_url="http://localhost:8080/v1/",
        model="qwen-test",
        temperature=0.1,
        max_tokens=300,
        client=FakeClient(completions),
    )
    return generator, completions


def test_sends_chat_messages_and_parses_a_grounded_json_answer() -> None:
    content = json.dumps(
        {
            "status": "complete",
            "answer": "Vous pouvez poser deux jours.",
            "citations": ["S1"],
        }
    )
    generator, completions = generator_with(content)

    result = generator.generate(prompt_with_source())

    assert result.answer.status == "complete"
    assert result.answer.citations == ["S1"]
    assert result.model == "qwen-test"
    assert result.elapsed_ms >= 0
    call = completions.calls[0]
    assert call["model"] == "qwen-test"
    assert [message["role"] for message in call["messages"]] == ["system", "user"]
    assert call["temperature"] == 0.1
    assert call["max_tokens"] == 300
    assert call["response_format"] == {"type": "json_object"}
    assert generator.base_url == "http://localhost:8080/v1"


def test_gemini_settings_send_structured_requests_to_google(monkeypatch) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == (
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        )
        assert request.headers["Authorization"] == "Bearer example-gemini-key"
        body = json.loads(request.content)
        assert body["model"] == "gemini-3.5-flash-lite"
        assert body["max_tokens"] == 2048
        assert body["response_format"] == {"type": "json_object"}
        assert "temperature" not in body
        assert "Test evidence" in body["messages"][1]["content"]
        answer = {
            "status": "complete",
            "answer": "Vous pouvez poser des congés.",
            "citations": ["S1"],
        }
        return httpx.Response(
            200, json={"choices": [{"message": {"content": json.dumps(answer)}}]}
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(
            openai_compatible, "OpenAI", lambda **kwargs: OpenAI(http_client=client, **kwargs)
        )
        settings = Settings(
            _env_file=None, llm_provider="gemini", gemini_api_key="example-gemini-key"
        )
        result = OpenAICompatibleGenerator.from_settings(settings).generate(prompt_with_source())

    assert result.model == "gemini-3.5-flash-lite"
    assert result.answer.citations == ["S1"]


def test_local_settings_use_qwen_without_a_gemini_key() -> None:
    settings = Settings(_env_file=None, llm_provider="local", gemini_api_key=None)
    generator = OpenAICompatibleGenerator.from_settings(settings, local_temperature=0.0)
    assert generator.base_url == settings.llm_base_url
    assert generator.model == settings.llm_model
    assert generator.temperature == 0.0


def test_gemini_reports_a_missing_key() -> None:
    settings = Settings(_env_file=None, llm_provider="gemini", gemini_api_key=None)
    with pytest.raises(GenerationError, match="Gemini requires GEMINI_API_KEY"):
        OpenAICompatibleGenerator.from_settings(settings)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("not JSON", "invalid answer JSON"),
        (
            json.dumps(
                {
                    "status": "complete",
                    "answer": "Réponse sans citation.",
                    "citations": [],
                }
            ),
            "needs at least one citation",
        ),
    ],
)
def test_rejects_malformed_or_internally_inconsistent_answers(
    content: str, message: str
) -> None:
    generator, _ = generator_with(content)

    with pytest.raises(GenerationError, match=message):
        generator.generate(prompt_with_source())


def test_inline_labels_become_citations_and_unknown_labels_are_dropped() -> None:
    content = json.dumps(
        {"status": "complete", "answer": "Deux jours [S1].", "citations": ["S2", "S1"]}
    )
    generator, _ = generator_with(content)

    result = generator.generate(prompt_with_source())

    assert result.answer.answer == "Deux jours."
    assert result.answer.citations == ["S1"]
    assert result.dropped_citations == ["S2"]


def test_a_complete_answer_saying_the_information_is_missing_becomes_not_found() -> None:
    content = json.dumps(
        {
            "status": "complete",
            "answer": "The salary of a Software Engineer is not provided in the sources.",
            "citations": ["S1"],
        }
    )
    generator, _ = generator_with(content)

    result = generator.generate(prompt_with_source())

    assert result.answer.status == "not_found" and result.answer.citations == []
    assert result.status_adjusted_from == "complete"


def test_a_consistent_answer_keeps_its_status() -> None:
    generator, _ = generator_with(
        json.dumps({"status": "complete", "answer": "Deux jours.", "citations": ["S1"]})
    )

    assert generator.generate(prompt_with_source()).status_adjusted_from is None


def test_rejects_an_answer_citing_only_unavailable_sources() -> None:
    content = json.dumps(
        {
            "status": "complete",
            "answer": "Réponse inventée [S2].",
            "citations": ["S2"],
        }
    )
    generator, _ = generator_with(content)

    with pytest.raises(GenerationError, match="unavailable source"):
        generator.generate(prompt_with_source())


@pytest.mark.parametrize(
    ("content", "choices", "message"),
    [(None, True, "empty content"), ("ignored", False, "no choices")],
)
def test_rejects_missing_server_output(
    content: str | None, choices: bool, message: str
) -> None:
    generator, _ = generator_with(content, choices=choices)

    with pytest.raises(GenerationError, match=message):
        generator.generate(prompt_with_source())


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"base_url": " "}, "base_url"),
        ({"model": " "}, "model"),
        ({"temperature": 3}, "temperature"),
        ({"max_tokens": 0}, "max_tokens"),
        ({"timeout_seconds": 0}, "timeout_seconds"),
    ],
)
def test_rejects_invalid_generator_configuration(overrides: dict, message: str) -> None:
    arguments = {
        "base_url": "http://localhost:8080/v1",
        "model": "qwen-test",
        "client": FakeClient(FakeCompletions("{}")),
        **overrides,
    }

    with pytest.raises(ValueError, match=message):
        OpenAICompatibleGenerator(**arguments)


def test_calculations_are_parsed_and_malformed_entries_are_dropped() -> None:
    content = json.dumps(
        {
            "status": "complete",
            "answer": "Deux jours.",
            "citations": ["S1"],
            "calculations": [
                {"expression": "24 * 60 / 100", "result": 14.4},
                {"expression": "", "result": "1"},
                "24 * 2",
                {"result": "3"},
            ],
        }
    )
    generator, _ = generator_with(content)

    calculations = generator.generate(prompt_with_source()).answer.calculations

    assert [(c.expression, c.result) for c in calculations] == [("24 * 60 / 100", "14.4")]


def test_a_calculations_field_that_is_not_a_list_does_not_fail_the_answer() -> None:
    generator, _ = generator_with(
        json.dumps(
            {"status": "complete", "answer": "Deux.", "citations": ["S1"], "calculations": "none"}
        )
    )

    assert generator.generate(prompt_with_source()).answer.calculations == []
