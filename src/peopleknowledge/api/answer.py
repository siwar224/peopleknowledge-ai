"""End-to-end RAG answer endpoint and profile options for the web interface.

Every answer is also EVALUATED (evaluation/generation_eval.py): numbers absent
from the sources, prompt leak, repeated question for any question; with a
``gold_id``, also the expected status, the key facts and the cited sources.
A question typed exactly like a gold question is matched to it automatically.

Every answer (or generation error) is SAVED in the answer history
(api/history.py), so that the evaluation dashboard keeps all the runs.

An answer with a wrong calculation or a figure absent from the sources is NEVER
shown (generation/guardrail.py): the employee gets a safe "not found" message,
the model's answer is kept in ``guardrail`` and is what the evaluation judges.
The model's calculations and their checks are in ``evaluation.calculations``.

Every answer carries its ``trace``: the 9 pipeline steps with the model or
component used, the duration and what each found (api/trace.py).
Each step is broadcast live (GET /api/pipeline/live) to the page GET /pipeline.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from collections.abc import Collection, Iterator, Mapping
from datetime import date
from typing import Annotated

import yaml
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, ValidationError

from ..config import Settings, get_settings
from ..evaluation.generation_eval import GenerationEvaluation, evaluate_answer
from ..evaluation.gold import GoldQuestion, Source, UserContext, load_gold
from ..evaluation.key_facts import TermVocabulary
from ..generation import (
    ContextSource,
    GenerationError,
    Generator,
    OpenAICompatibleGenerator,
    RetrievedChunk,
    build_context,
    build_prompt,
)
from ..generation.guardrail import guard_answer
from ..retrieval.qdrant_index import chunk_from_payload
from .document_access import DocumentAccess, accessible_versions, get_document_access
from .history import AnswerHistory, HistoryRequest, Origin, get_answer_history
from .search import SearchResult, SearchService, get_search_service, to_result
from .trace import LIVE_FEED, PipelineStep, TimingEmbedder, Tracer

router = APIRouter(prefix="/api", tags=["answers"])


class GenerationService:
    """One generator shared by requests, with serialized model access."""

    def __init__(self, generator: Generator) -> None:
        self.generator = generator
        self.lock = threading.Lock()

    @classmethod
    def from_settings(cls, settings: Settings) -> GenerationService:
        return cls(OpenAICompatibleGenerator.from_settings(settings))


_generation_creation_lock = threading.Lock()


def get_generation_service(
    request: Request, settings: Annotated[Settings, Depends(get_settings)]
) -> GenerationService:
    with _generation_creation_lock:
        service = getattr(request.app.state, "generation_service", None)
        if service is None:
            try:
                service = GenerationService.from_settings(settings)
            except (GenerationError, ValueError) as error:
                raise HTTPException(status_code=503, detail=str(error)) from error
            request.app.state.generation_service = service
        return service


class AnswerRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    user_context: UserContext = Field(default_factory=UserContext)
    reference_date: date = Field(default_factory=date.today)
    limit: int = Field(default=5, ge=1, le=20)
    include_archived: bool = False
    # A gold question id ("Q016"): the answer is then compared with the expected one.
    gold_id: str | None = Field(default=None, pattern=r"^Q\d{3}$")
    # Which page asked: kept in the answer history.
    origin: Origin = "assistant"


class AnswerCitation(BaseModel):
    source_id: str
    rank: int
    score: float
    chunk_id: str
    source: Source
    title: str
    version: str
    lifecycle_status: str
    pages: list[int]


class AnswerTiming(BaseModel):
    retrieval_ms: int
    generation_ms: int
    total_ms: int


class BlockedAnswer(BaseModel):
    """The model's answer that the guardrail did not show, and why."""

    reason: str  # "unsupported_numbers", "wrong_calculation" or "copied_example"
    unsupported_numbers: list[str]
    calculation_problems: list[str] = []
    copied_example_numbers: list[str] = []
    status: str
    answer: str
    citations: list[AnswerCitation]


class AnswerResponse(BaseModel):
    question: str
    gold_id: str | None = None  # the gold question the answer was compared with, if any
    status: str
    answer: str
    citations: list[AnswerCitation]
    dropped_citations: list[str]  # labels cited by the model that were not in the prompt
    # the status the model wrote, when it was changed to match the answer text
    status_adjusted_from: str | None = None
    # set when the model's answer was NOT shown (a figure absent from the sources):
    # status / answer / citations above are then the safe message, the evaluation
    # judges the model's own answer kept here
    guardrail: BlockedAnswer | None = None
    model: str
    retrieval: str  # the retrieval pipeline used, e.g. "dense+bm25-rrf"
    include_archived: bool
    reference_date: date
    retrieved_count: int
    timing: AnswerTiming
    retrieval_results: list[SearchResult]
    evaluation: GenerationEvaluation
    # every pipeline step: model or component, duration, what it found (api/trace.py)
    trace: list[PipelineStep] = []


def _gold_and_rules(
    settings: Settings, gold_id: str | None
) -> tuple[GoldQuestion | None, dict, TermVocabulary | None]:
    """The gold question to compare with (404 if unknown), the rules of its key
    facts and the vocabulary of its term facts (roles, systems, days)."""

    if gold_id is None:
        return None, {}, None
    try:
        questions = {question.id: question for question in load_gold(settings.gold_path)}
        rules = yaml.safe_load(settings.rules_path.read_text(encoding="utf-8")) or {}
        profile_path = settings.company_profile_path
        profile = (
            yaml.safe_load(profile_path.read_text(encoding="utf-8"))
            if profile_path.exists()
            else {}
        )
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise HTTPException(status_code=500, detail=f"evaluation files: {error}") from error
    if gold_id not in questions:
        raise HTTPException(status_code=404, detail=f"unknown gold question {gold_id!r}.")
    return questions[gold_id], rules, TermVocabulary.from_profile(profile or {})


def _normalized(text: str) -> str:
    return " ".join(text.lower().split())


def _matching_gold_id(settings: Settings, question: str) -> str | None:
    """The id of the gold question written exactly like this one (case and spaces
    ignored), so that a gold question typed on the employee page is evaluated too."""

    try:
        questions = load_gold(settings.gold_path) if settings.gold_path.exists() else []
    except (OSError, ValueError):
        return None
    wanted = _normalized(question)
    return next((gold.id for gold in questions if _normalized(gold.question) == wanted), None)


def _citation(source_id: str, sources: dict[str, ContextSource]) -> AnswerCitation:
    context_source = sources[source_id]
    return AnswerCitation(
        source_id=context_source.source_id,
        rank=context_source.rank,
        score=round(context_source.score, 4),
        chunk_id=context_source.chunk_id,
        source=context_source.source,
        title=context_source.title,
        version=context_source.version,
        lifecycle_status=context_source.lifecycle_status,
        pages=context_source.pages,
    )


@router.post("/answer")
def answer_question(
    body: AnswerRequest,
    access: Annotated[DocumentAccess, Depends(get_document_access)],
    search_service: Annotated[SearchService, Depends(get_search_service)],
    generation_service: Annotated[GenerationService, Depends(get_generation_service)],
    settings: Annotated[Settings, Depends(get_settings)],
    history: Annotated[AnswerHistory, Depends(get_answer_history)],
) -> AnswerResponse:
    """Retrieve evidence, build the prompt, generate, verify, evaluate, save.

    Each step is also broadcast live to the pipeline page (api/trace.py)."""

    return run_answer(
        body,
        search_service,
        generation_service,
        settings,
        history,
        allowed_versions=accessible_versions(access),
    )


@router.get("/pipeline/live")
def pipeline_live() -> StreamingResponse:
    """Server-Sent Events: every pipeline step of every answer, as it happens,
    whatever page asked the question. Events: {"type": "start" | "running" |
    "step" | "result" | "error", "run": <run id>, ...}."""

    listener = LIVE_FEED.subscribe()

    def stream() -> Iterator[str]:
        try:
            yield ": listening\n\n"
            while True:
                try:
                    event = listener.get(timeout=15)
                except queue.Empty:
                    yield ": keep-alive\n\n"  # keeps proxies and the browser connection open
                    continue
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        finally:
            LIVE_FEED.unsubscribe(listener)

    return StreamingResponse(
        stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
    )


def _short(text: str, limit: int = 160) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _where(source: Source, pages: list[int]) -> str:
    section = "fiche du document" if source.section == "card" else f"§{source.section}"
    where = f"{source.document_id} {section}"
    return where + (f", p. {', '.join(map(str, pages))}" if pages else "")


_BLOCK_REASONS = {
    "unsupported_numbers": "chiffre absent des sources",
    "wrong_calculation": "calcul refusé",
    "copied_example": "exemple recopié pour un autre pourcentage",
}


def run_answer(
    body: AnswerRequest,
    search_service: SearchService,
    generation_service: GenerationService,
    settings: Settings,
    history: AnswerHistory | None,
    *,
    allowed_versions: Collection[str],
    excluded_sections: Mapping[str, Collection[str]] | None = None,
    effective_on: date | None = None,
) -> AnswerResponse:
    """Run the answer pipeline, with local diagnostics only when history is supplied."""

    tracer = Tracer(
        question=body.question, origin=body.origin, feed=LIVE_FEED if history is not None else None
    )
    try:
        response = _run_answer(
            tracer, body, search_service, generation_service, settings, history, allowed_versions,
            excluded_sections, effective_on,
        )
    except HTTPException as error:
        tracer.emit({"type": "error", "status": error.status_code, "detail": error.detail})
        raise
    except Exception as error:
        tracer.emit({"type": "error", "status": 500, "detail": str(error)})
        raise
    if history is not None:
        tracer.emit({"type": "result", "response": response.model_dump(mode="json")})
    return response


def _run_answer(
    tracer: Tracer,
    body: AnswerRequest,
    search_service: SearchService,
    generation_service: GenerationService,
    settings: Settings,
    history: AnswerHistory | None,
    allowed_versions: Collection[str],
    excluded_sections: Mapping[str, Collection[str]] | None,
    effective_on: date | None,
) -> AnswerResponse:
    started = time.perf_counter()

    # 1. question
    step_started = tracer.start("question")
    gold_id = None
    if history is not None:
        gold_id = body.gold_id or _matching_gold_id(settings, body.question)
    gold, rules, vocabulary = _gold_and_rules(settings, gold_id)
    asked = HistoryRequest(
        question=body.question,
        user_context=body.user_context,
        reference_date=body.reference_date,
        limit=body.limit,
        include_archived=body.include_archived,
    )
    profile = body.user_context.model_dump(exclude_none=True)
    tracer.done(
        PipelineStep(
            id="question",
            label="Question reçue",
            component="API FastAPI",
            summary=(
                f"Question de référence {gold_id} reconnue."
                if gold_id
                else "Question libre (pas de question de référence)."
            ),
            details={
                "question": body.question,
                "profile": profile,
                "reference_date": body.reference_date.isoformat(),
                "limit": body.limit,
                "include_archived": body.include_archived,
                "gold_id": gold_id,
                "origin": body.origin,
            },
        ),
        step_started,
    )

    # 2. embedding + 3. retrieval: the retriever embeds the question, then searches
    retriever = search_service.retriever
    step_started = tracer.start("embedding")
    try:
        with search_service.lock:
            timing = TimingEmbedder(retriever.embedder)
            retriever.embedder = timing
            try:
                points = retriever.retrieve(
                    body.question,
                    limit=body.limit,
                    include_archived=body.include_archived,
                    user_context=profile,
                    allowed_versions=allowed_versions,
                    excluded_sections=excluded_sections,
                    effective_on=effective_on,
                )
            finally:
                retriever.embedder = timing._embedder
    except OSError as error:
        raise HTTPException(
            status_code=503,
            detail=(
                f"embedding model not available: {error}. "
                "Is HF_HOME set (e.g. D:\\huggingface)?"
            ),
        ) from error
    retrieval_ms = int((time.perf_counter() - step_started) * 1000)
    vector = timing.vector
    tracer.done(
        PipelineStep(
            id="embedding",
            label="Question transformée en vecteur",
            component="Sentence Transformers (CPU)",
            model=settings.embedding_model,
            ms=timing.ms,
            summary=f"Un vecteur de {len(vector)} nombres qui représente le sens de la question.",
            details={
                "dimensions": len(vector),
                "preview": [round(value, 4) for value in vector[:8]],
                "norm": round(sum(value * value for value in vector) ** 0.5, 4),
            },
        )
    )
    tracer.emit({"type": "running", "step": "retrieval"})
    retrieval_results = [
        to_result(rank, point.score, point.payload or {}) for rank, point in enumerate(points, 1)
    ]
    first = retrieval_results[0] if retrieval_results else None
    tracer.done(
        PipelineStep(
            id="retrieval",
            label="Recherche des passages",
            component=(
                f"Qdrant {'serveur' if settings.qdrant_url else 'local'} "
                f"(collection {settings.qdrant_collection}), pipeline {retriever.describe()}"
            ),
            model=getattr(retriever.reranker, "name", None),
            ms=max(retrieval_ms - timing.ms, 0),
            summary=f"{len(points)} passages retenus parmi les plus proches"
            + (
                f" ; le 1er : {_where(first.source, first.pages)} (score {first.score:.3f})."
                if first
                else "."
            ),
            details={
                "pipeline": retriever.describe(),
                "candidates": retriever.options.candidates,
                "results": [
                    {
                        "rank": r.rank,
                        "score": r.score,
                        "where": _where(r.source, r.pages),
                        "title": r.title,
                        "status": r.lifecycle_status,
                        "chunk_id": r.chunk_id,
                        "excerpt": _short(r.content),
                    }
                    for r in retrieval_results
                ],
            },
        )
    )

    # 4. context
    step_started = tracer.start("context")
    try:
        retrieved = [
            RetrievedChunk(
                rank=rank, score=point.score, chunk=chunk_from_payload(point.payload or {})
            )
            for rank, point in enumerate(points, 1)
        ]
    except (KeyError, ValidationError) as error:
        raise HTTPException(
            status_code=500, detail=f"invalid chunk in the index: {error}"
        ) from error
    context = build_context(
        retrieved, max_chunks=body.limit, include_archived=body.include_archived
    )
    left_out = len(retrieved) - len(context.sources)
    tracer.done(
        PipelineStep(
            id="context",
            label="Sources préparées pour le modèle",
            component="context_builder.py",
            summary=f"{len(context.sources)} sources étiquetées S1 à S{len(context.sources)}"
            + (f" ({left_out} passage(s) archivé(s) écarté(s))." if left_out else "."),
            details={
                "sources": [
                    {
                        "label": s.source_id,
                        "where": _where(s.source, s.pages),
                        "title": s.title,
                        "version": s.version,
                        "status": s.lifecycle_status,
                        "rank": s.rank,
                    }
                    for s in context.sources
                ],
            },
        ),
        step_started,
    )

    # 5. prompt
    step_started = tracer.start("prompt")
    prompt = build_prompt(
        body.question,
        context,
        reference_date=body.reference_date,
        user_context=body.user_context,
    )
    system_text, user_text = prompt.messages[0].content, prompt.messages[1].content
    language = next(
        (
            line.split(":", 1)[1].split("(")[0].strip()
            for line in user_text.splitlines()
            if line.startswith("ANSWER LANGUAGE:")
        ),
        None,
    )
    tracer.done(
        PipelineStep(
            id="prompt",
            label="Prompt construit",
            component="prompt_builder.py",
            summary=(
                f"2 messages : règles ({len(system_text)} caractères) + données "
                f"({len(user_text)} caractères), environ "
                f"{(len(system_text) + len(user_text)) // 4} tokens. "
                f"Langue demandée : {language or 'non précisée'}."
            ),
            details={"system": system_text, "user": user_text, "answer_language": language},
        ),
        step_started,
    )

    # 6. generation
    generator = generation_service.generator
    endpoint = getattr(generator, "base_url", "")
    component = f"fournisseur {settings.llm_provider}" + (f" ({endpoint})" if endpoint else "")
    step_started = tracer.start("generation")
    try:
        with generation_service.lock:
            result = generator.generate(prompt)
    except GenerationError as error:
        tracer.done(
            PipelineStep(
                id="generation",
                label="Réponse rédigée par le modèle",
                component=component,
                model=generator.model,
                status="error",
                summary=_short(str(error)),
            ),
            step_started,
        )
        _save(history, body.origin, gold_id, asked, error=str(error))
        raise HTTPException(status_code=502, detail=str(error)) from error
    model_answer = result.answer
    tracer.done(
        PipelineStep(
            id="generation",
            label="Réponse rédigée par le modèle",
            component=component,
            model=result.model,
            ms=result.elapsed_ms,
            summary=(
                f"Statut « {model_answer.status} », {len(model_answer.citations)} source(s) "
                f"citée(s), {len(model_answer.calculations)} calcul(s) déclaré(s)."
            ),
            details={
                "status": model_answer.status,
                "answer": model_answer.answer,
                "citations": model_answer.citations,
                "calculations": [c.model_dump() for c in model_answer.calculations],
                "dropped_citations": result.dropped_citations,
                "status_adjusted_from": result.status_adjusted_from,
            },
        )
    )

    # 7. verification: what the EMPLOYEE is allowed to see
    step_started = tracer.start("verification")
    shown, guardrail = guard_answer(model_answer, prompt_text=user_text, question=body.question)
    source_map = {source.source_id: source for source in context.sources}
    citations = [_citation(source_id, source_map) for source_id in shown.citations]
    model_citations = [_citation(source_id, source_map) for source_id in model_answer.citations]
    tracer.done(
        PipelineStep(
            id="verification",
            label="Vérifications avant affichage",
            component="règles de l'application (consistency.py, calculations.py, guardrail.py)",
            status="blocked" if guardrail else "done",
            summary=(
                f"Réponse bloquée : {_BLOCK_REASONS.get(guardrail.reason, guardrail.reason)}."
                if guardrail
                else "Réponse autorisée : chiffres et calculs vérifiés."
            ),
            details={
                "status_adjusted_from": result.status_adjusted_from,
                "blocked": guardrail is not None,
                "reason": guardrail.reason if guardrail else None,
                "unsupported_numbers": guardrail.unsupported_numbers if guardrail else [],
                "calculation_problems": guardrail.calculation_problems if guardrail else [],
                "copied_example_numbers": guardrail.copied_example_numbers if guardrail else [],
            },
        ),
        step_started,
    )

    # 8. evaluation: judges what the MODEL wrote
    step_started = tracer.start("evaluation")
    evaluation = evaluate_answer(
        question_text=body.question,
        status=model_answer.status,
        answer=model_answer.answer,
        cited=[citation.source for citation in model_citations],
        prompt_user_text=user_text,
        system_prompt=system_text,
        gold=gold,
        rules=rules,
        vocabulary=vocabulary,
        calculations=[(c.expression, c.result) for c in model_answer.calculations],
    )
    if evaluation.passed is None:
        verdict = "contrôles génériques seulement (question libre)"
    else:
        verdict = "réussie" if evaluation.passed else "échouée"
    tracer.done(
        PipelineStep(
            id="evaluation",
            label="Évaluation automatique",
            component="generation_eval.py (règles, sans IA)",
            status="blocked" if evaluation.passed is False else "done",
            summary=f"Évaluation : {verdict}."
            + (f" {evaluation.problems[0]}" if evaluation.problems else ""),
            details={
                "gold_id": gold_id,
                "passed": evaluation.passed,
                "problems": evaluation.problems,
            },
        ),
        step_started,
    )

    # 9. answer
    tracer.start("answer")
    total_ms = int((time.perf_counter() - started) * 1000)
    tracer.done(
        PipelineStep(
            id="answer",
            label="Réponse affichée à l'employé",
            component="page assistant",
            summary=f"Statut « {shown.status} », "
            + (
                f"sources : {', '.join(_where(c.source, c.pages) for c in citations)}."
                if citations
                else "aucune source affichée."
            )
            + f" Durée totale {total_ms / 1000:.1f} s.",
            details={
                "status": shown.status,
                "answer": shown.answer,
                "sources": [
                    {"label": c.source_id, "where": _where(c.source, c.pages), "title": c.title}
                    for c in citations
                ],
                "total_ms": total_ms,
            },
        )
    )

    response = AnswerResponse(
        question=body.question,
        gold_id=gold_id,
        status=shown.status,
        answer=shown.answer,
        citations=citations,
        dropped_citations=result.dropped_citations,
        status_adjusted_from=result.status_adjusted_from,
        guardrail=None
        if guardrail is None
        else BlockedAnswer(
            reason=guardrail.reason,
            unsupported_numbers=guardrail.unsupported_numbers,
            calculation_problems=guardrail.calculation_problems,
            copied_example_numbers=guardrail.copied_example_numbers,
            status=guardrail.original_status,
            answer=guardrail.original_answer,
            citations=model_citations,
        ),
        model=result.model,
        retrieval=retriever.describe(),
        include_archived=body.include_archived,
        reference_date=body.reference_date,
        retrieved_count=len(points),
        timing=AnswerTiming(
            retrieval_ms=retrieval_ms,
            generation_ms=result.elapsed_ms,
            total_ms=total_ms,
        ),
        retrieval_results=retrieval_results,
        evaluation=evaluation,
        trace=tracer.steps,
    )
    _save(history, body.origin, gold_id, asked, response=response)
    return response


def _save(
    history: AnswerHistory | None,
    origin: Origin,
    gold_id: str | None,
    asked: HistoryRequest,
    *,
    response: AnswerResponse | None = None,
    error: str | None = None,
) -> None:
    """Keep the run for the dashboard. A disk problem must not lose the answer
    already computed for the user: it is reported in the server log only."""

    if history is None:
        return
    try:
        history.append(
            origin=origin, gold_id=gold_id, request=asked, response=response, error=error
        )
    except OSError as error_on_disk:
        logging.getLogger("uvicorn.error").warning("answer history not saved: %s", error_on_disk)


class ProfileOption(BaseModel):
    id: str
    label: str
    department: str | None = None


class ProfileOptionsResponse(BaseModel):
    departments: list[ProfileOption]
    job_families: list[ProfileOption]
    employment_types: list[ProfileOption]


@router.get("/profile-options")
def profile_options(
    settings: Annotated[Settings, Depends(get_settings)],
) -> ProfileOptionsResponse:
    """Return stable profile identifiers without duplicating them in the HTML."""

    try:
        data = yaml.safe_load(settings.company_profile_path.read_text(encoding="utf-8"))
        return ProfileOptionsResponse(
            departments=data["departments"],
            job_families=data["job_families"],
            employment_types=data["employment_types"],
        )
    except (OSError, KeyError, TypeError, ValidationError, yaml.YAMLError) as error:
        raise HTTPException(status_code=500, detail=f"invalid company profile: {error}") from error
