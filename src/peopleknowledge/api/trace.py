"""Trace of one answer: what each step of the RAG pipeline did, with which model, how long.

Every POST /api/answer records the same 9 steps, in order:

    question -> embedding -> retrieval -> context -> prompt -> generation
             -> verification -> evaluation -> answer

The trace is part of the answer (``AnswerResponse.trace``), so it is saved in
the answer history and any past run can be replayed. Each step is also
BROADCAST as soon as it is done (``LIVE_FEED``), whatever page asked the
question: the live pipeline page (GET /pipeline) listens to GET
/api/pipeline/live and shows the questions asked on the employee page as they
are processed.
"""

from __future__ import annotations

import queue
import threading
import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field

StepId = Literal[
    "question",
    "embedding",
    "retrieval",
    "context",
    "prompt",
    "generation",
    "verification",
    "evaluation",
    "answer",
]
STEP_ORDER: list[StepId] = [
    "question",
    "embedding",
    "retrieval",
    "context",
    "prompt",
    "generation",
    "verification",
    "evaluation",
    "answer",
]


class PipelineStep(BaseModel):
    id: StepId
    label: str  # French, for the page
    component: str  # what did the work: "bge-m3 (Sentence Transformers)", "Qdrant local"...
    model: str | None = None  # the AI model used by this step, None for plain code
    status: Literal["done", "blocked", "error"] = "done"
    ms: int = 0
    summary: str = ""  # one French sentence
    details: dict[str, Any] = Field(default_factory=dict)


class LiveFeed:
    """In-memory broadcast of pipeline events to every open live page.

    Each listener gets its own queue; a slow or closed page never blocks an
    answer (a full queue just drops events for that page)."""

    def __init__(self, max_events: int = 500) -> None:
        self._listeners: list[queue.Queue[dict[str, Any]]] = []
        self._lock = threading.Lock()
        self._max_events = max_events

    def subscribe(self) -> queue.Queue[dict[str, Any]]:
        listener: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=self._max_events)
        with self._lock:
            self._listeners.append(listener)
        return listener

    def unsubscribe(self, listener: queue.Queue[dict[str, Any]]) -> None:
        with self._lock:
            if listener in self._listeners:
                self._listeners.remove(listener)

    def publish(self, event: dict[str, Any]) -> None:
        with self._lock:
            listeners = list(self._listeners)
        for listener in listeners:
            try:
                listener.put_nowait(event)
            except queue.Full:
                pass

    @property
    def listeners(self) -> int:
        with self._lock:
            return len(self._listeners)


LIVE_FEED = LiveFeed()


class Tracer:
    """Collects the steps of one run and broadcasts them (run id, step by step)."""

    def __init__(
        self, *, question: str, origin: str, feed: LiveFeed | None = LIVE_FEED
    ) -> None:
        self.run = uuid.uuid4().hex
        self.feed = feed
        self.steps: list[PipelineStep] = []
        self.emit({"type": "start", "question": question, "origin": origin})

    def emit(self, event: dict[str, Any]) -> None:
        if self.feed is not None:
            self.feed.publish({**event, "run": self.run})

    def start(self, step: StepId) -> float:
        self.emit({"type": "running", "step": step})
        return time.perf_counter()

    def done(self, step: PipelineStep, started: float | None = None) -> PipelineStep:
        if self.feed is None:
            return step
        if started is not None and not step.ms:
            step = step.model_copy(update={"ms": int((time.perf_counter() - started) * 1000)})
        self.steps.append(step)
        self.emit({"type": "step", "step": step.model_dump(mode="json")})
        return step


class TimingEmbedder:
    """Wraps the embedding model for one request, to time the question's embedding
    apart from the vector search and keep a preview of the vector."""

    def __init__(self, embedder: Any) -> None:
        self._embedder = embedder
        self.ms = 0
        self.vector: list[float] = []

    def embed_query(self, text: str) -> list[float]:
        started = time.perf_counter()
        vector = self._embedder.embed_query(text)
        self.ms += int((time.perf_counter() - started) * 1000)
        self.vector = list(vector)
        return vector

    def __getattr__(self, name: str) -> Any:  # name, dimension, embed_documents...
        return getattr(self._embedder, name)
