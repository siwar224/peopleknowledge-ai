"""Answer history: every answer produced by the API is kept, for evaluation.

Each call of POST /api/answer appends ONE line to a local JSONL file
(``datasets/evaluation/answer_history.jsonl`` by default, not versioned): the
request, the full response (answer, citations, retrieved chunks, evaluation,
timings) or the generation error. Nothing is ever rewritten or deleted, so the
evaluation dashboard (GET /dashboard) can show every run of every question.

- GET /api/history: the saved entries, newest first, filterable by origin
  ("assistant" = the employee page, "dashboard" = runs started from the
  dashboard, "script" = scripts/evaluate_generation.py) and by gold question.
"""

from __future__ import annotations

import json
import threading
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field, ValidationError

from ..config import Settings, get_settings
from ..evaluation.gold import UserContext

Origin = Literal["assistant", "dashboard", "script", "pipeline"]


class HistoryRequest(BaseModel):
    """What was asked, with the settings that change the answer."""

    question: str
    user_context: UserContext = Field(default_factory=UserContext)
    reference_date: date
    limit: int
    include_archived: bool


class HistoryEntry(BaseModel):
    id: str
    created_at: datetime
    origin: Origin
    gold_id: str | None = None  # given by the caller or matched from the question text
    request: HistoryRequest
    outcome: Literal["answered", "error"]
    error: str | None = None
    response: dict[str, Any] | None = None  # the AnswerResponse, as returned to the caller


class AnswerHistory:
    """Append-only JSONL store, safe for the API's threads."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()

    def append(
        self,
        *,
        origin: Origin,
        gold_id: str | None,
        request: HistoryRequest,
        response: BaseModel | None = None,
        error: str | None = None,
    ) -> HistoryEntry:
        entry = HistoryEntry(
            id=uuid.uuid4().hex,
            created_at=datetime.now().astimezone(),
            origin=origin,
            gold_id=gold_id,
            request=request,
            outcome="error" if response is None else "answered",
            error=error,
            response=None if response is None else response.model_dump(mode="json"),
        )
        line = entry.model_dump_json() + "\n"
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line)
        return entry

    def entries(self) -> list[HistoryEntry]:
        """All valid entries, oldest first. A damaged line is skipped, not fatal."""

        with self.lock:
            if not self.path.exists():
                return []
            lines = self.path.read_text(encoding="utf-8").splitlines()
        entries = []
        for line in lines:
            if not line.strip():
                continue
            try:
                entries.append(HistoryEntry.model_validate(json.loads(line)))
            except (ValueError, ValidationError):
                continue
        return entries


_history_lock = threading.Lock()


def get_answer_history(
    request: Request, settings: Annotated[Settings, Depends(get_settings)]
) -> AnswerHistory:
    with _history_lock:
        history = getattr(request.app.state, "answer_history", None)
        if history is None or history.path != settings.answer_history_path:
            history = AnswerHistory(settings.answer_history_path)
            request.app.state.answer_history = history
        return history


router = APIRouter(prefix="/api", tags=["history"])


@router.get("/history")
def answer_history(
    history: Annotated[AnswerHistory, Depends(get_answer_history)],
    origin: Origin | None = None,
    gold_id: Annotated[str | None, Query(pattern=r"^Q\d{3}$")] = None,
    limit: Annotated[int, Query(ge=1, le=5000)] = 1000,
) -> list[HistoryEntry]:
    """Saved answers, newest first."""

    try:
        entries = history.entries()
    except OSError as error:
        raise HTTPException(status_code=500, detail=f"answer history: {error}") from error
    selected = [
        entry
        for entry in reversed(entries)
        if (origin is None or entry.origin == origin)
        and (gold_id is None or entry.gold_id == gold_id)
    ]
    return selected[:limit]
