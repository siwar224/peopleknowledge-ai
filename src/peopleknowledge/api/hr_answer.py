"""Private answer contract for the HR backend."""

from typing import Annotated
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from ..config import Settings, get_settings
from ..evaluation.gold import UserContext
from ..generation.models import AnswerStatus
from .answer import AnswerRequest, GenerationService, get_generation_service, run_answer
from .document_access import accessible_versions, get_document_access
from .hr_auth import HRTokenClaims, require_hr_token
from .search import SearchService, get_search_service

router = APIRouter(prefix="/api/v1", tags=["HR integration"])


class HRAnswerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=2, max_length=1000)
    ]
    user_context: UserContext = Field(default_factory=UserContext)


class HRAnswerCitation(BaseModel):
    document_id: str
    section: str
    title: str
    version: str
    pages: list[int]


class HRAnswerResponse(BaseModel):
    request_id: UUID
    status: AnswerStatus
    answer: str
    citations: list[HRAnswerCitation]


@router.post(
    "/answer",
    responses={
        401: {"description": "Missing or invalid HR bearer token"},
        503: {"description": "Token verifier, access policy, retrieval, or generation unavailable"},
    },
)
def answer_for_hr(
    body: HRAnswerRequest,
    claims: Annotated[HRTokenClaims, Depends(require_hr_token)],
    access: Annotated[dict[str, str], Depends(get_document_access)],
    search: Annotated[SearchService, Depends(get_search_service)],
    generation: Annotated[GenerationService, Depends(get_generation_service)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> HRAnswerResponse:
    """Return a grounded answer and citations for an authenticated HR backend request."""
    try:
        result = run_answer(
            AnswerRequest(question=body.question, user_context=body.user_context),
            search,
            generation,
            settings,
            history=None,
            allowed_versions=accessible_versions(access, claims.document_scopes),
        )
    except HTTPException as error:
        if error.status_code in (502, 503):
            raise HTTPException(status_code=503, detail="Answer service unavailable.") from error
        raise

    return HRAnswerResponse(
        request_id=uuid4(),
        status=result.status,
        answer=result.answer,
        citations=[
            HRAnswerCitation(
                document_id=citation.source.document_id,
                section=citation.source.section,
                title=citation.title,
                version=citation.version,
                pages=citation.pages,
            )
            for citation in result.citations
        ],
    )
