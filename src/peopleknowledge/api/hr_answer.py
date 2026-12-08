"""Private answer contract for the HR backend."""

from typing import Annotated
from uuid import UUID, uuid4

import yaml
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from ..config import Settings, get_settings
from ..evaluation.gold import UserContext
from ..generation.models import AnswerStatus
from ..retrieval.profile_filter import ProfileVocabulary
from .answer import AnswerRequest, GenerationService, get_generation_service, run_answer
from .document_access import DocumentAccess, applicable_policy_scope, get_document_access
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
    access: Annotated[DocumentAccess, Depends(get_document_access)],
    search: Annotated[SearchService, Depends(get_search_service)],
    generation: Annotated[GenerationService, Depends(get_generation_service)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> HRAnswerResponse:
    """Return a grounded answer and citations for an authenticated HR backend request."""
    employment_type = None
    if claims.contract_type:
        try:
            vocabulary = search.retriever.vocabulary or ProfileVocabulary.from_file(
                settings.company_profile_path
            )
            employment_type = vocabulary.resolve("employment_type", claims.contract_type)
        except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as error:
            raise HTTPException(status_code=503, detail="Employee contract catalog unavailable.") from error
    versions, exclusions = applicable_policy_scope(access, claims.document_scopes, employment_type)
    ask = AnswerRequest(
        question=body.question,
        user_context=body.user_context.model_copy(update={"employment_type": employment_type}),
    )
    try:
        result = run_answer(
            ask,
            search,
            generation,
            settings,
            history=None,
            allowed_versions=versions,
            excluded_sections=exclusions,
            effective_on=ask.reference_date,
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
