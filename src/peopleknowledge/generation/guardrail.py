"""Guardrail: a wrong calculation or an invented figure is never shown.

A small model asked a question the documents do not answer sometimes invents
a figure from its own memory (gold question Q006: "35 000 euros brut par an",
with four unrelated sources cited), and on a calculation it tends to copy the
document's worked example (60 % question answered with the 80 % example).
The prompt asks it not to, but a prompt is a request, not a guarantee. These
checks are the guarantee, applied by the APPLICATION before the employee sees
anything:

1. every calculation the model lists in ``calculations`` is recomputed and its
   inputs checked (evaluation/calculations.py); one failure blocks the answer;
2. when the question states a percentage, the answer must not reuse the figures
   of a worked example written for another percentage (unless a verified
   calculation proves them): the copied-example case, which the model does NOT
   declare as a calculation;
3. every number of the answer must appear in what the model was given (the
   sources, the question, the date), be the sum of two of those numbers
   (24 + 2 = 26 days), or be the result of a VERIFIED calculation (or its
   usual rounding): the same rule as the evaluation's "unsupported numbers".

A blocked answer is replaced by a short safe message with status ``not_found``
and no cited document. The model's real answer is kept in ``Guardrail``
(and in the answer history), so the evaluation judges what the MODEL wrote,
not the safe message: a blocked answer still counts as a failure of the model.

Limits: a wrong figure that happens to be a sum of two source numbers
(48 + 24 = 72) passes; a calculation can be right with the wrong rule.
Gold questions catch those.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..evaluation.calculations import (
    CalculationCheck,
    check_calculations,
    copied_example_numbers,
    verified_numbers_text,
)
from ..evaluation.generation_eval import unsupported_numbers
from ..language import detect_language
from .models import AnswerStatus, GeneratedAnswer

SAFE_MESSAGES = {
    "fr": "Je n'ai pas trouvé d'information fiable sur ce point dans les documents RH.",
    "en": "I could not find reliable information on this point in the HR documents.",
}


class Guardrail(BaseModel):
    """Why an answer was blocked, and what the model had written."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    reason: Literal["unsupported_numbers", "wrong_calculation", "copied_example"]
    unsupported_numbers: list[str] = Field(default_factory=list)
    calculation_problems: list[str] = Field(default_factory=list)
    copied_example_numbers: list[str] = Field(default_factory=list)
    original_status: AnswerStatus
    original_answer: str
    original_citations: list[str] = Field(default_factory=list)


def check_answer_calculations(
    answer: GeneratedAnswer, *, prompt_text: str, question: str
) -> list[CalculationCheck]:
    return check_calculations(
        ((c.expression, c.result) for c in answer.calculations),
        prompt_text=prompt_text,
        question=question,
    )


def guard_answer(
    answer: GeneratedAnswer, *, prompt_text: str, question: str
) -> tuple[GeneratedAnswer, Guardrail | None]:
    """The answer to show, and the guardrail record when it had to be blocked.

    ``prompt_text`` is everything the model was given in the user message.
    """

    checks = check_answer_calculations(answer, prompt_text=prompt_text, question=question)
    wrong = [f"{c.expression} = {c.result} : {c.problem}" for c in checks if not c.verified]
    proven = verified_numbers_text(checks)
    example = copied_example_numbers(answer.answer, prompt_text=prompt_text, question=question)
    copied = [] if wrong else [n for n in example if n not in proven.split()]
    invented = (
        [] if wrong or copied else unsupported_numbers(answer.answer, f"{prompt_text}\n{proven}")
    )
    if not wrong and not copied and not invented:
        return answer, None
    safe = GeneratedAnswer(
        status="not_found",
        answer=SAFE_MESSAGES[detect_language(question) or "fr"],
        citations=[],
    )
    if wrong:
        reason = "wrong_calculation"
    elif copied:
        reason = "copied_example"
    else:
        reason = "unsupported_numbers"
    return safe, Guardrail(
        reason=reason,
        unsupported_numbers=invented,
        calculation_problems=wrong,
        copied_example_numbers=copied,
        original_status=answer.status,
        original_answer=answer.answer,
        original_citations=list(answer.citations),
    )
