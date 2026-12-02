"""Make the answer's status agree with what its text says.

A small model fills the JSON fields separately: it can write "the documents do
not contain this information" in ``answer`` and still put ``complete`` in
``status`` (gold question Q006). The application then shows a "complete"
answer that says nothing, and the evaluation counts a refusal as an answer.

Rule, applied only to a ``complete`` answer whose text says that information
is missing:

- the missing part is the employee's profile ("your department is not
  provided"): ``partial``, as the prompt asks;
- the text gives no figure at all: it is only a refusal, so ``not_found``
  (citations cleared, as the prompt asks for not_found);
- otherwise it answers something and says what is missing: ``partial``.

Detection is a list of French and English phrases, not a model: it can miss an
unusual wording, it never touches an answer that does not say information is
missing.
"""

from __future__ import annotations

import re

from .models import AnswerStatus, GeneratedAnswer

# Phrases about MISSING INFORMATION only. A rule that says "no" ("le télétravail
# n'est pas autorisé le lundi", "remote work is not available to interns") is an
# answer, so plain negations are deliberately not matched.
_MISSING_INFORMATION = re.compile(
    r"|".join(
        [
            # French
            r"\b(?:documents?|sources?|textes?|politiques?)(?: rh)? (?:\w+ )?ne (?:\w+ )?"
            r"(?:contien\w*|précis\w*|mentionn\w*|fourni\w*|indiqu\w*|trait\w*|abord\w*)"
            r" (?:pas|aucun\w*)",
            r"\b(?:information|indication|précision|donnée)s? (?:\w+ )?"
            r"(?:ne figure\w* pas|introuvable|indisponible|non disponible)",
            r"\bn['’](?:est|sont) pas (?:précisé|mentionné|indiqué|disponible|fourni|renseigné)",
            r"\bpas d['’](?:information|indication|précision)",
            r"\baucun\w* (?:information|indication|précision|mention|donnée)",
            r"\bnon (?:précisé|fourni|renseigné|mentionné|indiqué)",
            # English
            r"\b(?:documents?|sources?|text) (?:\w+ )?(?:do|does|did) not"
            r" (?:contain|mention|specify|provide)",
            r"\bnot (?:provided|specified|mentioned|found)\b",
            r"\bno (?:information|mention|details?)\b",
            r"\bcannot (?:find|answer)",
        ]
    ),
    re.IGNORECASE,
)
# "votre département n'est pas renseigné": the EMPLOYEE's detail is missing, not the rule
# ("le salaire de ce poste" is about the subject, so it does not count).
_PROFILE_WORDS = re.compile(
    r"\b(?:votre|vos|your) (?:\w+ )?(?:département|department|poste|job|contrat|contract"
    r"|période d['’]essai|probation|ancienneté|seniority|profil|profile)",
    re.IGNORECASE,
)
_DIGIT = re.compile(r"\d")


def says_information_is_missing(text: str) -> bool:
    return bool(_MISSING_INFORMATION.search(text))


def reconcile_status(answer: GeneratedAnswer) -> tuple[GeneratedAnswer, AnswerStatus | None]:
    """The answer with a status that matches its text, and the status the model
    gave if it was changed (None when nothing changed)."""

    if answer.status != "complete" or not says_information_is_missing(answer.answer):
        return answer, None
    if _PROFILE_WORDS.search(answer.answer) or _DIGIT.search(answer.answer):
        return answer.model_copy(update={"status": "partial"}), "complete"
    return answer.model_copy(update={"status": "not_found", "citations": []}), "complete"
