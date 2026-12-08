"""Tests of the status / text consistency correction (no model involved)."""

import pytest

from peopleknowledge.generation.consistency import reconcile_status, says_information_is_missing
from peopleknowledge.generation.models import GeneratedAnswer


def answer(text: str, status: str = "complete", citations=("S1",)) -> GeneratedAnswer:
    return GeneratedAnswer(status=status, answer=text, citations=list(citations))


@pytest.mark.parametrize(
    "text",
    [
        # the real Q006 answer
        "The salary of a Software Engineer at NovaTech is not provided in the sources.",
        "Les documents RH ne contiennent pas cette information.",
        "Les sources ne précisent pas le salaire de ce poste.",
        "Cette information n'est pas précisée dans les documents.",
        "Aucune information sur les salaires n'est disponible.",
    ],
)
def test_a_complete_refusal_becomes_not_found_without_citations(text: str) -> None:
    fixed, original = reconcile_status(answer(text))

    assert says_information_is_missing(text)
    assert original == "complete"
    assert fixed.status == "not_found" and fixed.citations == []
    assert fixed.answer == text  # the text itself is never changed


@pytest.mark.parametrize(
    "text",
    [
        # real correct answers of the corpus: a rule that says "no" is still an answer
        "Non, le télétravail n'est pas autorisé le lundi.",
        "Vous acquérez 2 jours ouvrés de congé par mois, soit 24 jours par an.",
        "Remote work is not available to interns.",
        "Le stage ne donne pas droit à des congés payés.",
        "La demande doit être validée par le manager, le head of department et l'équipe RH.",
    ],
)
def test_real_answers_are_never_touched(text: str) -> None:
    fixed, original = reconcile_status(answer(text))

    assert original is None and fixed.status == "complete"


def test_an_answer_that_gives_figures_and_names_what_is_missing_becomes_partial() -> None:
    text = "Le délai est de 10 jours ouvrés ; les documents ne précisent pas qui valide."

    fixed, original = reconcile_status(answer(text))

    assert (fixed.status, original) == ("partial", "complete")
    assert fixed.citations == ["S1"]


def test_a_missing_profile_value_gives_partial_not_not_found() -> None:
    text = "Votre département n'est pas renseigné : la règle dépend du département."

    assert reconcile_status(answer(text))[0].status == "partial"


@pytest.mark.parametrize("status", ["partial", "not_found"])
def test_only_complete_answers_are_corrected(status: str) -> None:
    citations = () if status == "not_found" else ("S1",)
    text = "Les documents RH ne contiennent pas cette information."

    fixed, original = reconcile_status(answer(text, status, citations))

    assert original is None and fixed.status == status
