"""Tests of the French / English detector shared by the prompt and the evaluation."""

import pytest

from peopleknowledge.language import detect_language


@pytest.mark.parametrize(
    "text",
    [
        "Quel est le salaire d'un Software Engineer chez NovaTech ?",
        "Je suis en période d'essai, est-ce que je peux poser des jours de congé ?",
        # French with English job titles inside
        "La demande doit être validée par le manager, le head of department et l'équipe RH.",
        "Les documents RH ne contiennent pas cette information.",
    ],
)
def test_french_texts(text: str) -> None:
    assert detect_language(text) == "fr"


@pytest.mark.parametrize(
    "text",
    [
        # the real Q006 answer (English answer to a French question)
        "The salary of a Software Engineer at NovaTech is not provided in the sources.",
        "You should submit your request for two weeks of vacation at least 3 days before.",
    ],
)
def test_english_texts(text: str) -> None:
    assert detect_language(text) == "en"


@pytest.mark.parametrize("text", ["Lundi", "", "48 h", "NovaHR"])
def test_too_short_or_neutral_texts_are_undecided(text: str) -> None:
    assert detect_language(text) is None
