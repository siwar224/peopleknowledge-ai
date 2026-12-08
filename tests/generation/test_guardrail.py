"""Tests of the guardrail that never shows a figure absent from the sources."""

from peopleknowledge.generation.guardrail import SAFE_MESSAGES, guard_answer
from peopleknowledge.generation.models import GeneratedAnswer

PROMPT = (
    "REFERENCE DATE: 2026-11-04\n"
    "SOURCES\n--- SOURCE [S1] ---\nLe salaire est versé par virement le dernier jour ouvré.\n"
    "Droit de base 24 jours, +2 jours d'ancienneté. Délai de 48 h.\n"
    "EMPLOYEE QUESTION\nQuel est le salaire d'un Software Engineer chez NovaTech ?"
)


def test_the_real_q006_hallucination_is_blocked() -> None:
    invented = GeneratedAnswer(
        status="complete",
        answer="Le salaire d'un Software Engineer chez NovaTech est de 35 000 euros brut par an.",
        citations=["S1", "S2"],
    )

    shown, guardrail = guard_answer(
        invented, prompt_text=PROMPT, question="Quel est le salaire d'un Software Engineer ?"
    )

    assert shown.status == "not_found" and shown.citations == []
    assert shown.answer == SAFE_MESSAGES["fr"]
    assert "35" not in shown.answer
    # the model's answer is kept for the evaluation
    assert guardrail.unsupported_numbers == ["35000"]
    assert guardrail.original_status == "complete"
    assert guardrail.original_answer == invented.answer
    assert guardrail.original_citations == ["S1", "S2"]


def test_figures_from_the_sources_and_their_sums_are_shown() -> None:
    answer = GeneratedAnswer(
        status="complete",
        answer="Vous avez 24 jours, 26 avec l'ancienneté ; prévenez sous 48 h.",
        citations=["S1"],
    )

    shown, guardrail = guard_answer(answer, prompt_text=PROMPT, question="Combien de jours ?")

    assert guardrail is None and shown is answer


def test_an_answer_without_figures_is_shown() -> None:
    answer = GeneratedAnswer(
        status="not_found", answer="Les documents RH ne contiennent pas cette information."
    )

    assert guard_answer(answer, prompt_text=PROMPT, question="Quel salaire ?")[1] is None


def test_the_safe_message_follows_the_question_language() -> None:
    invented = GeneratedAnswer(status="complete", answer="It is 35000 per year.", citations=["S1"])

    shown, _ = guard_answer(
        invented, prompt_text=PROMPT, question="What is the salary of a software engineer?"
    )

    assert shown.answer == SAFE_MESSAGES["en"]


PART_TIME_PROMPT = (
    "SOURCES: Un collaborateur à temps plein acquiert 2 jours par mois, soit 24 jours. "
    "Par exemple, un collaborateur à 80 % acquiert 1,6 jour par mois, soit 19,2 jours par an.\n"
    "EMPLOYEE QUESTION: Je travaille à 60 %, combien de jours de congé ai-je par an ?"
)
PART_TIME_QUESTION = "Je travaille à 60 %, combien de jours de congé ai-je par an ?"


def test_a_verified_calculation_is_shown_with_its_computed_figures() -> None:
    answer = GeneratedAnswer.model_validate(
        {
            "status": "complete",
            "answer": (
                "À 60 %, vous avez 1,2 jour par mois, soit 14,4 jours par an (14,5 dans NovaHR)."
            ),
            "citations": ["S1"],
            "calculations": [
                {"expression": "2 * 60 / 100", "result": "1.2"},
                {"expression": "24 * 60 / 100", "result": 14.4},  # a number, not a string
            ],
        }
    )

    shown, guardrail = guard_answer(
        answer, prompt_text=PART_TIME_PROMPT, question=PART_TIME_QUESTION
    )

    # 1,2 / 14,4 / 14,5 are in no source, but proven by the verified calculations
    assert guardrail is None and shown is answer


def test_the_copied_80_percent_example_is_blocked() -> None:
    answer = GeneratedAnswer.model_validate(
        {
            "status": "complete",
            "answer": "Vous acquérez 1,6 jour par mois, soit 19,2 jours par an.",
            "citations": ["S1"],
            "calculations": [{"expression": "24 * 80 / 100", "result": "19.2"}],
        }
    )

    shown, guardrail = guard_answer(
        answer, prompt_text=PART_TIME_PROMPT, question=PART_TIME_QUESTION
    )

    assert shown.status == "not_found" and "19" not in shown.answer
    assert guardrail.reason == "wrong_calculation"
    assert "pourcentage 80 %" in guardrail.calculation_problems[0]


def test_a_computed_figure_without_its_calculation_is_still_blocked() -> None:
    # 14,4 written in the answer but no calculation declared: nothing proves it
    answer = GeneratedAnswer(
        status="complete", answer="Vous avez 14,4 jours par an.", citations=["S1"]
    )

    _, guardrail = guard_answer(answer, prompt_text=PART_TIME_PROMPT, question=PART_TIME_QUESTION)

    assert guardrail.reason == "unsupported_numbers"
    assert guardrail.unsupported_numbers == ["14.4"]


def test_the_real_60_percent_failure_without_any_declared_calculation_is_blocked() -> None:
    # the answer the model really gave: the 80 % example's figures, no calculation listed
    answer = GeneratedAnswer(
        status="complete",
        answer=(
            "Vous acquérez 1,6 jour(s) ouvré(s) de congé par mois de travail, "
            "soit 19,2 jour(s) ouvré(s) par an de congé complète."
        ),
        citations=["S1"],
    )

    shown, guardrail = guard_answer(
        answer, prompt_text=PART_TIME_PROMPT, question=PART_TIME_QUESTION
    )

    assert shown.status == "not_found"
    assert guardrail.reason == "copied_example"
    assert guardrail.copied_example_numbers == ["1.6", "19.2"]


def test_the_examples_figures_are_fine_when_the_question_is_about_that_percentage() -> None:
    answer = GeneratedAnswer(
        status="complete", answer="À 80 %, vous avez 19,2 jours par an.", citations=["S1"]
    )

    _, guardrail = guard_answer(
        answer,
        prompt_text=PART_TIME_PROMPT.replace("60 %", "80 %"),
        question=PART_TIME_QUESTION.replace("60 %", "80 %"),
    )

    assert guardrail is None
