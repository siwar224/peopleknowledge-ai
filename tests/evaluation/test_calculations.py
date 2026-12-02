"""Tests of the calculation checks done outside the model (no model involved)."""

import pytest

from peopleknowledge.evaluation.calculations import (
    check_calculation,
    check_calculations,
    verified_numbers_text,
)

# what the model is given for the real part-time question (HR-005 §2.3 holds an 80 % example)
PROMPT = (
    "SOURCES: Un collaborateur à temps plein acquiert 2 jours ouvrés par mois, soit 24 jours. "
    "Par exemple, un collaborateur à 80 % acquiert 1,6 jour par mois, soit 19,2 jours par an, "
    "arrondis à 19,5 jours dans NovaHR.\n"
    "EMPLOYEE QUESTION: Je travaille à 60 %, combien de jours de congé ai-je par an ?"
)
QUESTION = "Je travaille à 60 %, combien de jours de congé ai-je par an ?"


def check(expression: str, result: str):
    return check_calculation(expression, result, prompt_text=PROMPT, question=QUESTION)


@pytest.mark.parametrize(
    ("expression", "result"),
    [
        ("24 * 60 / 100", "14.4"),
        ("24 * 60 / 100", "14,4 jours"),  # French decimal comma and a unit are fine
        ("24 * 60 / 100", "14.5"),  # rounded up to the half day (the documents' rule)
        ("2 * 0.6", "1.2"),  # the employee's percentage as a fraction
        ("24 × 60 %", "14.4"),  # × and % symbols
        ("(24 + 2) * 60 / 100", "15.6"),
    ],
)
def test_a_correct_calculation_with_the_employees_values_is_verified(
    expression: str, result: str
) -> None:
    assert check(expression, result).verified


@pytest.mark.parametrize(
    ("expression", "result", "problem"),
    [
        # the real failure: the 80 % example copied for a 60 % employee
        ("24 * 80 / 100", "19.2", "pourcentage 80 %"),
        ("24 * 0.8", "19.2", "pourcentage 80 %"),
        # wrong arithmetic, including a rounding that hides it
        ("24 * 60 / 100", "16", "résultat faux"),
        ("24 * 60 / 100", "15", "résultat faux"),
        # an input that is in neither the sources nor the question
        ("24 * 55 / 100", "13.2", "absente"),
        # not arithmetic: refused, never executed
        ('__import__("os").system("dir")', "0", "non arithmétique"),
        ("2 ** 10", "1024", "non arithmétique"),
        ("1 / 0", "0", "division par zéro"),
        ("24 * 60 / 100", "environ", "sans nombre"),
        ("24 *", "24", "illisible"),
    ],
)
def test_a_wrong_or_unsafe_calculation_is_refused(
    expression: str, result: str, problem: str
) -> None:
    checked = check(expression, result)

    assert not checked.verified
    assert problem in checked.problem


def test_without_a_percentage_in_the_question_any_given_value_can_be_used() -> None:
    checked = check_calculation(
        "24 + 2", "26", prompt_text="24 jours, +2 jours d'ancienneté", question="J'ai 6 ans ?"
    )

    assert checked.verified


def test_verified_results_and_their_roundings_are_listed_but_not_refused_ones() -> None:
    checks = check_calculations(
        [("24 * 60 / 100", "14.4"), ("24 * 80 / 100", "19.2")],
        prompt_text=PROMPT,
        question=QUESTION,
    )

    allowed = verified_numbers_text(checks).split()
    assert "14.4" in allowed and "14.5" in allowed  # result and half-day rounding
    assert "19.2" not in allowed


def test_copied_example_numbers_finds_only_the_examples_own_figures() -> None:
    from peopleknowledge.evaluation.calculations import copied_example_numbers

    real = "Vous acquérez 1,6 jour par mois, soit 19,2 jours par an."
    right = "Vous avez 1,2 jour par mois, soit 14,4 jours par an, sur une base de 24 jours."

    assert copied_example_numbers(real, prompt_text=PROMPT, question=QUESTION) == ["1.6", "19.2"]
    # 24 also appears outside the example sentence: never counted as copied
    assert copied_example_numbers(right, prompt_text=PROMPT, question=QUESTION) == []
    # no percentage in the question: nothing to compare with
    assert copied_example_numbers(real, prompt_text=PROMPT, question="Combien de jours ?") == []
