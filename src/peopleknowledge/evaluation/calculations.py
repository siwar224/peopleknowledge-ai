"""Verify, outside the model, the calculations the model says it made.

A small model is weak at arithmetic and tends to COPY a worked example instead
of applying it (60 % question answered with the document's 80 % example). So
the model must list every computation in its answer's ``calculations`` field
({"expression": "24 * 60 / 100", "result": "14.4"}), and the application
checks each one before the answer is shown:

1. Arithmetic: the expression is recomputed here. Only numbers, + - * / and
   parentheses are accepted (parsed with ``ast``, never ``eval``); a result
   counts as right if it equals the value or one of its usual roundings
   (nearest whole or half, half below or above, one or two decimals).
2. Inputs: every number of the expression must come from what the model was
   given (sources, question, date), possibly as a percentage (60 -> 0.6), or be
   a unit constant (100 for percentages, 12 months, 2 halves, 1).
3. The employee's own value: when the question states a percentage ("à 60 %"),
   a calculation must not use another percentage written in the prompt (the
   "80 %" of a worked example), as 80 or as 0.8. This is what catches a copied
   example: "24 * 80 / 100" is correct arithmetic, but not for 60 %.

What it cannot prove: that the right RULE was applied. Gold questions with an
expected result cover that.

Verified results (and their roundings) are then accepted by the "unsupported
numbers" check, so a correct computed figure (14,4) is no longer mistaken for
an invented one.
"""

from __future__ import annotations

import ast
import math
import operator
import re
from collections.abc import Iterable

from pydantic import BaseModel

from .key_facts import extract_numbers

UNIT_CONSTANTS = (100.0, 12.0, 2.0, 1.0)  # percent, months per year, halves, one
_MAX_LENGTH = 200
_MAX_NODES = 60
_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_PERCENT = re.compile(r"(\d+(?:[.,]\d+)?)\s*%")
_RESULT_NUMBER = re.compile(r"-?\d+(?:[.,]\d+)?")


class CalculationCheck(BaseModel):
    expression: str
    result: str
    recomputed: float | None = None
    verified: bool = False
    problem: str | None = None  # short French explanation for the dashboard


class _Refused(ValueError):
    """The expression is not plain arithmetic, or cannot be computed."""


def _prepare(expression: str) -> str:
    text = expression.replace("×", "*").replace("÷", "/").replace("−", "-")
    text = re.sub(r"(?<=\d)[   ](?=\d{3}\b)", "", text)  # 1 500 -> 1500
    text = re.sub(r"(\d),(\d)", r"\1.\2", text)  # 1,6 -> 1.6
    return _PERCENT.sub(r"(\1/100)", text)  # 60 % -> (60/100)


def _evaluate(node: ast.AST, operands: list[float]) -> float:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body, operands)
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        value = float(node.value)
        if not math.isfinite(value) or abs(value) > 1e9:
            raise _Refused("nombre hors limites")
        operands.append(value)
        return value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd):
        value = _evaluate(node.operand, operands)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        left = _evaluate(node.left, operands)
        right = _evaluate(node.right, operands)
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise _Refused("division par zéro")
        return _OPERATORS[type(node.op)](left, right)
    raise _Refused("expression non arithmétique")


def _roundings(value: float) -> list[float]:
    # the nearest whole or half, the half below or above (half-day rules), 1-2 decimals;
    # NOT a whole number up or down (14.4 -> 15 would hide a wrong result)
    return [
        value,
        round(value),
        round(value * 2) / 2,
        math.floor(value * 2) / 2,
        math.ceil(value * 2) / 2,
        round(value, 1),
        round(value, 2),
    ]


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(0.005, 1e-6 * abs(b))


def _as_float(number: str) -> float | None:
    try:
        return float(number)
    except ValueError:
        return None  # a clock time such as "8:30"


def _given_values(text: str) -> list[float]:
    return [v for v in (_as_float(n) for n in extract_numbers(text)) if v is not None]


def _question_percents(question: str) -> list[float]:
    return [float(match.replace(",", ".")) for match in _PERCENT.findall(question)]


def check_calculation(
    expression: str, result: str, *, prompt_text: str, question: str
) -> CalculationCheck:
    """One calculation: arithmetic, inputs, and the employee's own percentage."""

    check = CalculationCheck(expression=expression, result=result)
    if len(expression) > _MAX_LENGTH:
        return check.model_copy(update={"problem": "expression trop longue"})
    try:
        tree = ast.parse(_prepare(expression), mode="eval")
        if sum(1 for _ in ast.walk(tree)) > _MAX_NODES:
            raise _Refused("expression trop longue")
        operands: list[float] = []
        value = _evaluate(tree, operands)
    except (SyntaxError, _Refused) as error:
        reason = str(error) if isinstance(error, _Refused) else "expression illisible"
        return check.model_copy(update={"problem": reason})

    check = check.model_copy(update={"recomputed": round(value, 6)})
    stated = _RESULT_NUMBER.search(re.sub(r"(?<=\d)[   ](?=\d{3}\b)", "", result))
    if stated is None:
        return check.model_copy(update={"problem": "résultat sans nombre"})
    stated_value = float(stated.group().replace(",", "."))
    if not any(_close(stated_value, candidate) for candidate in _roundings(value)):
        return check.model_copy(
            update={"problem": f"résultat faux : le calcul donne {round(value, 4):g}"}
        )

    given = _given_values(prompt_text)
    allowed = [*given, *(g / 100 for g in given), *UNIT_CONSTANTS]
    foreign = [o for o in operands if not any(_close(abs(o), a) for a in allowed)]
    if foreign:
        names = ", ".join(f"{o:g}" for o in foreign)
        return check.model_copy(
            update={"problem": f"valeur(s) absente(s) des sources et de la question : {names}"}
        )

    wanted = _question_percents(question)
    if wanted:
        # a percentage written in the prompt ("80 %" in a worked example), used as is
        # (80) or as a fraction (0.8), that is not the employee's own percentage
        written = _question_percents(prompt_text)
        used = [
            p
            for o in operands
            for p in written
            if _close(o, p) or _close(o, p / 100)
        ]
        other = [p for p in used if not any(_close(p, w) for w in wanted)]
        if other:
            return check.model_copy(
                update={
                    "problem": f"pourcentage {other[0]:g} % utilisé au lieu de celui de la "
                    f"question ({', '.join(f'{w:g} %' for w in wanted)})"
                }
            )
    return check.model_copy(update={"verified": True})


def check_calculations(
    calculations: Iterable[tuple[str, str]], *, prompt_text: str, question: str
) -> list[CalculationCheck]:
    return [
        check_calculation(expression, result, prompt_text=prompt_text, question=question)
        for expression, result in calculations
    ]


_SENTENCE_END = re.compile(r"(?<=[.!?;])\s+|\n+")


def copied_example_numbers(answer: str, *, prompt_text: str, question: str) -> list[str]:
    """Numbers of the answer that only exist in a worked example written for ANOTHER
    percentage than the one the question states.

    The real failure: asked "à 60 %", the model answered "1,6 jour par mois, soit
    19,2 jours" - the figures of the document's "un collaborateur à 80 % acquiert
    1,6 jour par mois, soit 19,2 jours" example - without declaring any
    calculation. Those figures ARE in the sources, so the other checks let them
    through. Numbers of that sentence that also appear elsewhere in the prompt
    (e.g. a full-time base) are not counted.
    """

    wanted = _question_percents(question)
    if not wanted:
        return []
    sentences = [s for s in _SENTENCE_END.split(prompt_text) if s.strip()]
    example_numbers: set[str] = set()
    for index, sentence in enumerate(sentences):
        others = [p for p in _question_percents(sentence) if not any(_close(p, w) for w in wanted)]
        if not others:
            continue
        elsewhere = extract_numbers(" ".join(sentences[:index] + sentences[index + 1 :]))
        example_numbers |= extract_numbers(sentence) - elsewhere
    return sorted(extract_numbers(answer) & example_numbers, key=lambda n: (len(n), n))


def verified_numbers_text(checks: Iterable[CalculationCheck]) -> str:
    """The values proven by verified calculations (and their roundings), as text,
    to add to what the "unsupported numbers" check accepts."""

    values: list[str] = []
    for check in checks:
        if check.verified and check.recomputed is not None:
            values.extend(f"{v:g}" for v in _roundings(check.recomputed))
    return " ".join(values)
