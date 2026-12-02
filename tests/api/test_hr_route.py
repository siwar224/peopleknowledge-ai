from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from peopleknowledge.api.hr_route import LeaveRoute, RouteRequest, plan_leave_route
from peopleknowledge.generation import OpenAICompatibleGenerator


BALANCE = {"policy_code": "ANNUAL", "all_policies": False}
PREVIEW = {"policy_code": "ANNUAL", "start_date": "2026-12-07", "end_date": "2026-12-07"}


def plan(question: str, draft: dict, *, multiple_policies: bool = True) -> LeaveRoute:
    policies = [{"code": "ANNUAL", "name": "Congés payés", "tracks_balance": True}]
    if multiple_policies:
        policies.append({"code": "RTT", "name": "RTT", "tracks_balance": True})
    request = RouteRequest.model_validate({
        "question": question, "reference_date": "2026-12-02", "policies": policies,
    })
    model = Mock(spec=OpenAICompatibleGenerator)
    model.complete_json.return_value = draft
    return plan_leave_route(request, model)


def test_missing_dates_clarification_discards_an_incomplete_preview() -> None:
    decision = LeaveRoute.model_validate({
        "language": "fr",
        "preview": {"policy_code": "ANNUAL", "start_date": None, "end_date": None},
        "policy_question": "Quel préavis faut-il respecter ?",
        "clarification": "dates",
    })

    assert decision.clarification == "dates"
    assert decision.preview is None
    assert decision.balance is None
    assert decision.policy_question == "Quel préavis faut-il respecter ?"


def test_missing_dates_clarification_does_not_hide_unexpected_preview_fields() -> None:
    with pytest.raises(ValidationError) as failure:
        LeaveRoute.model_validate({
            "language": "fr",
            "preview": {"start_date": None, "end_date": None, "employee_id": "other-employee"},
            "clarification": "dates",
        })

    assert any(error["loc"] == ("preview", "employee_id") for error in failure.value.errors())


@pytest.mark.parametrize(("question", "needs_balance"), [
    ("Ai-je suffisamment de congés payés pour lundi et qui doit approuver ?", False),
    ("Ai-je assez de congés payés pour lundi et quel est mon solde actuel ?", True),
])
def test_preview_drops_overlapping_balance_only_in_a_sufficiency_question(
    question: str, needs_balance: bool,
) -> None:
    decision = plan(question, {"language": "fr", "balance": BALANCE, "preview": PREVIEW})

    assert (decision.balance is not None) == needs_balance
    assert decision.preview is not None


@pytest.mark.parametrize("multiple_policies", [True, False])
def test_unresolved_balance_and_leave_type_clarification_become_one_action(
    multiple_policies: bool,
) -> None:
    decision = plan("Quel solde de congé me reste-t-il ?", {
        "language": "fr", "balance": {"policy_code": None, "all_policies": False},
        "clarification": "leave_type",
    }, multiple_policies=multiple_policies)

    if multiple_policies:
        assert decision.clarification is None
        assert decision.balance is not None
        assert decision.balance.policy_code is None
        assert decision.balance.all_policies is False
    else:
        assert decision.clarification == "leave_type"
        assert decision.balance is None


@pytest.mark.parametrize(("question", "expected_flags"), [
    ("Could I take paid leave on Monday morning?", (False, True)),
    ("Puis-je prendre lundi après-midi en congé payé ?", (True, False)),
    ("Puis-je prendre une demi-journée de congé payé lundi ?", None),
])
def test_same_day_conflicting_flags_use_an_explicit_day_part_or_ask(
    question: str, expected_flags: tuple[bool, bool] | None,
) -> None:
    decision = plan(question, {
        "language": "fr", "preview": {**PREVIEW, "start_half_day": True, "end_half_day": True},
    })

    if expected_flags is None:
        assert decision.preview is None
        assert decision.clarification == "day_part"
    else:
        assert decision.preview is not None
        assert (decision.preview.start_half_day, decision.preview.end_half_day) == expected_flags
