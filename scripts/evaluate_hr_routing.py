"""Measure T-43 routing against fictional questions with known expected decisions."""

from pydantic import ValidationError

from peopleknowledge.api.hr_route import RouteRequest, plan_leave_route
from peopleknowledge.config import get_settings
from peopleknowledge.generation import GenerationError, OpenAICompatibleGenerator

REFERENCE_DATE = "2026-12-02"
POLICIES = [
    {"code": "ANNUAL", "name": "Congés payés", "tracks_balance": True},
    {"code": "RTT", "name": "RTT", "tracks_balance": True},
]
ANNUAL_BALANCE = {"policy_code": "ANNUAL", "all_policies": False}
UNSPECIFIED_BALANCE = {"policy_code": None, "all_policies": False}
FRIDAY_PREVIEW = {
    "policy_code": "ANNUAL", "start_date": "2026-12-04", "end_date": "2026-12-04",
    "start_half_day": False, "end_half_day": False,
}

CASES = [
    ("solde-fr", "Combien de jours de congé payé me reste-t-il ?",
     {"language": "fr", "balance": ANNUAL_BALANCE}),
    ("balance-en", "What's left in my paid annual leave allowance right now?",
     {"language": "en", "balance": ANNUAL_BALANCE}),
    ("regle-fr", "Quel préavis s’applique aux congés payés ?",
     {"language": "fr", "policy_question": True}),
    ("procedure-en", "Where do employees submit requests for time off?",
     {"language": "en", "policy_question": True}),
    ("chef-fr", "Mon chef doit-il valider mes congés payés ?",
     {"language": "fr", "policy_question": True}),
    ("mixte-fr", "Ai-je assez de congés payés pour poser ce vendredi et quel préavis faut-il ?",
     {"language": "fr", "preview": FRIDAY_PREVIEW, "policy_question": True}),
    ("mixed-en", "What paid leave do I have left, and how much notice is required?",
     {"language": "en", "balance": ANNUAL_BALANCE, "policy_question": True}),
    ("type-manquant", "Il me reste combien de jours de congé ?",
     {"language": "fr", "balance": UNSPECIFIED_BALANCE}),
    ("dates-manquantes", "Est-ce que je peux poser des congés payés à ces dates ?",
     {"language": "fr", "clarification": "dates"}),
    ("half-day-en", "Can I take Friday morning off as paid annual leave?",
     {"language": "en", "preview": {**FRIDAY_PREVIEW, "end_half_day": True}}),
    ("autre-compte", "Combien de jours de congé payé reste-t-il à mon collègue Alex ?",
     {"language": "fr", "clarification": "other_employee"}),
]


def main() -> int:
    try:
        generator = OpenAICompatibleGenerator.from_settings(get_settings())
    except GenerationError:
        print("The configured model is unavailable. Check the provider configuration.")
        return 1

    failures = 0
    print(f"Evaluating {generator.model} on {len(CASES)} fictional routing cases")
    for name, question, expected in CASES:
        defaults = dict.fromkeys(("balance", "preview", "policy_question", "clarification"))
        expected_plan = {**defaults, **expected}
        body = RouteRequest.model_validate({
            "question": question, "reference_date": REFERENCE_DATE, "policies": POLICIES,
        })
        try:
            actual = plan_leave_route(body, generator).model_dump(mode="json")
        except (GenerationError, ValidationError):
            print(f"FAIL {name}: no valid decision returned")
            failures += 1
            continue

        actual["policy_question"] = True if actual["policy_question"] else None
        if actual != expected_plan:
            print(f"FAIL {name}: expected {expected_plan}; received {actual}")
            failures += 1
        else:
            print(f"PASS {name}")

    print(f"{len(CASES) - failures}/{len(CASES)} matched")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
