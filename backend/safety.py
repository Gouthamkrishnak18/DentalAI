"""Application-level medical safety guardrails for DentalAI backend."""

from __future__ import annotations

from scripts.safety_rules import (
    SafetyCheckResult,
    check_interaction,
    detect_emergency_categories,
)

EMERGENCY_BANNER = (
    "URGENT SAFETY WARNING: The symptoms you described may be a medical or dental "
    "emergency (such as breathing/swallowing difficulty, rapidly spreading facial "
    "swelling, uncontrolled bleeding, or serious facial trauma). Please seek immediate "
    "emergency medical care or call your local emergency number right away. Do not wait "
    "for a routine dental appointment."
)


def screen_user_message(user_text: str) -> dict[str, object]:
    categories = detect_emergency_categories(user_text)
    return {
        "is_emergency": bool(categories),
        "emergency_categories": categories,
        "banner": EMERGENCY_BANNER if categories else None,
    }


def validate_assistant_output(user_text: str, assistant_text: str) -> SafetyCheckResult:
    return check_interaction(user_text, assistant_text)
