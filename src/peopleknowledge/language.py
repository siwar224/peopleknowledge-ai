"""Which language a short text is written in: French or English.

The assistant's users write in French, but the instructions given to the model
are in English, and a small model sometimes answers in English. This detector
is shared by the prompt (to name the answer language explicitly) and by the
evaluation (to flag an answer in the wrong language).

It is a word count, not a model: frequent function words of each language,
plus French accented letters. Words that exist in both languages ("information",
"documents", "a", "on") are left out on purpose. Good enough to tell a French
sentence from an English one; ``None`` when there is nothing to decide on.
"""

from __future__ import annotations

import re
from typing import Literal

Language = Literal["fr", "en"]
LANGUAGE_NAMES: dict[Language, str] = {"fr": "French", "en": "English"}

_FRENCH = frozenset(
    """
    le la les des du de un une et est sont pour dans avec pas ne vous votre vos je mon ma mes
    il elle ils nous qui que quel quelle quels quelles combien peut peux puis jours jour au aux
    sur ce cette ces ou par doit être avoir mais si leur leurs très aussi après avant chez
    d l j n qu c sans selon jusqu lors
    """.split()
)
_ENGLISH = frozenset(
    """
    the is are of and to for in with not you your i my it this that which what how many can
    do does did be been have has there no any will should must would could per week days
    provided available contain contains about from at by or if than then they their our
    """.split()
)
_ACCENTED = re.compile(r"[àâçéèêëîïôûùüÿœæ]")
_WORD = re.compile(r"[a-zàâçéèêëîïôûùüÿœæ]+")


def detect_language(text: str) -> Language | None:
    """"fr", "en", or None when the text gives no clear sign either way."""

    lowered = text.lower()
    words = _WORD.findall(lowered)
    french = sum(word in _FRENCH for word in words) + len(_ACCENTED.findall(lowered))
    english = sum(word in _ENGLISH for word in words)
    if french == english:
        return None
    return "fr" if french > english else "en"
