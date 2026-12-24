"""Character age band for media prompts, taken from the user's age.

The band is never under 25. A minor or a missing profile raises: media is
already refused for those profiles before a prompt is built.
"""

from __future__ import annotations


def character_age_band(user_age) -> tuple[int, int]:
    """(low, high) for people drawn in a media prompt.

    18–29 → (25, 30); 30–39 → (30, 39); 40–49 → (40, 49);
    50–59 → (50, 59); 60 or older → (60, 69).
    """
    if user_age is None or isinstance(user_age, bool):
        raise ValueError("missing profile")
    try:
        age = int(user_age)
    except (TypeError, ValueError):
        raise ValueError("missing profile") from None
    if age < 18:
        raise ValueError("minor")
    if age < 30:
        low, high = 25, 30
    elif age < 40:
        low, high = 30, 39
    elif age < 50:
        low, high = 40, 49
    elif age < 60:
        low, high = 50, 59
    else:
        low, high = 60, 69
    # Hard floor. The brackets already sit at or above 25.
    if low < 25:
        low = 25
    if high < low:
        high = low
    return low, high
