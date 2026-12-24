"""Local user profile. The date of birth stays in the app data folder.

It is not logged and it is not included in API responses.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path


class ProfileError(ValueError):
    """The name or date of birth cannot be stored. The message has no date."""


@dataclass(frozen=True)
class Profile:
    name: str
    dob: date

    def age(self, today: date | None = None) -> int:
        """Whole years. A birthday later in the year has not happened yet."""
        today = today or date.today()
        years = today.year - self.dob.year
        if (today.month, today.day) < (self.dob.month, self.dob.day):
            years -= 1
        return years

    @property
    def is_adult(self) -> bool:
        return self.age() >= 18


def parse_name(value) -> str:
    if not isinstance(value, str):
        raise ProfileError("invalid_name")
    name = value.strip()
    if not name or len(name) > 40:
        raise ProfileError("invalid_name")
    return name


def parse_dob(value, today: date | None = None) -> date:
    """A real calendar date, not in the future, and not more than 120 years ago."""
    today = today or date.today()
    if isinstance(value, datetime):
        dob = value.date()
    elif isinstance(value, date):
        dob = value
    elif isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value.strip()):
        try:
            dob = date.fromisoformat(value.strip())
        except ValueError:
            raise ProfileError("invalid_dob") from None
    else:
        raise ProfileError("invalid_dob")
    if dob > today or _age(dob, today) > 120:
        raise ProfileError("invalid_dob")
    return dob


def parse_profile(name, dob, today: date | None = None) -> Profile:
    return Profile(parse_name(name), parse_dob(dob, today))


def _age(dob: date, today: date) -> int:
    years = today.year - dob.year
    if (today.month, today.day) < (dob.month, dob.day):
        years -= 1
    return years


def public_view(profile: Profile | None) -> dict:
    """API shape. The date of birth is not part of it."""
    if profile is None:
        return {"name": "", "is_adult": False, "onboarded": False}
    return {"name": profile.name, "is_adult": bool(profile.is_adult), "onboarded": True}


def profile_path(home: str | Path) -> Path:
    return Path(home) / "profile.json"


def load_profile(home: str | Path) -> Profile | None:
    path = profile_path(home)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    try:
        return parse_profile(data.get("name"), data.get("dob"))
    except ProfileError:
        return None


def save_profile(home: str | Path, profile: Profile) -> None:
    """Atomic replace. The file is the only place the date of birth is written."""
    path = profile_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"name": profile.name, "dob": profile.dob.isoformat()}
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, text.encode("utf-8"))
        os.fsync(fd)
    except Exception:
        os.close(fd)
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    os.close(fd)
    os.replace(tmp, path)
