"""Name, date of birth, and the 18th birthday."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from waerhouse.profile import Profile, ProfileError, load_profile, parse_profile, public_view, save_profile


def test_age_turns_18_on_the_birthday():
    today = date(2026, 5, 10)
    adult = Profile("Ada", date(2008, 5, 10))
    minor = Profile("Bea", date(2008, 5, 11))
    assert adult.age(today) == 18
    assert minor.age(today) == 17
    leap = Profile("Cora", date(2008, 2, 29))
    assert leap.age(date(2026, 2, 28)) == 17
    assert leap.age(date(2026, 3, 1)) == 18
    assert parse_profile("Ada", date(1906, 11, 19), today=date(2026, 11, 19)).age(date(2026, 11, 19)) == 120
    with pytest.raises(ProfileError):
        parse_profile("Ada", date(1905, 11, 19), today=date(2026, 11, 19))


def test_is_adult_uses_today():
    today = date.today()
    try:
        born_today = today.replace(year=today.year - 18)
    except ValueError:
        born_today = date(today.year - 18, 3, 1)
    assert Profile("Ada", born_today).is_adult
    tomorrow = today + timedelta(days=1)
    try:
        born_tomorrow = tomorrow.replace(year=tomorrow.year - 18)
    except ValueError:
        born_tomorrow = date(tomorrow.year - 18, 3, 1)
    younger = Profile("Bea", born_tomorrow)
    assert younger.age(today) == 17
    assert younger.is_adult is False


def test_invalid_name_and_dob_and_round_trip(tmp_path):
    with pytest.raises(ProfileError) as bad_name:
        parse_profile("  ", "1990-01-01")
    assert str(bad_name.value) == "invalid_name"
    with pytest.raises(ProfileError):
        parse_profile("A" * 41, "1990-01-01")
    with pytest.raises(ProfileError) as bad_dob:
        parse_profile("Ada", "1990-13-40")
    assert str(bad_dob.value) == "invalid_dob"
    with pytest.raises(ProfileError):
        parse_profile("Ada", "not-a-date")
    profile = parse_profile(" Ada ", "1990-06-15")
    assert profile.name == "Ada"
    save_profile(tmp_path, profile)
    loaded = load_profile(tmp_path)
    assert loaded == profile
    view = public_view(loaded)
    assert view == {"name": "Ada", "is_adult": True, "onboarded": True}
    assert "dob" not in view
    text = (tmp_path / "profile.json").read_text(encoding="utf-8")
    assert "1990-06-15" in text
    assert public_view(None)["onboarded"] is False
