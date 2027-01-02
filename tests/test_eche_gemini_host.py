"""Tests for Gemini provider support in Waerhouse's embedded Eche host."""

from __future__ import annotations

from waerhouse.eche.runtime import waerhouse_eche_settings as helper
from waerhouse.eche.settings_client import RESTART_KEYS
from waerhouse.ui.eche_panel import _BACKEND_NAMES


def test_waerhouse_eche_host_supports_gemini():
    assert helper._MODEL_SLOTS["gemini"] == "gemini"
    assert helper._SLOT_SECRETS["gemini"] == "gemini_api_key"
    assert "gemini_model" in RESTART_KEYS
    assert "gemini_api_key" in RESTART_KEYS
    assert _BACKEND_NAMES["gemini"] == "Gemini"
