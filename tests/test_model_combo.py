"""Model dropdowns rebuild from live lists; a saved missing model stays marked, not silently swapped."""

from __future__ import annotations

from waerhouse.ui.model_combo import MISSING_SUFFIX, current_model, fill_model_combo, ModelComboBox


def test_fill_drops_stale_names_and_marks_a_saved_missing_selection(qtbot):
    box = ModelComboBox()
    qtbot.addWidget(box)
    fill_model_combo(box, ["old-ollama-tag", "keep-me"], "old-ollama-tag")
    assert box.findText("old-ollama-tag") >= 0
    # Refresh after the old tag is gone: it must not remain as a regular item.
    fill_model_combo(box, ["keep-me", "new-one"], "old-ollama-tag")
    assert [box.itemText(i) for i in range(box.count())] == ["keep-me", "new-one", "old-ollama-tag" + MISSING_SUFFIX]
    assert current_model(box) == "old-ollama-tag"
    assert box.findText("old-ollama-tag" + MISSING_SUFFIX) >= 0
    assert box.text() == "old-ollama-tag"
    # A later refresh still does not keep yesterday's extra names.
    fill_model_combo(box, ["keep-me"], "keep-me")
    assert [box.itemText(i) for i in range(box.count())] == ["keep-me"]
    assert current_model(box) == "keep-me"


def test_text_helpers_round_trip_a_typed_value(qtbot):
    box = ModelComboBox()
    qtbot.addWidget(box)
    box.setText("qwen-test")
    assert box.text() == "qwen-test"
    fill_model_combo(box, ["alpha", "beta"], "qwen-test")
    assert box.text() == "qwen-test"
    assert box.findText("qwen-test" + MISSING_SUFFIX) >= 0
