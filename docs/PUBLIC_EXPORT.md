# Waerhouse Public Build & Export Guide

## Feature Switch Design (`waerhouse/features.py`)

Waerhouse itself ships without any trading code; external apps plug in via the generic
extension registry (`waerhouse/extensions.py`).

Public builds exclude only:
- Hero's GGUF model download tool and host download endpoints (`waerhouse/runtime/download.py`, `waerhouse/runtime/gguf_tool.py`).
- Video-to-audio (`waerhouse/localgen/v2a/`, `waerhouse/localgen/audio_run.py`).
- Model weights and personal dev launchers.

## Extension Hook (`waerhouse/extensions.py`)

External apps register via Python entry points (`waerhouse.extensions`) or local manifests/plugins
in `<WAERHOUSE_HOME>/extensions/` (or `WAERHOUSE_EXTENSIONS_DIR`).
