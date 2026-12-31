"""Tiny attribute-style config loader (replaces OmegaConf for the one YAML the video encoder reads)."""
from pathlib import Path


class Cfg(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value


def _wrap(value):
    if isinstance(value, dict):
        return Cfg({k: _wrap(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_wrap(v) for v in value]
    return value


def load_cfg(path) -> Cfg:
    import yaml

    return _wrap(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
