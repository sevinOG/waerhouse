"""WSL preflight and argv. No real wsl.exe."""

from __future__ import annotations

from types import SimpleNamespace

from waerhouse.lab.wsl import parse_wsl_list, preflight, train_argv, wslpath


def _utf16(text: str) -> bytes:
    return text.encode("utf-16-le")


def test_preflight_parses_utf16_list():
    raw = _utf16("  NAME      STATE           VERSION\n* Ubuntu    Running         2\n")
    rows = parse_wsl_list(raw)
    assert rows[0]["name"] == "Ubuntu"
    assert rows[0]["default"] is True
    assert rows[0]["version"] == "2"

    def run(argv, shell=False):
        assert shell is False
        if argv[1:3] == ["-l", "-v"]:
            return SimpleNamespace(stdout=raw, stderr=b"")
        if "wslpath" in argv:
            return SimpleNamespace(stdout=b"/mnt/c/waerhouse/lab/wsl_peft.py\n", stderr=b"")
        assert "--probe" in argv
        assert "bash" not in argv
        assert "-c" not in argv
        return SimpleNamespace(stdout=b"gpu=1\n", stderr=b"")

    checked = preflight("", run=run, which="wsl.exe")
    assert checked["ok"] is True
    assert checked["distro"] == "Ubuntu"


def test_missing_distro_and_failed_gpu_are_plain(tmp_path):
    listing = _utf16("  NAME STATE VERSION\n* Ubuntu Running 2\n")

    def run(argv, shell=False):
        assert shell is False
        if argv[1:3] == ["-l", "-v"]:
            return SimpleNamespace(stdout=listing, stderr=b"")
        if "wslpath" in argv:
            return SimpleNamespace(stdout=b"/mnt/driver.py\n", stderr=b"")
        return SimpleNamespace(stdout=b"gpu=0\n", stderr=b"")

    missing = preflight("Nope", run=run, which="wsl.exe")
    assert missing["ok"] is False
    assert "not a WSL distro" in missing["reason"]
    failed = preflight("Ubuntu", run=run, which="wsl.exe")
    assert failed["ok"] is False
    assert "GPU" in failed["reason"] or "peft" in failed["reason"]
    none = preflight("", run=run, which="")
    assert none["ok"] is False and "wsl.exe" in none["reason"]


def test_wslpath_and_train_argv_have_no_bash():
    seen = []

    def run(argv, shell=False):
        assert shell is False
        seen.append(list(argv))
        return SimpleNamespace(stdout=b"/mnt/c/data/set.jsonl\n", stderr=b"")

    linux = wslpath(r"C:\data\set.jsonl", "Ubuntu", run)
    assert linux == "/mnt/c/data/set.jsonl"
    assert seen[0][:5] == ["wsl.exe", "-d", "Ubuntu", "--", "wslpath"]
    argv = train_argv(
        "Ubuntu", "/mnt/driver.py",
        base="/mnt/base", dataset=linux, out="/mnt/out",
        hparams={"epochs": 1, "lr": 1e-5, "batch": 1, "ubatch": 1, "ctx": 256, "rank": 8, "warmup": 0,
                 "modules": ["attention", "ffn"]},
    )
    assert argv[0] == "wsl.exe"
    assert "bash" not in argv
    assert "-c" not in argv
    assert "--base" in argv and "--data" in argv
