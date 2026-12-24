"""One image/video generation in its own process.

torch's HIP/CUDA context cannot be released inside a running process, and two ROCm runtimes
(torch here, Ollama's runner for the check model) on one GPU is a driver-fault suspect. So the
pipeline loads, generates and exits here; the GPU context dies with the process before the next
model loads.

Protocol: `python -m waerhouse.localgen.worker`, one JSON request on stdin
{kind, prompt, aspect, seconds, out}; the media bytes go to `out`; one JSON line goes to stdout:
{ok, mode, label, reason, error_type, error, oom}. A clip in several parts is one request with "chain": the parts run
one after the other on the loaded model, and the worker writes "WAERHOUSE-PART done/total" after each.
"""

from __future__ import annotations

import json
import sys

RESULT_PREFIX = "WAERHOUSE-RESULT "


def _emit(payload: dict) -> None:
    sys.stdout.write(RESULT_PREFIX + json.dumps(payload) + "\n")
    sys.stdout.flush()


def run(request: dict) -> dict:
    from waerhouse.localgen import engine as eng

    if request.get("kind") in ("audio", "music", "listen", "voice", "lipsync"):
        return _run_audio(request, eng)
    eng.IN_WORKER = True
    hint = request.get("real_free_gb")
    if isinstance(hint, (int, float)) and hint >= 0:
        eng.REAL_FREE_HINT = float(hint)  # the parent's system-wide reading; torch's own can be wrong
    if isinstance(request.get("gen"), dict) and request["gen"]:
        from waerhouse.localgen import gen_settings

        gen_settings.WORKER_GEN.clear()
        gen_settings.WORKER_GEN.update({k: v for k, v in request["gen"].items() if k in gen_settings.GEN_KEYS})
    if request.get("workdir"):
        eng.WORKDIR = str(request["workdir"])
    engine = eng.LocalMediaEngine()
    try:
        if request.get("kind") == "video":
            segment = None
            if request.get("frames") or request.get("init_frame"):
                init = b""
                if request.get("init_frame"):
                    with open(request["init_frame"], "rb") as handle:
                        init = handle.read()
                segment = eng.Segment(
                    frames=int(request.get("frames") or 0), init_frame=init,
                    strength=float(request.get("chain_strength") or 0.75),
                )
            chain = None
            if isinstance(request.get("chain"), dict) and request["chain"].get("frames"):
                spec = request["chain"]
                first = b""
                if spec.get("first_frame"):
                    with open(spec["first_frame"], "rb") as handle:
                        first = handle.read()
                chain = eng.Chain(frames=list(spec["frames"]), first_frame=first,
                                  strength=float(spec.get("strength") or 0.88))

                def tell(done: int, total: int) -> None:  # the parent shows "part 2 of 3 is done"
                    sys.stdout.write(f"{eng.PART_PREFIX}{done}/{total}\n")
                    sys.stdout.flush()

                eng.PART_HOOK = tell
            data = engine.generate_video(
                request.get("prompt") or "", seconds=int(request.get("seconds") or 6),
                aspect=request.get("aspect") or "", allow_download=False, segment=segment,
                **({"chain": chain} if chain is not None else {}),
            )
        else:
            source = b""
            if request.get("source"):
                with open(request["source"], "rb") as handle:
                    source = handle.read()
            extra = {"source": source, "edit": request.get("edit") or {}} if source else {}
            data = engine.generate_image(request.get("prompt") or "", aspect=request.get("aspect") or "",
                                         allow_download=False, **extra)
        with open(request["out"], "wb") as handle:
            handle.write(data)
        return {"ok": True, "mode": engine.last_mode, "label": engine.last_mode_label, "reason": engine.mode_reason,
                "note": getattr(engine, "last_note", "") or ""}
    except BaseException as exc:  # reported to the parent, which re-raises the right type
        import traceback

        from waerhouse.gpu_errors import is_gpu_failure

        return {
            "trace": traceback.format_exc()[-1800:],
            "ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc)[:600],
            "oom": eng.is_oom(exc),
            "gpu": is_gpu_failure(exc),
            "repo": getattr(exc, "repo", ""),
            "size_gb": getattr(exc, "size_gb", 0),
        }
    finally:
        try:
            engine.unload()
        except Exception:
            pass


def _error_result(exc: BaseException, eng) -> dict:
    import traceback

    from waerhouse.gpu_errors import is_gpu_failure

    return {
        "trace": traceback.format_exc()[-1800:],
        "ok": False,
        "error_type": type(exc).__name__,
        "error": str(exc)[:600],
        "oom": eng.is_oom(exc),
        "gpu": is_gpu_failure(exc),
        "repo": getattr(exc, "repo", ""),
        "size_gb": getattr(exc, "size_gb", 0),
    }


def _run_audio(request: dict, eng) -> dict:
    """Adding sound to a clip: its own models, no image or video pipeline."""
    eng.IN_WORKER = True
    try:
        if request.get("kind") == "listen":
            from waerhouse.localgen.listen_run import run_listen

            return run_listen(request)
        if request.get("kind") == "music":
            from waerhouse.localgen.music_run import run_music

            return run_music(request)
        if request.get("kind") == "voice":
            from waerhouse.localgen.voice_run import run_voice

            return run_voice(request)
        if request.get("kind") == "lipsync":
            from waerhouse.localgen.lipsync_run import run_lipsync

            return run_lipsync(request)
        from waerhouse.features import video_to_audio_enabled

        if not video_to_audio_enabled():
            raise RuntimeError("Video-to-audio is not available in this build.")
        from waerhouse.localgen.audio_run import run_audio

        return run_audio(request)
    except BaseException as exc:  # reported to the parent, which re-raises the right type
        return _error_result(exc, eng)


def main() -> int:
    from waerhouse.winproc import install_hidden_defaults

    install_hidden_defaults()  # any console program a library starts in here stays hidden
    try:
        request = json.loads(sys.stdin.read() or "{}")
    except Exception:
        _emit({"ok": False, "error_type": "BadRequest", "error": "bad request"})
        return 2
    result = run(request)
    _emit(result)
    return 0 if result.get("ok") else 1


def hard_exit(code: int) -> None:
    """Leave now. torch's HIP/CUDA teardown at interpreter exit can hang for minutes; the result
    is already written and flushed, and the parent waits for the process, not for its cleanup."""
    import logging
    import os

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:
            pass
    try:
        logging.shutdown()
    except Exception:
        pass
    os._exit(int(code))


if __name__ == "__main__":
    hard_exit(main())
