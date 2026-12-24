"""Wan returns a numpy array, not a list (the `if not frames` crash); child programs stay hidden.

No GPU and no real generation: fake pipelines, a stand-in process, small synthetic frames.
"""

from __future__ import annotations

import io
import os
import subprocess
import sys
import types

import pytest
from tests.check_runtime_fakes import install_llama_check_fakes

np = pytest.importorskip("numpy")
from PIL import Image  # noqa: E402

from tests.test_check_fallback import _png  # noqa: E402
from tests.test_check_operating import CHAT, _ctx, _world  # noqa: E402
from tests.test_worker_lifecycle import HEAD, RESULT, Spy, _engine  # noqa: E402
from waerhouse import winproc  # noqa: E402
from waerhouse.localgen import engine as eng  # noqa: E402
from waerhouse.localgen import worker  # noqa: E402

pytest_plugins = ["tests.test_worker_lifecycle"]

F, H, W = 5, 32, 32


def _gradient(float_range=True):
    arr = np.zeros((F, H, W, 3), dtype=np.float32)
    for i in range(F):
        arr[i, :, :, 0] = i / (F - 1)
        arr[i, :, :, 1] = np.linspace(0, 1, W)[None, :]
    return arr if float_range else (arr * 255).astype(np.uint8)


def _pil():
    return [Image.new("RGB", (W, H), (i * 40, 90, 200)) for i in range(F)]


SHAPES = {
    "list of PIL images": lambda: _pil(),
    "numpy [F,H,W,C] float 0-1": lambda: _gradient(),
    "numpy [B,F,H,W,C] float 0-1 (what Wan returns)": lambda: _gradient()[None],
    "numpy uint8 [F,H,W,C]": lambda: _gradient(False),
    "list holding the batched array": lambda: [_gradient()[None]],
    "nested batch of PIL lists": lambda: [_pil()],
    "list of float HxWxC arrays": lambda: list(_gradient()),
}


@pytest.mark.parametrize("name", list(SHAPES))
def test_every_frame_shape_becomes_a_plain_list_without_testing_truth(name):
    frames = eng._frame_list(SHAPES[name]())
    assert isinstance(frames, list) and len(frames) == F
    for frame in frames:
        arr = eng._as_array(frame)
        if arr is not None:
            assert arr.dtype == np.uint8 and arr.shape == (H, W, 3)
    assert eng._frame_list(None) == [] and eng._frame_list([]) == []
    assert eng._frame_list(np.zeros((0, H, W, 3), dtype=np.float32)) == []


def test_float_frames_are_scaled_to_0_255():
    frames = eng._frame_list(_gradient())
    assert frames[-1][:, :, 0].max() == 255 and frames[0][:, :, 0].max() == 0


class _Pipe:
    def __init__(self, frames=None, images=None):
        self.out = types.SimpleNamespace(frames=frames, images=images)

    def __call__(self, **kwargs):
        return self.out


@pytest.mark.parametrize("name", list(SHAPES))
def test_a_video_pipeline_result_goes_through_post_processing_to_an_mp4(name, monkeypatch):
    from waerhouse.safety.frames import find_ffmpeg

    if not find_ffmpeg():
        pytest.skip("no ffmpeg")
    mp4 = eng.LocalMediaEngine()._invoke(_Pipe(frames=SHAPES[name]()), "video", {"kind": "video", "fps": 8}, "a boat", "")
    assert mp4[4:8] == b"ftyp" and len(mp4) > 500


def test_an_empty_array_is_a_clear_error_not_a_numpy_traceback():
    with pytest.raises(RuntimeError, match="no frames"):
        eng.LocalMediaEngine()._invoke(_Pipe(frames=np.zeros((0, H, W, 3), dtype=np.float32)), "video", {"kind": "video"}, "x", "")
    with pytest.raises(RuntimeError, match="no image"):
        eng.LocalMediaEngine()._invoke(_Pipe(images=np.zeros((0, H, W, 3))), "image", {"kind": "image"}, "x", "")


def test_array_images_become_a_png():
    batch = (np.random.default_rng(1).random((1, H, W, 3))).astype(np.float32)
    png = eng.LocalMediaEngine()._invoke(_Pipe(images=batch), "image", {"kind": "image"}, "x", "")
    assert Image.open(io.BytesIO(png)).size == (W, H)
    png = eng.LocalMediaEngine()._invoke(_Pipe(images=_pil()), "image", {"kind": "image"}, "x", "")
    assert png[:4] == b"\x89PNG"


def test_wan_output_flows_through_the_whole_check_path(monkeypatch):
    """pipeline array -> mp4 -> review frames -> the (mock) vision check -> allowed."""
    from tests.check_runtime_fakes import install_llama_check_fakes
    from waerhouse.safety.frames import find_ffmpeg
    from waerhouse.safety.generate import check_output
    from waerhouse.safety.output_check import bind_check_context, reset_check_context

    install_llama_check_fakes(monkeypatch)

    if not find_ffmpeg():
        pytest.skip("no ffmpeg")
    mp4 = eng.LocalMediaEngine()._invoke(_Pipe(frames=_gradient()[None]), "video", {"kind": "video", "fps": 8}, "a boat", "")
    session = _world({CHAT: "NO\nadult"})
    token = bind_check_context(_ctx(session))
    try:
        assert check_output(mp4, "video/mp4", source="local-diffusers") == ""
    finally:
        reset_check_context(token)
    assert [m for t, m, _b in session.log if t == "completions"]  # frames really reached the checker
    # and a block on a frame still blocks the video
    session = _world({CHAT: "YES\napparent minor"})
    token = bind_check_context(_ctx(session))
    try:
        assert check_output(mp4, "video/mp4", source="local-diffusers") == "age-vision-yes"
    finally:
        reset_check_context(token)


# --- hidden console windows ------------------------------------------------------------------------------------


class FakePopen:
    seen = []

    def __init__(self, args, bufsize=-1, executable=None, stdin=None, stdout=None, stderr=None, **kwargs):
        FakePopen.seen.append(dict(kwargs))


@pytest.fixture
def win_constants(monkeypatch):
    class Info:
        dwFlags = 0
        wShowWindow = 5

    monkeypatch.setattr(subprocess, "STARTUPINFO", Info, raising=False)
    monkeypatch.setattr(subprocess, "STARTF_USESHOWWINDOW", 1, raising=False)
    monkeypatch.setattr(subprocess, "SW_HIDE", 0, raising=False)
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    FakePopen.seen = []


def test_every_subprocess_gets_no_window_by_default_on_windows(win_constants):
    class P(FakePopen):
        pass

    assert winproc.install_hidden_defaults(P, nt=True) is True
    P(["ffmpeg"])
    kw = P.seen[-1]
    assert kw["creationflags"] & 0x08000000 and kw["startupinfo"].dwFlags & 1 and kw["startupinfo"].wShowWindow == 0
    P(["x"], creationflags=0x10)  # asks for its own console: respected
    assert not P.seen[-1]["creationflags"] & 0x08000000
    P(["x"], creationflags=0x200)  # other flags are kept
    assert P.seen[-1]["creationflags"] == 0x200 | 0x08000000
    assert winproc.install_hidden_defaults(P, nt=True) is True and len(P.seen) == 3  # idempotent, no double wrap
    P(["x"])
    assert P.seen[-1]["creationflags"] == 0x08000000


def test_nothing_is_patched_off_windows():
    class P(FakePopen):
        pass

    assert winproc.install_hidden_defaults(P, nt=False) is False


def test_the_worker_and_the_app_install_the_hidden_defaults(monkeypatch):
    calls = []
    monkeypatch.setattr(winproc, "install_hidden_defaults", lambda *a, **k: calls.append("x") or True)
    monkeypatch.setattr(sys, "stdin", io.StringIO("not json"))
    assert worker.main() == 2 and calls == ["x"]
    import waerhouse.__main__ as entry

    monkeypatch.setattr(entry, "_screenshot_onboarding", lambda path: 0)
    assert entry.main(["--screenshot-onboarding", "x.png"]) == 0 and calls == ["x", "x"]


class FakeApi:
    def __init__(self, ok=True):
        self.ok, self.log = ok, []

    def create_job(self):
        self.log.append("create")
        return 99

    def set_kill_on_close(self, handle):
        self.log.append("limit")
        return self.ok

    def assign(self, handle, proc):
        self.log.append("assign")
        return True

    def close(self, handle):
        self.log.append("close")


def test_job_object_assigns_the_worker_and_kills_on_close():
    api = FakeApi()
    job = winproc.KillOnCloseJob(nt=True, api=api)
    assert job.assign(object()) is True
    job.close()
    job.close()  # closing twice is harmless
    assert api.log == ["create", "limit", "assign", "close"]
    broken = winproc.KillOnCloseJob(nt=True, api=FakeApi(ok=False))
    assert broken.assign(object()) is False  # no job: the old kill-tree path still applies
    assert winproc.KillOnCloseJob(nt=False).assign(object()) is False


def test_the_job_is_closed_after_the_worker_stops_even_when_it_fails(monkeypatch):
    jobs = []

    class Job:
        def __init__(self):
            self.assigned, self.closed = [], 0
            jobs.append(self)

        def assign(self, proc):
            self.assigned.append(proc)
            return True

        def close(self):
            self.closed += 1

    monkeypatch.setattr(eng, "KillOnCloseJob", Job)
    Spy(monkeypatch, HEAD + RESULT)
    assert _engine().generate_image("x") == b"PNGDATA"
    assert len(jobs) == 1 and len(jobs[0].assigned) == 1 and jobs[0].closed == 1
    failing = "import sys\nsys.stdin.read()\nsys.exit(1)\n"  # dies without a result
    Spy(monkeypatch, failing)
    with pytest.raises(Exception):
        _engine().generate_image("x")
    assert jobs[1].closed == 1  # nothing is left behind after a failure


@pytest.mark.skipif(os.name != "nt", reason="job objects are Windows-only")
def test_a_real_job_object_kills_the_worker_and_its_grandchild():
    child = (
        "import subprocess, sys, time\n"
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "print(p.pid, flush=True)\n"
        "time.sleep(60)\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", child], stdout=subprocess.PIPE, text=True, **winproc.hidden_kwargs())
    job = winproc.KillOnCloseJob()
    assert job.assign(proc)
    grandchild = int(proc.stdout.readline().strip())
    job.close()
    proc.wait(timeout=10)
    import time

    time.sleep(1.0)
    listing = subprocess.run(["tasklist", "/FI", f"PID eq {grandchild}"], capture_output=True, text=True).stdout
    assert str(grandchild) not in listing
