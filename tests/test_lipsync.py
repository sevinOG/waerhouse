"""Lip sync (LatentSync 1.6): the setting, the download, the consent rules, the tools, the job and the pure pieces of the
pipeline. Everything here is mocked or synthetic (flat colours and test tones); no model is downloaded or run and no
picture of a person is used."""

from __future__ import annotations

import numpy as np
import pytest

from tests.av_fixtures import make_mp4
from tests.test_audio_tools import _call, _row, _video, needs_ffmpeg
from tests.test_voice import FakeVoice, _run, _voice_room
from waerhouse import audio_consent as ac
from waerhouse.providers.base import Turn
from waerhouse.rooms import allowed_tool_names


# --- the preset, the setting, the state -------------------------------------------------------------------------------

def test_the_lipsync_model_is_a_download_with_its_own_setting(monkeypatch, tmp_path):
    from waerhouse.localgen import models
    from waerhouse.localgen.audio import PACKAGES, lipsync_state
    from waerhouse.localgen.gen_settings import GEN_KEYS, normalize_gen

    monkeypatch.setattr(models, "models_dir", lambda: tmp_path)
    preset = models.LIPSYNC_PRESETS["latentsync"]
    assert preset["repo"] == "ByteDance/LatentSync-1.6"
    assert 5.0 <= preset["size_gb"] <= 6.0 and preset["vram_gb"] >= 16 and preset["licence"]
    repos = {preset["repo"], *preset.get("extra_repos", [])}
    assert {"stabilityai/sd-vae-ft-mse", "public-data/insightface"} <= repos
    assert not models.preset_ready(preset)
    assert models.lipsync_preset({}) is None and models.lipsync_preset({"local_lipsync_model": "none"}) is None
    assert models.lipsync_preset({"local_lipsync_model": "latentsync"})["id"] == "latentsync"
    assert lipsync_state({})[0] == "none" and lipsync_state({"local_lipsync_model": "latentsync"})[0] == "download"
    assert set(PACKAGES["lipsync"]) == {"onnxruntime", "einops"}  # no torchaudio, opencv, kornia, decord, insightface
    assert "local_lipsync_model" in GEN_KEYS
    assert normalize_gen({"local_lipsync_model": "bogus"})["local_lipsync_model"] == "none"
    assert normalize_gen({"local_lipsync_model": "LatentSync"})["local_lipsync_model"] == "latentsync"


def test_only_the_inference_files_are_downloaded():
    from waerhouse.localgen import models

    preset = models.LIPSYNC_PRESETS["latentsync"]
    text = repr(preset)
    assert "latentsync_unet.pt" in text and "tiny.pt" in text
    assert "stable_syncnet" not in text  # the training-only checkpoints are left out
    assert "det_10g.onnx" in text and "2d106det.onnx" in text


def test_the_queue_names_the_job_and_the_host_downloads_it():
    from waerhouse.gpu_scheduler import friendly_model
    from waerhouse.host.server import Host

    assert friendly_model("diffusers:lipsync:ByteDance/LatentSync-1.6") == "LatentSync"
    assert Host._preset_for("lipsync", {}, 0)["id"] == "latentsync"


def test_the_engine_never_downloads_by_itself_and_runs_through_its_factory(monkeypatch, tmp_path):
    from waerhouse.localgen import engine as eng
    from waerhouse.localgen import models

    monkeypatch.setattr(models, "models_dir", lambda: tmp_path)
    monkeypatch.setattr(eng, "_settings", lambda: {"local_lipsync_model": "latentsync"})
    engine = eng.LocalMediaEngine()
    with pytest.raises(eng.ModelMissing):
        engine.lip_sync(b"clip", allow_download=False)
    monkeypatch.setattr(engine, "_ready", lambda preset: True)
    seen = []
    engine.lipsync_factory = lambda video, driver, start, preset: seen.append((video, driver, start)) or b"mp4"
    assert engine.lip_sync(b"clip", b"voice", 0.5) == b"mp4"
    assert engine.lip_sync(b"clip") == b"mp4"
    assert seen == [(b"clip", b"voice", 0.5), (b"clip", None, 0.0)]


def test_the_worker_routes_lipsync_to_its_job(monkeypatch):
    from waerhouse.localgen import lipsync_run, worker

    seen = []
    monkeypatch.setattr(lipsync_run, "run_lipsync", lambda request: seen.append(request) or {"ok": True, "mode": "lipsync"})
    class Eng:
        IN_WORKER = False

    out = worker._run_audio({"kind": "lipsync", "source": "a.mp4", "out": "b.mp4"}, Eng)
    assert seen and out["mode"] == "lipsync"


# --- what counts as asking ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "lip sync it", "can you lipsync this clip", "sync her lips to the voice", "match his mouth to the line",
    'add a voice saying "hi there" and lip sync it', "make the lips match the words",
])
def test_these_ask_for_lip_sync(text):
    assert ac.asks_for_lipsync(text)
    assert ac.lipsync_consent([], "v1", user_text=text) == (True, "asked")


@pytest.mark.parametrize("text", ["add a voice saying hi", "nice clip", "no lip sync please", "don't sync the lips",
                                  "add some music"])
def test_these_do_not(text):
    assert not ac.asks_for_lipsync(text)
    assert ac.lipsync_consent([], "v1", user_text=text)[0] is False


def test_a_declined_lip_sync_and_a_yes_to_an_offer():
    assert ac.lipsync_consent([], "v1", user_text="no lip sync please") == (False, "declined")
    offered = [_video(), _row("agent", "Want me to sync the lips to the voice?", speaker_id="aud")]
    assert ac.lipsync_consent(offered + [_row("user", "yes please")], "v1", user_text="yes please")[0] is True
    assert ac.lipsync_consent([_video(), _row("user", "yes please")], "v1", user_text="yes please")[0] is False
    assert "lip sync" in ac.refusal_text("no-request", "lipsync")
    assert "don't want lip sync" in ac.refusal_text("declined", "lipsync")


def test_lip_sync_is_not_counted_as_speech_for_sound_effects():
    rows = [_video(), _row("user", "lip sync it")]
    assert ac.check_consent(rows, "v1", kind="sfx")[1] != "speech"


def test_the_turn_hint_for_lip_sync():
    kinds = {"v1": "video"}
    rows = [_video(), _row("user", "lip sync it")]
    off = ac.turn_hint(rows, kinds, agent_id="aud", agent_name="Aud", sfx=True, voice=True, lipsync=False,
                       user_text="lip sync it")
    assert "isn't available" in off and "Download" in off
    on = ac.turn_hint(rows, kinds, agent_id="aud", agent_name="Aud", sfx=True, voice=True, lipsync=True,
                      user_text="lip sync it")
    assert 'lip_sync with media_id "v1"' in on
    text = 'add a voice saying "hi" and lip sync it'
    both = ac.turn_hint([_video(), _row("user", text)], kinds, agent_id="aud", agent_name="Aud", voice=True,
                        lipsync=True, user_text=text)
    assert "add_voice" in both and "lip_sync true" in both
    offered = [_video(), _row("agent", "Want me to lip sync it?", speaker_id="aud"), _row("user", "yes")]
    yes = ac.turn_hint(offered, kinds, agent_id="aud", agent_name="Aud", voice=True, lipsync=True, user_text="yes")
    assert "said yes to lip sync" in yes


def test_the_capabilities_text_says_when_lips_can_move():
    from waerhouse import capabilities

    voice = {"voice": {"provider": "local", "model": "Kokoro"}}
    without = capabilities.section("Ada", audio=voice)
    assert "Nothing here moves lips" in without and "lip_sync" not in without
    both = capabilities.section("Ada", audio={**voice, "lipsync": {"provider": "local", "model": "LatentSync",
                                                                    "max_s": 30}})
    assert "lip_sync" in both and "LatentSync" in both and "Nothing here moves lips" not in both


def test_lip_sync_belongs_to_the_audio_class():
    from waerhouse.agents import Agent

    agent = Agent("b", "B", tool_audio=True, toolsets_v=1)
    assert "lip_sync" in allowed_tool_names(agent, audio=["voice", "lipsync"])
    assert "lip_sync" not in allowed_tool_names(agent, audio=["voice"])


# --- the tools, inside a room ------------------------------------------------------------------------------------------

class FakeLips(FakeVoice):
    def __init__(self):
        super().__init__()
        self.lip_calls = []
        self.lip_fail = None

    def lip_sync(self, video, driver=None, start=0.0, **_kw):
        self.lip_calls.append({"video": bool(video), "driver": bool(driver), "start": start})
        if self.lip_fail is not None:
            raise self.lip_fail
        return self.clip, "video/mp4"


def _lip_room(tmp_path, monkeypatch, kinds=("sfx", "music", "voice", "lipsync"), state=("ok", "")):
    import tests.test_voice as tv

    monkeypatch.setattr(tv, "FakeVoice", FakeLips)
    store, engine, fake, media = _voice_room(tmp_path, monkeypatch, kinds=kinds)
    monkeypatch.setattr("waerhouse.localgen.audio.lipsync_state", lambda settings: state)
    return store, engine, fake, media


def _lip_rows(store):
    return [r for r in store.list_messages("lab", limit=50) if r.get("media_lipsync")]


def _tool_texts(store):
    return [str(r.get("text") or "") for r in store.list_messages("lab", limit=80)]


@needs_ffmpeg
def test_lip_sync_runs_only_when_asked(tmp_path, monkeypatch):
    store, engine, fake, media = _lip_room(tmp_path, monkeypatch)
    _run(store, engine, [Turn(text="", tool_calls=[_call("lip_sync", media_id=media)]), Turn(text="ok")],
         "that looks nice", 1)
    assert fake.lip_calls == [] and _lip_rows(store) == []
    _run(store, engine, [Turn(text="", tool_calls=[_call("lip_sync", media_id=media)]), Turn(text="Done.")],
         "lip sync it please", 2)
    assert fake.lip_calls == [{"video": True, "driver": False, "start": 0.0}]
    rows = _lip_rows(store)
    assert rows and rows[0]["media_audio"] is True and rows[0]["speaker_id"] == "aud"


@needs_ffmpeg
def test_add_voice_with_lip_sync_makes_the_voice_alone_then_syncs_to_it(tmp_path, monkeypatch):
    store, engine, fake, media = _lip_room(tmp_path, monkeypatch)
    text = 'add a voice saying "welcome to the sakkverse" and lip sync it'
    _run(store, engine, [Turn(text="", tool_calls=[_call("add_voice", media_id=media, text="welcome to the sakkverse",
                                                         start=0.25, lip_sync=True)]), Turn(text="Done.")], text, 1)
    assert len(fake.voice_calls) == 1 and fake.voice_calls[0]["video"] is False and fake.voice_calls[0]["start"] == 0.0
    assert fake.lip_calls == [{"video": True, "driver": True, "start": 0.25}]
    rows = _lip_rows(store)
    assert rows and rows[0].get("media_voice")


@needs_ffmpeg
def test_add_voice_with_lip_sync_but_no_lip_sync_asked_just_makes_the_voice(tmp_path, monkeypatch):
    store, engine, fake, media = _lip_room(tmp_path, monkeypatch)
    _run(store, engine, [Turn(text="", tool_calls=[_call("add_voice", media_id=media, text="hi", lip_sync=True)]),
                         Turn(text="Done.")], 'add a voice saying "hi"', 1)
    assert len(fake.voice_calls) == 1 and fake.voice_calls[0]["video"] is True
    assert fake.lip_calls == [] and _lip_rows(store) == []


@needs_ffmpeg
def test_without_the_model_lip_sync_is_refused_clearly(tmp_path, monkeypatch):
    store, engine, fake, media = _lip_room(tmp_path, monkeypatch, kinds=("voice",))
    _run(store, engine, [Turn(text="", tool_calls=[_call("lip_sync", media_id=media)]), Turn(text="Not set up.")],
         "lip sync it", 1)
    assert fake.lip_calls == []


@needs_ffmpeg
def test_a_model_not_downloaded_says_so(tmp_path, monkeypatch):
    from waerhouse.tools import builtin

    store, engine, fake, media = _lip_room(tmp_path, monkeypatch, state=("download", "The lip-sync model isn't downloaded yet."))
    monkeypatch.setattr("waerhouse.rooms.audio_candidates", lambda agent, chat, kind, session=None: [("local", fake)])
    seen = []
    real = builtin._lipsync_tool
    monkeypatch.setattr(builtin, "_lipsync_tool", lambda *a, **k: seen.append(real(*a, **k)) or seen[-1])
    _run(store, engine, [Turn(text="", tool_calls=[_call("lip_sync", media_id=media)]), Turn(text="Not yet.")],
         "lip sync it", 1)
    assert fake.lip_calls == []
    assert seen and seen[0].status == "audio_unavailable" and "isn't downloaded" in seen[0].notice


@needs_ffmpeg
def test_no_face_is_a_clear_message(tmp_path, monkeypatch):
    from waerhouse.tools import builtin

    store, engine, fake, media = _lip_room(tmp_path, monkeypatch)
    fake.lip_fail = RuntimeError("NoFace: no face found in the clip")
    seen = []
    real = builtin._lipsync_tool
    monkeypatch.setattr(builtin, "_lipsync_tool", lambda *a, **k: seen.append(real(*a, **k)) or seen[-1])
    _run(store, engine, [Turn(text="", tool_calls=[_call("lip_sync", media_id=media)]), Turn(text="No face.")],
         "lip sync it", 1)
    assert len(fake.lip_calls) == 1 and _lip_rows(store) == []
    assert seen and seen[0].notice == builtin.NO_FACE_NOTICE


# --- the job (ffmpeg plumbing, with a fake runner) ---------------------------------------------------------------------

class FakeRunner:
    def __init__(self, found=None):
        self.found = found
        self.calls = []

    def load(self):
        pass

    def close(self):
        pass

    def sync(self, frames, samples, progress=None):
        self.calls.append((frames.shape, samples.shape))
        self.last_found = self.found if self.found is not None else [True] * len(frames)
        return 255 - frames


@needs_ffmpeg
def test_the_job_keeps_the_clips_length_and_sound(tmp_path):
    from waerhouse.localgen import audio_video as av
    from waerhouse.localgen import lipsync_run as lr

    src = tmp_path / "src.mp4"
    src.write_bytes(make_mp4(1.0, sound=True))
    runner = FakeRunner()
    out = tmp_path / "out.mp4"
    res = lr.run_lipsync({"source": str(src), "out": str(out), "workdir": str(tmp_path)}, runner_factory=lambda: runner)
    assert res["ok"] and res["mode"] == "lipsync" and res["note"] == ""
    (shape, samples), = runner.calls
    assert shape[0] == 25 and samples[0] >= 15000  # 25 fps, 16 kHz
    info = av.probe(str(out))
    assert info["has_video"] and info["has_audio"] and abs(info["duration"] - 1.0) < 0.15


@needs_ffmpeg
def test_the_job_with_a_voice_line_mixes_it_in_and_reports_faceless_frames(tmp_path):
    from waerhouse.localgen import audio_video as av
    from waerhouse.localgen import lipsync_run as lr

    src, voice = tmp_path / "src.mp4", tmp_path / "voice.mp4"
    src.write_bytes(make_mp4(1.0, sound=False))
    voice.write_bytes(make_mp4(0.5, sound=True))
    runner = FakeRunner(found=[True] * 20 + [False] * 5)
    out = tmp_path / "out.mp4"
    res = lr.run_lipsync({"source": str(src), "out": str(out), "workdir": str(tmp_path), "driver": str(voice),
                          "start": 0.2}, runner_factory=lambda: runner)
    assert res["ok"] and "5 of 25 frames" in res["note"]
    assert av.probe(str(out))["has_audio"]


@needs_ffmpeg
def test_the_job_refuses_what_it_cannot_do(tmp_path):
    from waerhouse.localgen import audio_video as av
    from waerhouse.localgen import lipsync_run as lr

    silent = tmp_path / "silent.mp4"
    silent.write_bytes(make_mp4(1.0, sound=False))
    with pytest.raises(av.AudioVideoError, match="add a voice first"):
        lr.run_lipsync({"source": str(silent), "out": str(tmp_path / "o.mp4")}, runner_factory=FakeRunner)
    with pytest.raises(av.AudioVideoError, match="only"):
        lr.run_lipsync({"source": str(silent), "out": str(tmp_path / "o.mp4"), "driver": str(silent), "start": 5},
                       runner_factory=FakeRunner)


def test_target_size_and_place():
    from waerhouse.localgen import lipsync_run as lr

    assert lr.target_size(3840, 2160) == (1920, 1080)
    w, h = lr.target_size(641, 361)
    assert w % 2 == 0 and h % 2 == 0
    placed = lr.place(np.ones(100, dtype=np.float32), 0.001, rate=16000)
    assert placed.size == 116 and placed[:16].sum() == 0


# --- pure pieces of the pipeline -----------------------------------------------------------------------------------------

def test_missing_faces_borrow_the_nearest_and_none_at_all_is_an_error():
    from waerhouse.localgen.lipsync import pipeline as lp
    from waerhouse.localgen.lipsync.faces import NoFace

    assert lp.fill_missing([False, True, False, False, True]) == [1, 1, 1, 4, 4]
    with pytest.raises(NoFace):
        lp.fill_missing([False, False])


def test_the_sound_is_cut_or_padded_to_the_clip():
    from waerhouse.localgen.lipsync import pipeline as lp

    assert lp.fit_samples(np.ones(100), 25).shape == (16000,)
    assert lp.fit_samples(np.ones(40000), 25).shape == (16000,)
    assert lp.fit_samples(np.ones(100), 25)[100:].sum() == 0


def test_the_similarity_transform_maps_the_points_to_the_template():
    from waerhouse.localgen.lipsync import pipeline as lp

    template, size = lp.face_geometry(512)
    assert size == (int(75 * 512 / 256 * 2.8), int(100 * 512 / 256 * 2.8))
    angle = 0.3
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    points = (template - template.mean(0)) @ rot.T * 0.5 + np.array([300.0, 200.0])
    m = lp.Smoother(template).matrix(points, smooth=False)
    mapped = np.c_[points, np.ones(3)] @ m.T
    assert np.allclose(mapped, template, atol=1e-6)
    back = lp.invert_affine(m)
    assert np.allclose(np.c_[mapped, np.ones(3)] @ back.T, points, atol=1e-6)


def test_warp_erode_blur_and_paste_back():
    torch = pytest.importorskip("torch", reason="torch is only installed with local media (INSTALL_LOCAL_MEDIA)")

    from waerhouse.localgen.lipsync import pipeline as lp

    img = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)
    same = lp.warp_affine(img, np.array([[1.0, 0, 0], [0, 1.0, 0]]), (4, 4))
    assert torch.allclose(same, img, atol=1e-5)
    shifted = lp.warp_affine(img, np.array([[1.0, 0, 1], [0, 1.0, 0]]), (4, 4), fill=7.0)
    assert torch.allclose(shifted[0, 0, :, 0], torch.full((4,), 7.0)) and torch.allclose(shifted[0, 0, :, 1:], img[0, 0, :, :3])
    mask = torch.zeros(1, 1, 9, 9)
    mask[..., 2:7, 2:7] = 1
    assert float(lp.erode(mask, 3).sum()) == 9.0
    blurred = lp.gaussian_blur(mask, 5, 1.0)
    assert blurred.shape == mask.shape and abs(float(blurred.sum()) - 25.0) < 1.5
    frame = np.full((64, 64, 3), 10, dtype=np.uint8)
    face = torch.ones(3, 20, 15)  # +1 in -1..1 = white
    m = np.array([[1.0, 0, -20], [0, 1.0, -20]])  # the crop is the 15x20 box at (20, 20)
    out = lp.restore_frame(frame, face, m, (15, 20))
    assert out.shape == frame.shape and out[30, 27].min() > 200 and out[2, 2].max() == 10


def test_the_mask_redraws_the_lower_face():
    pytest.importorskip("torch", reason="torch is only installed with local media (INSTALL_LOCAL_MEDIA)")
    from waerhouse.localgen.lipsync import pipeline as lp

    mask = lp.load_mask(512)
    assert tuple(mask.shape) == (3, 512, 512)
    assert float(mask[0, 50, 256]) > 0.9 and float(mask[0, 400, 256]) < 0.1


def test_the_audio_window_per_frame():
    torch = pytest.importorskip("torch", reason="torch is only installed with local media (INSTALL_LOCAL_MEDIA)")

    from waerhouse.localgen.lipsync import whisper_encoder as we

    feats = torch.arange(100, dtype=torch.float32).view(100, 1, 1).expand(100, 5, 384)
    chunk = we.frame_chunk(feats, 0)
    assert tuple(chunk.shape) == (50, 384)
    assert len(we.frame_chunks(feats, 7)) == 7
    assert float(we.frame_chunk(feats, 24)[-1, 0]) <= 99


def test_face_detector_decoding_nms_and_landmarks():
    from waerhouse.localgen.lipsync import faces

    dets = np.array([[0, 0, 10, 10, 0.9], [1, 1, 11, 11, 0.8], [50, 50, 60, 60, 0.7]], dtype=np.float32)
    assert faces.nms(dets, 0.4) == [0, 2]
    pred = np.zeros(212, dtype=np.float32)
    m = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    pts = faces.landmarks_from(pred, m)
    assert pts.shape == (106, 2) and np.allclose(pts, 96.0)  # 0 in -1..1 is the middle of the 192 input
    three = faces.align_points(np.random.default_rng(0).random((106, 2)))
    assert three.shape == (3, 2)


def test_the_face_finder_says_none_when_the_detector_finds_nothing():
    from waerhouse.localgen.lipsync import faces

    class Session:
        def __init__(self, path):
            self.path = path

        def get_inputs(self):
            class I:  # noqa: E742
                name = "input.1"
                shape = [1, 3, 640, 640]
            return [I()]

        def get_outputs(self):
            return []

        def run(self, names, feeds):
            return [np.zeros((12800, 1), dtype=np.float32)] * 3 + [np.zeros((12800, 4), dtype=np.float32)] * 3 \
                + [np.zeros((12800, 10), dtype=np.float32)] * 3

    finder = faces.FaceFinder("unused", session_factory=Session)
    assert finder.find(np.full((64, 48, 3), 128, dtype=np.uint8)) is None


# --- the windows ---------------------------------------------------------------------------------------------------------

def test_the_audio_panel_has_the_lipsync_controls():
    from PySide6.QtWidgets import QApplication

    from waerhouse.ui.audio_panel import AudioPanel

    app = QApplication.instance() or QApplication([])
    assert app is not None
    panel = AudioPanel()
    panel.load({"local_lipsync_model": "latentsync"})
    assert panel.values()["local_lipsync_model"] == "latentsync"
    assert panel.download_lipsync is not None
    panel.load({})
    assert panel.values()["local_lipsync_model"] == "none"


def test_settings_has_a_lipsync_row_in_the_same_format(qtbot, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from tests.test_downloads import _host
    from waerhouse.client import HostClient
    from waerhouse.ui.dialogs import SettingsDialog

    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: None))
    host, _folder = _host(tmp_path, monkeypatch, free_gb=200)
    try:
        client = HostClient(host.base_url(), host.token)
        sent = []
        monkeypatch.setattr(client, "local_media_download",
                            lambda kind, preset="", repo=None: sent.append((kind, preset, repo)) or {})
        d = SettingsDialog(client)
        qtbot.addWidget(d)
        for thread in list(d._threads):
            thread.wait(3000)
        d._apply_local_status({"installed": True, "gpu": {"name": "Radeon", "vram_gb": 24}, "free_disk_gb": 200,
                               "models_drive": "C:", "present": {"lipsync": {"latentsync": False}}})
        button = d.model_buttons["latentsync"]
        # it sits in the Media models group (after the video models), not with the Audio ones
        assert d.model_groups["Media models"][-3:] == ["clipseg", "latentsync", "whisper-small"]
        mask_button = d.model_buttons["clipseg"]  # the inpainting mask model: Media models, its own Download button
        assert mask_button.text() == "Download (~0.6 GB)" and "Apache-2.0" in mask_button.toolTip()
        assert "wan-14b" in d.model_groups["Media models"]
        assert d.model_groups["Audio models"] == ["mmaudio", "acestep", "kokoro"]
        from PySide6.QtWidgets import QFormLayout

        form = next(f for f in button.parentWidget().findChildren(QFormLayout) if f.indexOf(button) >= 0)
        label = form.labelForField(button)
        assert label is not None and label.text() == "Lip sync: latentsync"
        assert form.labelForField(mask_button).text() == "Inpaint mask: clipseg"
        titles = [form.itemAt(i).widget().text() for i in range(form.count())
                  if form.itemAt(i).widget() is not None and form.itemAt(i).widget().objectName() == "PanelTitle"]
        order = [t for t in titles if t in ("MEDIA MODELS", "AUDIO MODELS")]
        assert order == ["MEDIA MODELS", "AUDIO MODELS"]
        rows = [form.itemAt(i).widget() for i in range(form.count()) if form.itemAt(i).widget() is not None]
        media_title = next(w for w in rows if w.objectName() == "PanelTitle" and w.text() == "MEDIA MODELS")
        audio_title = next(w for w in rows if w.objectName() == "PanelTitle" and w.text() == "AUDIO MODELS")
        assert rows.index(media_title) < rows.index(d.model_buttons["wan-14b"]) < rows.index(button) < rows.index(audio_title)
        assert button.isEnabled() and "5.5 GB" in button.text() and "Licence" in button.toolTip()
        button.click()
        for thread in list(d._threads):
            thread.wait(3000)
        assert sent == [("lipsync", "latentsync", "")]
        d._apply_local_status({"installed": True, "gpu": {"name": "Radeon", "vram_gb": 24}, "free_disk_gb": 200,
                               "models_drive": "C:", "present": {"lipsync": {"latentsync": True}}})
        assert not button.isEnabled() and button.text() == "Downloaded"
    finally:
        host.stop()


def test_after_a_voice_on_a_clip_the_agent_may_offer_lip_sync_but_never_runs_it(monkeypatch):
    from waerhouse.tools import builtin

    monkeypatch.setattr("waerhouse.localgen.audio.lipsync_state", lambda settings: ("ok", ""))
    context = {"allow_audio": ["voice", "lipsync"], "settings": {}}
    offer = builtin._lipsync_offer(context, "v1", "")
    assert "offer" in offer and "until the user says yes" in offer
    assert builtin._lipsync_offer(context, "", "") == ""  # a voice line on its own has no lips
    assert builtin._lipsync_offer({"allow_audio": ["voice"], "settings": {}}, "v1", "") == ""
