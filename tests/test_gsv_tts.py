"""
GPT-SoVITS 移行（ADR-011・2026-12-07）の単体テスト

テスト対象:
  - src/output/speech_tempo.py  tempo_for / fit_tempo（イベント別の話す速さ・尺合わせ）
  - src/output/gsv_client.py    GsvClient（requests はモック・サーバーには接続しない）
  - src/output/tts_factory.py   gsv エンジン・is_deferred_engine・generate_wav_for_event
  - src/output/render_sink.py   合成待ち（tts_pending）エントリ
  - src/pipeline.py             --tts gsv はパス1で合成しない・ライブでは使えない
  - scripts/gsv_server.py       GPT-SoVITS本体を読み込まない純粋関数のみ
  - scripts/synthesize_tts.py   パス1.2（合成クライアントはフェイク）
  - scripts/render_commentary_video.py  合成待ちが残っていたら load_manifest が止まる

conftest.py が src.output.voicevox_client を MagicMock にしているので、
読み置換は実物をファイルから読み込んで差し込む（test_tts_factory.py と同じ）。
"""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import wave
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests

from src.output import gsv_client as gc
from src.output import speech_tempo as st
from src.output import tts_factory as tf
from src.output.gsv_client import GsvClient
from src.output.render_sink import RenderSink

_ROOT = Path(__file__).parent.parent
_SCRIPTS = _ROOT / "scripts"

_vc_spec = importlib.util.spec_from_file_location(
    "voicevox_client_real_gsv", _ROOT / "src" / "output" / "voicevox_client.py")
vc = importlib.util.module_from_spec(_vc_spec)
_vc_spec.loader.exec_module(vc)


@pytest.fixture(autouse=True)
def _real_readings(monkeypatch):
    monkeypatch.setattr(gc, "apply_tts_readings", vc.apply_tts_readings)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_wav(seconds: float, rate: int = 48000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(rate * seconds))
    return buf.getvalue()


def _response(status=200, content=b"RIFFwav", json_body=None):
    r = MagicMock()
    r.status_code = status
    r.content = content
    r.json.return_value = json_body or {}
    r.raise_for_status.side_effect = (
        None if status == 200 else requests.exceptions.HTTPError(str(status)))
    return r


# ── speech_tempo.tempo_for ───────────────────────────────────

@pytest.mark.parametrize("event_type,text,expected", [
    ("battle_start", "さあ、対戦スタートです。", 1.2),
    ("move_used", "相手の動きを見ていこう。", 1.25),
    ("faint", "ここで一匹倒れた。", 1.35),
    ("unknown_event", "様子を見ている。", st.BASE_TEMPO),
    (None, "様子を見ている。", st.BASE_TEMPO),
])
def test_tempo_for_event_base(event_type, text, expected):
    assert st.tempo_for(event_type, text) == expected


def test_tempo_for_excited_words_speed_up():
    assert st.tempo_for("move_used", "急所に当たった！") == st.EXCITED_TEMPO
    assert st.tempo_for("filler", "よしっ、効果ばつぐん！") == st.EXCITED_TEMPO


def test_tempo_for_two_exclamations_speed_up():
    assert st.tempo_for("move_used", "来た！これは大きい！") == st.EXCITED_TEMPO


def test_tempo_for_tense_words_slow_down():
    assert st.tempo_for("move_used", "体力がもう残ってない……耐えてほしい。") == st.TENSE_TEMPO


def test_tempo_for_mixed_cues_keep_base():
    # 盛り上がりとピンチの手がかりが両方ある文は、基本の速さのまま
    assert st.tempo_for("faint", "急所に当たったけど、まだピンチだ。") == 1.35


def test_tempo_values_within_range():
    for v in list(st.EVENT_TEMPO.values()) + [st.BASE_TEMPO, st.EXCITED_TEMPO, st.TENSE_TEMPO]:
        assert st.MIN_TEMPO <= v <= st.MAX_TEMPO


# ── speech_tempo.fit_tempo ───────────────────────────────────

def test_fit_tempo_keeps_speed_when_it_fits():
    assert st.fit_tempo(1.25, duration=4.0, available=5.0) == 1.25


def test_fit_tempo_no_limit_keeps_speed():
    assert st.fit_tempo(1.25, duration=40.0, available=None) == 1.25


def test_fit_tempo_speeds_up_proportionally():
    # 1.2倍で6秒 → 5秒に収めるには 1.2 * 6 / 5 = 1.44倍
    assert st.fit_tempo(1.2, duration=6.0, available=5.0) == pytest.approx(1.44)


def test_fit_tempo_capped_at_max():
    assert st.fit_tempo(1.25, duration=20.0, available=5.0) == st.MAX_TEMPO


def test_fit_tempo_zero_available_keeps_speed():
    # 次の実況と同時刻（使える時間0）は速くしても収まらないので触らない
    assert st.fit_tempo(1.25, duration=3.0, available=0.0) == 1.25


# ── GsvClient ────────────────────────────────────────────────

def test_gsv_generate_wav_sends_text_and_default_speed(monkeypatch):
    post = MagicMock(return_value=_response(content=b"WAV"))
    monkeypatch.setattr(gc.requests, "post", post)
    assert GsvClient("http://gsv:5200/").generate_wav("花圓くれぴです") == b"WAV"
    assert post.call_args[0][0] == "http://gsv:5200/synthesize"
    assert post.call_args[1]["json"] == {"text": "はなまるくれぴです", "speed": st.BASE_TEMPO}


def test_gsv_generate_wav_explicit_speed(monkeypatch):
    post = MagicMock(return_value=_response())
    monkeypatch.setattr(gc.requests, "post", post)
    GsvClient().generate_wav("テスト", speed=1.45)
    assert post.call_args[1]["json"]["speed"] == 1.45


def test_gsv_generate_wav_server_error_raises_with_detail(monkeypatch):
    post = MagicMock(return_value=_response(status=500, json_body={"error": "CUDA OOM"}))
    monkeypatch.setattr(gc.requests, "post", post)
    with pytest.raises(RuntimeError, match="CUDA OOM"):
        GsvClient().generate_wav("テスト")


# ── tts_factory（gsv） ───────────────────────────────────────

def test_gsv_client_checks_health(monkeypatch):
    get = MagicMock(return_value=_response(json_body={"status": "ok"}))
    monkeypatch.setattr(gc.requests, "get", get)
    c = tf.create_tts_client("gsv", gsv_url="http://gsv:5200/")
    assert isinstance(c, GsvClient)
    assert get.call_args[0][0] == "http://gsv:5200/health"


def test_gsv_down_raises_with_start_hint(monkeypatch):
    monkeypatch.setattr(gc.requests, "get",
                        MagicMock(side_effect=requests.exceptions.ConnectionError("refused")))
    with pytest.raises(RuntimeError, match="gsv_server.py"):
        tf.create_tts_client("gsv")


def test_only_gsv_is_deferred():
    assert tf.is_deferred_engine("gsv")
    assert not tf.is_deferred_engine("sbv2")
    assert not tf.is_deferred_engine("voicevox")


def test_engine_from_render_info_gsv():
    assert tf.engine_from_render_info({"tts_engine": "gsv"}) == "gsv"


def test_generate_wav_for_event_passes_tempo_to_gsv():
    client = GsvClient()
    client.generate_wav = MagicMock(return_value=b"W")
    assert tf.generate_wav_for_event(client, "急所に当たった！", "move_used") == b"W"
    client.generate_wav.assert_called_once_with("急所に当たった！", speed=st.EXCITED_TEMPO)


def test_generate_wav_for_event_other_engines_text_only():
    client = MagicMock()
    client.generate_wav.return_value = b"W"
    tf.generate_wav_for_event(client, "テスト", "filler")
    client.generate_wav.assert_called_once_with("テスト")


# ── RenderSink（合成待ち） ────────────────────────────────────

def test_render_sink_pending_entry_writes_no_wav(tmp_path):
    sink = RenderSink(tmp_path)
    entry = sink.add(12.5, "move_used", "実況です", None)
    assert entry["tts_pending"] is True
    assert entry["duration"] is None
    assert entry["wav"] == "wav/0001_move_used.wav"
    assert not (tmp_path / entry["wav"]).exists()
    saved = json.loads((tmp_path / "manifest.jsonl").read_text(encoding="utf-8"))
    assert saved == entry


def test_render_sink_normal_entry_has_no_pending_flag(tmp_path):
    entry = RenderSink(tmp_path).add(1.0, "battle_start", "開始", _make_wav(0.5))
    assert "tts_pending" not in entry
    assert entry["duration"] == 0.5


# ── Pipeline（--tts gsv） ────────────────────────────────────

def test_pipeline_gsv_requires_video_render_mode():
    from src.pipeline import Pipeline

    with pytest.raises(RuntimeError, match="--render-out"):
        Pipeline(camera_index=3, model_path=None, ball_model_path=None, end_model_path=None,
                 interval=1.0, speaker=2, gpu=False, conf=0.3, ec2_url=None,
                 audio_device=None, tts_engine="gsv")


def test_speak_async_deferred_records_pending(tmp_path):
    from src.pipeline import Pipeline

    p = Pipeline.__new__(Pipeline)
    p._video_now = 42.5
    p._tts = None  # --tts gsv: パス1では合成しない
    p._tts_engine = "gsv"
    p._player = MagicMock()
    p._render_sink = RenderSink(tmp_path)
    p._speech_thread = None

    p._speak_async("いくぞー！", event_type="move_used")
    p._speech_thread.join(timeout=5)

    entry = json.loads((tmp_path / "manifest.jsonl").read_text(encoding="utf-8"))
    assert entry["tts_pending"] is True
    assert entry["event_time"] == 42.5
    p._player.play.assert_not_called()


def test_posthoc_deferred_records_pending(tmp_path, monkeypatch):
    import src.pipeline as pipeline_module
    from src.pipeline import Pipeline

    p = Pipeline.__new__(Pipeline)
    p._render_sink = RenderSink(tmp_path)
    p._video_path = str(tmp_path / "battle.mp4")
    p._ec2_url = "http://ec2.example"
    p._classifier = None
    p._persona = "neutral"
    p._phi3 = MagicMock()
    p._tts = None
    p._tts_engine = "gsv"
    p._situation_db_path = tmp_path / "test_situations.sqlite"
    p._pending_render_events = [
        {"event_time": 1.0, "event_type": "battle_start", "game_state": {"ocr_text": ""},
         "battle_context": {}, "move_log": [], "render_context": None},
    ]
    monkeypatch.setattr(pipeline_module, "_call_bedrock_text", lambda *a, **k: ("開始です", "a"))

    p._generate_posthoc_commentary()

    entry = json.loads((tmp_path / "manifest.jsonl").read_text(encoding="utf-8"))
    assert entry["commentary"] == "開始です"
    assert entry["tts_pending"] is True
    assert list((tmp_path / "wav").glob("*.wav")) == []


# ── gsv_server（純粋関数） ────────────────────────────────────

def test_server_pitch_semitones():
    srv = _load("gsv_server")
    assert srv.pitch_semitones(1.15) == pytest.approx(2.4196, abs=1e-3)
    assert srv.pitch_semitones(1.0) == 0


@pytest.mark.parametrize("value", [0.5, 2.0, "abc"])
def test_server_validate_speed_rejects(value):
    srv = _load("gsv_server")
    with pytest.raises(ValueError):
        srv.validate_speed(value)


def test_server_validate_speed_accepts_string_number():
    assert _load("gsv_server").validate_speed("1.3") == 1.3


def test_server_normalize_lead_silence():
    np = pytest.importorskip("numpy")
    srv = _load("gsv_server")
    sr = 1000
    audio = np.concatenate([np.zeros(100), np.full(50, 0.5)]).astype(np.float32)
    out = srv.normalize_lead_silence(audio, sr, lead_sec=0.2)
    assert len(out) == 200 + 50  # 先頭の無音100サンプルを削って200サンプル足す
    assert np.all(out[:200] == 0) and np.all(out[200:] == 0.5)


def test_server_normalize_lead_silence_all_zero_unchanged():
    np = pytest.importorskip("numpy")
    srv = _load("gsv_server")
    audio = np.zeros(10, dtype=np.float32)
    assert len(srv.normalize_lead_silence(audio, 1000, 0.2)) == 10


def test_server_defaults():
    srv = _load("gsv_server")
    args = srv.parse_args([])
    assert args.port == 5200
    assert args.gpt.endswith("kurepi-e15.ckpt")
    assert args.sovits.endswith("kurepi_e8_s2440_l32.pth")
    assert (args.pitch_scale, args.speed, args.sample_steps) == (1.15, 1.25, 32)
    assert args.ref_audio.endswith("レコーディング (28)-11.wav")


def test_server_config_written_as_v4(tmp_path):
    srv = _load("gsv_server")
    (tmp_path / "GPT_SoVITS" / "configs").mkdir(parents=True)
    path = srv.write_server_config(tmp_path, "GPT_weights_v4/a.ckpt", "SoVITS_weights_v4/b.pth",
                                   "cuda", True)
    text = path.read_text(encoding="utf-8")
    assert "version: v4" in text
    assert "t2s_weights_path: GPT_weights_v4/a.ckpt" in text
    assert "vits_weights_path: SoVITS_weights_v4/b.pth" in text
    assert "is_half: true" in text
    # 元の tts_infer.yaml は上書きしない
    assert path.name == "tts_infer_gsv_server.yaml"


# ── synthesize_tts（パス1.2） ─────────────────────────────────

def _write_render(tmp_path, rows, engine="gsv"):
    (tmp_path / "wav").mkdir()
    (tmp_path / "render_info.json").write_text(json.dumps({"tts_engine": engine}), encoding="utf-8")
    (tmp_path / "manifest.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _pending(seq, t, etype, text):
    return {"seq": seq, "event_time": t, "event_type": etype, "commentary": text,
            "wav": f"wav/{seq:04d}_{etype}.wav", "duration": None, "tts_pending": True}


class _FakeGsv:
    """速さに反比例する長さの WAV を返す（1.0倍で base_sec 秒）。"""

    def __init__(self, base_sec=4.0):
        self.base_sec = base_sec
        self.calls = []

    def generate_wav(self, text, speed=None):
        self.calls.append((text, speed))
        return _make_wav(round(self.base_sec / speed, 3), rate=1000)


def test_synthesize_available_seconds():
    s = _load("synthesize_tts")
    rows = [_pending(2, 20.0, "move_used", "b"), _pending(1, 10.0, "battle_start", "a")]
    assert s.available_seconds(rows, margin=0.5) == {1: 9.5, 2: None}


def test_synthesize_fills_pending_and_keeps_order(tmp_path, monkeypatch):
    s = _load("synthesize_tts")
    rows = [_pending(1, 10.0, "battle_start", "さあ開始です。"),
            _pending(2, 40.0, "move_used", "様子見だね。")]
    _write_render(tmp_path, rows)
    fake = _FakeGsv(base_sec=4.0)
    monkeypatch.setattr("src.output.tts_factory.create_tts_client", lambda *a, **k: fake)

    assert s.main([str(tmp_path)]) == 0

    out = [json.loads(l) for l in (tmp_path / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["seq"] for r in out] == [1, 2]
    assert all("tts_pending" not in r for r in out)
    assert out[0]["tts_speed"] == 1.2 and out[0]["duration"] == pytest.approx(4.0 / 1.2, abs=0.01)
    assert out[1]["tts_speed"] == 1.25
    assert (tmp_path / "wav" / "0001_battle_start.wav").exists()


def test_synthesize_speeds_up_to_fit_next_event(tmp_path, monkeypatch):
    s = _load("synthesize_tts")
    # 1件目は次まで 3.3 - 0.3 = 3.0秒しかない。1.25倍だと 6/1.25 = 4.8秒で収まらない
    rows = [_pending(1, 0.0, "move_used", "長めの実況です。"),
            _pending(2, 3.3, "move_used", "次の実況。")]
    _write_render(tmp_path, rows)
    fake = _FakeGsv(base_sec=6.0)
    monkeypatch.setattr("src.output.tts_factory.create_tts_client", lambda *a, **k: fake)

    assert s.main([str(tmp_path)]) == 0

    first = json.loads((tmp_path / "manifest.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert first["tts_speed"] == st.MAX_TEMPO  # 1.25 * 4.8 / 3.0 = 2.0 → 上限1.45
    assert [c[1] for c in fake.calls[:2]] == [1.25, st.MAX_TEMPO]


def test_synthesize_skips_already_done_unless_force(tmp_path, monkeypatch):
    s = _load("synthesize_tts")
    done = {"seq": 1, "event_time": 1.0, "event_type": "battle_start", "commentary": "済み",
            "wav": "wav/0001_battle_start.wav", "duration": 2.0}
    _write_render(tmp_path, [done])
    fake = _FakeGsv()
    monkeypatch.setattr("src.output.tts_factory.create_tts_client", lambda *a, **k: fake)

    assert s.main([str(tmp_path)]) == 0
    assert fake.calls == []
    assert s.main([str(tmp_path), "--force"]) == 0
    assert len(fake.calls) == 1


def test_synthesize_rejects_non_deferred_engine(tmp_path):
    s = _load("synthesize_tts")
    _write_render(tmp_path, [_pending(1, 1.0, "battle_start", "a")], engine="sbv2")
    assert s.main([str(tmp_path)]) == 1


def test_synthesize_dry_run_does_not_call_server(tmp_path, monkeypatch):
    s = _load("synthesize_tts")
    _write_render(tmp_path, [_pending(1, 1.0, "battle_start", "a")])
    create = MagicMock()
    monkeypatch.setattr("src.output.tts_factory.create_tts_client", create)
    assert s.main([str(tmp_path), "--dry-run"]) == 0
    create.assert_not_called()
    row = json.loads((tmp_path / "manifest.jsonl").read_text(encoding="utf-8"))
    assert row["tts_pending"] is True


# ── 合成待ちが残っていたら後のパスを止める ─────────────────────────

def test_load_manifest_raises_when_tts_pending(tmp_path):
    rcv = _load("render_commentary_video")
    _write_render(tmp_path, [_pending(1, 1.0, "battle_start", "a")])
    with pytest.raises(rcv.PendingTTSError, match="synthesize_tts.py"):
        rcv.load_manifest(tmp_path)


def test_render_main_returns_1_when_tts_pending(tmp_path):
    rcv = _load("render_commentary_video")
    _write_render(tmp_path, [_pending(1, 1.0, "battle_start", "a")])
    assert rcv.main([str(tmp_path), "--dry-run"]) == 1
