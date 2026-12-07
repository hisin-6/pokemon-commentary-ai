"""
音声合成エンジン切り替え（ADR-010・2026-11-30）の単体テスト

テスト対象:
  - src/output/tts_factory.py   create_tts_client / engine_from_render_info
  - src/output/sbv2_client.py   SBV2Client（requests はモック・サーバーには接続しない）
  - scripts/sbv2_server.py      merge_settings（SBV2本体を読み込まない純粋関数のみ）

conftest.py が src.output.voicevox_client を MagicMock にしているので、
読み置換と VoicevoxClient は実物をファイルから読み込んで差し込む。
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests

from src.output import sbv2_client as sc
from src.output import tts_factory as tf
from src.output.sbv2_client import SBV2Client

_ROOT = Path(__file__).parent.parent
_SCRIPTS = _ROOT / "scripts"

_vc_spec = importlib.util.spec_from_file_location(
    "voicevox_client_real_tts", _ROOT / "src" / "output" / "voicevox_client.py")
vc = importlib.util.module_from_spec(_vc_spec)
_vc_spec.loader.exec_module(vc)


@pytest.fixture(autouse=True)
def _real_voicevox(monkeypatch):
    monkeypatch.setattr(tf, "VoicevoxClient", vc.VoicevoxClient)
    monkeypatch.setattr(sc, "apply_tts_readings", vc.apply_tts_readings)


def _load_server():
    spec = importlib.util.spec_from_file_location("sbv2_server", _SCRIPTS / "sbv2_server.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sbv2_server"] = mod
    spec.loader.exec_module(mod)
    return mod


def _response(status=200, content=b"RIFFwav", json_body=None):
    r = MagicMock()
    r.status_code = status
    r.content = content
    r.json.return_value = json_body or {}
    r.raise_for_status.side_effect = (
        None if status == 200 else requests.exceptions.HTTPError(str(status)))
    return r


# ── create_tts_client ────────────────────────────────────────

def test_default_engine_is_sbv2():
    # ADR-011: gsv を追加したが、通しの確認が終わるまで既定は sbv2 のまま
    assert tf.DEFAULT_TTS_ENGINE == "sbv2"
    assert set(tf.TTS_ENGINES) == {"sbv2", "gsv", "voicevox"}


def test_voicevox_client_keeps_url_and_speaker():
    c = tf.create_tts_client("voicevox", voicevox_url="http://vv:1", speaker=8)
    assert isinstance(c, vc.VoicevoxClient)
    assert (c.url, c.speaker) == ("http://vv:1", 8)


def test_sbv2_client_checks_health(monkeypatch):
    get = MagicMock(return_value=_response(json_body={"status": "ok"}))
    monkeypatch.setattr(sc.requests, "get", get)
    c = tf.create_tts_client("sbv2", sbv2_url="http://sb:5100/")
    assert isinstance(c, SBV2Client)
    assert c.url == "http://sb:5100"
    assert get.call_args[0][0] == "http://sb:5100/health"


def test_sbv2_down_raises_with_start_hint(monkeypatch):
    monkeypatch.setattr(sc.requests, "get",
                        MagicMock(side_effect=requests.exceptions.ConnectionError("refused")))
    with pytest.raises(RuntimeError) as ei:
        tf.create_tts_client("sbv2")
    # 黙ってVOICEVOXに切り替えず、起動方法と回避策を案内する
    assert "sbv2_server.py" in str(ei.value)
    assert "--tts voicevox" in str(ei.value)


def test_sbv2_check_false_skips_health(monkeypatch):
    get = MagicMock()
    monkeypatch.setattr(sc.requests, "get", get)
    tf.create_tts_client("sbv2", check=False)
    get.assert_not_called()


def test_unknown_engine_raises():
    with pytest.raises(ValueError):
        tf.create_tts_client("rvc")


# ── engine_from_render_info ──────────────────────────────────

@pytest.mark.parametrize("info,expected", [
    ({}, "voicevox"),                                   # 2026-11-30より前の素材
    ({"speaker": 2}, "voicevox"),
    ({"speaker": 2, "tts_engine": "sbv2"}, "sbv2"),
    ({"tts_engine": "voicevox"}, "voicevox"),
])
def test_engine_from_render_info(info, expected):
    assert tf.engine_from_render_info(info) == expected


# ── SBV2Client ───────────────────────────────────────────────

def test_generate_wav_applies_readings(monkeypatch):
    post = MagicMock(return_value=_response(content=b"WAV"))
    monkeypatch.setattr(sc.requests, "post", post)
    assert SBV2Client("http://sb:5100").generate_wav("花圓くれぴです") == b"WAV"
    assert post.call_args[0][0] == "http://sb:5100/synthesize"
    assert post.call_args[1]["json"] == {"text": "はなまるくれぴです"}


def test_generate_wav_server_error_raises_with_detail(monkeypatch):
    post = MagicMock(return_value=_response(status=500, json_body={"error": "CUDA OOM"}))
    monkeypatch.setattr(sc.requests, "post", post)
    with pytest.raises(RuntimeError, match="CUDA OOM"):
        SBV2Client().generate_wav("テスト")


# ── sbv2_server.merge_settings ───────────────────────────────

def test_merge_settings_overrides_and_casts():
    srv = _load_server()
    base = {"pitch_scale": 1.15, "formant_shift": 1.12, "style": "Neutral"}
    merged = srv.merge_settings(base, {"pitch_scale": "1.2"})
    assert merged == {"pitch_scale": 1.2, "formant_shift": 1.12, "style": "Neutral"}
    assert base["pitch_scale"] == 1.15  # 元の設定は書き換えない


def test_merge_settings_rejects_unknown_key():
    srv = _load_server()
    with pytest.raises(ValueError):
        srv.merge_settings({}, {"speaker": 3})


def test_server_defaults_are_setting_e():
    srv = _load_server()
    args = srv.parse_args([])
    assert args.model_file == "kurepi_e13_s1000.safetensors"
    assert (args.pitch_scale, args.formant_shift) == (1.15, 1.12)
    assert (args.length, args.intonation_scale, args.sdp_ratio) == (1.0, 1.0, 0.2)
