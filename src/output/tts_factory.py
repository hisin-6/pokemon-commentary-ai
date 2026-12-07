"""
音声合成エンジンの切り替え（ADR-010・ADR-011）

- "sbv2"     : Style-Bert-VITS2（既定・花圓くれぴの声）。scripts/sbv2_server.py が必要
- "gsv"      : GPT-SoVITS v4（ADR-011・花圓くれぴの声）。scripts/gsv_server.py が必要。
               動画モードのパス1では合成せず（manifest に tts_pending を残す）、
               パス1.2（scripts/synthesize_tts.py）でまとめて合成する（VRAM対策）
- "voicevox" : VOICEVOX（フォールバック）

エンジンごとにWAVのサンプリングレートが違う（SBV2=44.1kHz / GSV=48kHz / VOICEVOX=24kHz）ので、
1本の動画の中で混ぜるとパス2で「WAVフォーマット不一致」になる。パス1が使った
エンジンを render_info.json の "tts_engine" に記録し、後のパス（フィラー・予測・
再合成）は engine_from_render_info() で同じエンジンを使うこと。
"""

from __future__ import annotations

import requests

from src.output.gsv_client import GSV_URL, GsvClient
from src.output.sbv2_client import SBV2_URL, SBV2Client
from src.output.voicevox_client import DEFAULT_SPEAKER, VOICEVOX_URL, VoicevoxClient

TTS_ENGINES = ("sbv2", "gsv", "voicevox")
# パス1では合成せず、パス1.2でまとめて合成するエンジン（ADR-011）
DEFERRED_TTS_ENGINES = frozenset({"gsv"})
DEFAULT_TTS_ENGINE = "sbv2"
# tts_engine が記録される前（2026-11-30より前）の素材はすべてVOICEVOX
LEGACY_TTS_ENGINE = "voicevox"

SBV2_START_HINT = (
    "SBV2サーバーが起動していません。別のターミナルで\n"
    r"  C:\Users\rotat\Style-Bert-VITS2\venv\Scripts\python.exe scripts\sbv2_server.py" "\n"
    "を起動するか、VOICEVOXを使う場合は --tts voicevox を指定してください。"
)

GSV_START_HINT = (
    "GPT-SoVITSサーバーが起動していません。別のターミナルで\n"
    r"  C:\Users\rotat\GPT-SoVITS\GPT-SoVITS-v2pro-20250604\runtime\python.exe scripts\gsv_server.py" "\n"
    "を起動してください。"
)


def is_deferred_engine(engine: str) -> bool:
    """パス1で合成せず、パス1.2（scripts/synthesize_tts.py）で合成するエンジンか。"""
    return engine in DEFERRED_TTS_ENGINES


def create_tts_client(
    engine: str,
    *,
    voicevox_url: str = VOICEVOX_URL,
    speaker: int = DEFAULT_SPEAKER,
    sbv2_url: str = SBV2_URL,
    gsv_url: str = GSV_URL,
    check: bool = True,
):
    """エンジン名から `generate_wav(text) -> bytes` を持つクライアントを返す。

    check=True のとき SBV2・GSV はサーバーの起動を確認し、未起動なら RuntimeError
    （途中で別エンジンに切り替えると声とWAV形式が混ざるため、黙ってフォールバックしない）。
    """
    if engine == "voicevox":
        return VoicevoxClient(url=voicevox_url, speaker=speaker)
    if engine == "sbv2":
        client = SBV2Client(url=sbv2_url)
        if check:
            try:
                client.health()
            except requests.exceptions.RequestException as e:
                raise RuntimeError(f"{SBV2_START_HINT}\n（{sbv2_url}: {e}）") from e
        return client
    if engine == "gsv":
        client = GsvClient(url=gsv_url)
        if check:
            try:
                client.health()
            except requests.exceptions.RequestException as e:
                raise RuntimeError(f"{GSV_START_HINT}\n（{gsv_url}: {e}）") from e
        return client
    raise ValueError(f"未知のTTSエンジン: {engine}（{' / '.join(TTS_ENGINES)}）")


def generate_wav_for_event(client, text: str, event_type: str | None) -> bytes:
    """実況1件を合成する。GPT-SoVITS ならイベントに合わせた話す速さで合成する（ADR-011）。

    SBV2・VOICEVOX は速さの指定に対応していないので、従来どおり ``generate_wav(text)``。
    """
    if isinstance(client, GsvClient):
        from src.output.speech_tempo import tempo_for

        return client.generate_wav(text, speed=tempo_for(event_type, text))
    return client.generate_wav(text)


def engine_from_render_info(info: dict) -> str:
    """render_info.json の内容からパス1が使ったエンジンを返す。"""
    return info.get("tts_engine", LEGACY_TTS_ENGINE)
