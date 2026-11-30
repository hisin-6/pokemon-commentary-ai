"""
音声合成エンジンの切り替え（ADR-010）

- "sbv2"     : Style-Bert-VITS2（既定・花圓くれぴの声）。scripts/sbv2_server.py が必要
- "voicevox" : VOICEVOX（フォールバック）

エンジンごとにWAVのサンプリングレートが違う（SBV2=44.1kHz / VOICEVOX=24kHz）ので、
1本の動画の中で混ぜるとパス2で「WAVフォーマット不一致」になる。パス1が使った
エンジンを render_info.json の "tts_engine" に記録し、後のパス（フィラー・予測・
再合成）は engine_from_render_info() で同じエンジンを使うこと。
"""

from __future__ import annotations

import requests

from src.output.sbv2_client import SBV2_URL, SBV2Client
from src.output.voicevox_client import DEFAULT_SPEAKER, VOICEVOX_URL, VoicevoxClient

TTS_ENGINES = ("sbv2", "voicevox")
DEFAULT_TTS_ENGINE = "sbv2"
# tts_engine が記録される前（2026-11-30より前）の素材はすべてVOICEVOX
LEGACY_TTS_ENGINE = "voicevox"

SBV2_START_HINT = (
    "SBV2サーバーが起動していません。別のターミナルで\n"
    r"  C:\Users\rotat\Style-Bert-VITS2\venv\Scripts\python.exe scripts\sbv2_server.py" "\n"
    "を起動するか、VOICEVOXを使う場合は --tts voicevox を指定してください。"
)


def create_tts_client(
    engine: str,
    *,
    voicevox_url: str = VOICEVOX_URL,
    speaker: int = DEFAULT_SPEAKER,
    sbv2_url: str = SBV2_URL,
    check: bool = True,
):
    """エンジン名から `generate_wav(text) -> bytes` を持つクライアントを返す。

    check=True のとき SBV2 はサーバーの起動を確認し、未起動なら RuntimeError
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
    raise ValueError(f"未知のTTSエンジン: {engine}（{' / '.join(TTS_ENGINES)}）")


def engine_from_render_info(info: dict) -> str:
    """render_info.json の内容からパス1が使ったエンジンを返す。"""
    return info.get("tts_engine", LEGACY_TTS_ENGINE)
