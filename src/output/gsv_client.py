"""
GPT-SoVITS 音声合成クライアント（ADR-011）

`scripts/gsv_server.py`（GPT-SoVITS 統合パッケージ同梱の Python で別プロセス起動）を
HTTP で呼び、テキストを WAV（48kHz・16bit mono）に変換する。
`VoicevoxClient`・`SBV2Client` と同じ `generate_wav(text) -> bytes` に加えて、
話す速さ（`speed`・GPT-SoVITS の speed_factor）を指定できる。

動画モードでは、パイプライン（パス1）はこのクライアントを使わない。
合成はパス1.2（`scripts/synthesize_tts.py`）でまとめて行う（VRAM対策・ADR-011）。

事前準備: GPT-SoVITS サーバーを起動しておくこと
    C:\\Users\\rotat\\GPT-SoVITS\\GPT-SoVITS-v2pro-20250604\\runtime\\python.exe scripts\\gsv_server.py
"""

from __future__ import annotations

import requests

from src.output.speech_tempo import BASE_TEMPO
from src.output.voicevox_client import apply_tts_readings

GSV_URL = "http://localhost:5200"


class GsvClient:
    def __init__(self, url: str = GSV_URL, timeout: int = 300,
                 default_speed: float = BASE_TEMPO):
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.default_speed = default_speed

    def health(self) -> dict:
        """サーバーの状態（モデル・お手本・高さ）を返す。未起動なら例外。"""
        response = requests.get(f"{self.url}/health", timeout=5)
        response.raise_for_status()
        return response.json()

    def generate_wav(self, text: str, speed: float | None = None) -> bytes:
        """テキストを WAV 音声データ（16bit mono）に変換する。

        speed: 話す速さ（大きいほど早口）。省略時は ``default_speed``。
        """
        response = requests.post(
            f"{self.url}/synthesize",
            json={"text": apply_tts_readings(text),
                  "speed": self.default_speed if speed is None else speed},
            timeout=self.timeout,
        )
        if response.status_code != 200:
            try:
                detail = response.json().get("error", "")
            except ValueError:
                detail = response.text[:200]
            raise RuntimeError(f"GPT-SoVITSサーバーエラー {response.status_code}: {detail}")
        return response.content

    def save_wav(self, text: str, path: str) -> str:
        with open(path, "wb") as f:
            f.write(self.generate_wav(text))
        return path
