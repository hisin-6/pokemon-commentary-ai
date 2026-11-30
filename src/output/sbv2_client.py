"""
Style-Bert-VITS2 音声合成クライアント（ADR-010）

`scripts/sbv2_server.py`（SBV2 の venv で別プロセス起動）を HTTP で呼び、
テキストを WAV に変換する。`VoicevoxClient` と同じ `generate_wav(text) -> bytes` で使える。

実行環境: Windows Python (venv/Scripts/python.exe)
SBV2 URL: http://localhost:5100
事前準備: SBV2サーバーを起動しておくこと
    C:\\Users\\rotat\\Style-Bert-VITS2\\venv\\Scripts\\python.exe scripts\\sbv2_server.py
"""

import requests

from src.output.voicevox_client import apply_tts_readings

SBV2_URL = "http://localhost:5100"


class SBV2Client:
    def __init__(self, url: str = SBV2_URL, timeout: int = 60):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def health(self) -> dict:
        """サーバーの状態（読み込み中のモデル・合成設定）を返す。未起動なら例外。"""
        response = requests.get(f"{self.url}/health", timeout=5)
        response.raise_for_status()
        return response.json()

    def generate_wav(self, text: str) -> bytes:
        """テキストを WAV 音声データ（16bit mono）に変換する。"""
        response = requests.post(
            f"{self.url}/synthesize",
            json={"text": apply_tts_readings(text)},
            timeout=self.timeout,
        )
        if response.status_code != 200:
            try:
                detail = response.json().get("error", "")
            except ValueError:
                detail = response.text[:200]
            raise RuntimeError(f"SBV2サーバーエラー {response.status_code}: {detail}")
        return response.content

    def save_wav(self, text: str, path: str) -> str:
        with open(path, "wb") as f:
            f.write(self.generate_wav(text))
        return path


if __name__ == "__main__":
    import tempfile

    client = SBV2Client()
    test_text = "ガブリアスのじしんが炸裂！サーフゴーはピンチです！"
    try:
        print(f"SBV2 接続テスト中... {client.health()}")
        wav_bytes = client.generate_wav(test_text)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(wav_bytes)
        print(f"音声生成成功: {len(wav_bytes)} bytes → {f.name}")
    except requests.exceptions.ConnectionError:
        print("エラー: SBV2サーバーが起動していません。scripts/sbv2_server.py を起動してください。")
