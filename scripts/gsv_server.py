"""GPT-SoVITS 音声合成サーバー（ADR-011）。

パイプライン（プロジェクトの venv）と GPT-SoVITS（統合パッケージ同梱の Python）は
Python 環境が別なので、このサーバーとして別プロセスで立て、HTTP で呼ぶ
（`src/output/gsv_client.py`）。SBV2・VOICEVOX と同じ「ローカルの合成サーバー」扱い。

⚠️ GPT-SoVITS 統合パッケージ同梱の Python で実行すること（PowerShell・プロジェクトのフォルダで）:
    C:\\Users\\rotat\\GPT-SoVITS\\GPT-SoVITS-v2pro-20250604\\runtime\\python.exe scripts\\gsv_server.py

既定値は 2026-12-07 の聴き比べで採用した設定:
    v4 LoRA学習済み（SoVITS e8 ＋ GPT e15）/ お手本 レコーディング (28)-11.wav /
    声の高さ +2.42半音（×1.15・librosa。WORLDはノイズが出るので使わない）/ 話す速さ 1.25
値は起動オプションで変えられる（--help 参照）。

API:
    GET  /health      → {"status": "ok", "gpt": ..., "sovits": ..., "ref": ..., "settings": {...}}
    POST /synthesize  JSON {"text": "...", "speed": 1.25(任意)} → audio/wav（48kHz・16bit mono）

VRAM: 待機中 約2.6GB・合成中ピーク 約4.2GB（2026-12-07実測）。
速度: 1文あたり音声の長さとほぼ同じ時間（sample_steps=32）。
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import math
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

log = logging.getLogger("gsv_server")

DEFAULT_GSV_ROOT = Path(r"C:\Users\rotat\GPT-SoVITS\GPT-SoVITS-v2pro-20250604")
DEFAULT_PORT = 5200
DEFAULT_GPT = "GPT_weights_v4/kurepi-e15.ckpt"
DEFAULT_SOVITS = "SoVITS_weights_v4/kurepi_e8_s2440_l32.pth"
DEFAULT_REF_AUDIO = r"C:\Users\rotat\Style-Bert-VITS2\Data\kurepi\wavs\レコーディング (28)-11.wav"
DEFAULT_REF_TEXT = "その映画の出演者である彼が、主犯である可能性はフィフティーフィフティーだ。"
# 重みの切り替えのたびに GPT-SoVITS が設定ファイルを上書き保存するので、専用のファイルを使う
SERVER_CONFIG = "GPT_SoVITS/configs/tts_infer_gsv_server.yaml"

SPEED_RANGE = (0.8, 1.6)


def pitch_semitones(scale: float) -> float:
    """声の高さの倍率を半音に変換する（×1.15 → 約+2.42半音）。"""
    return 12 * math.log2(scale)


def validate_speed(value) -> float:
    """リクエストの speed を検証して float で返す（範囲外は ValueError）。"""
    speed = float(value)
    if not SPEED_RANGE[0] <= speed <= SPEED_RANGE[1]:
        raise ValueError(f"speed は {SPEED_RANGE[0]}〜{SPEED_RANGE[1]} の範囲で指定する: {speed}")
    return speed


def normalize_lead_silence(audio, sr: int, lead_sec: float, threshold: float = 0.01):
    """先頭の無音をそろえる（しきい値未満の先頭を削ってから lead_sec 秒の無音を足す）。

    GPT-SoVITS は先頭の無音が約0.1秒と短く、SBV2（約0.2秒）とそろえるため。
    audio は float の1次元配列（-1〜1）。
    """
    import numpy as np

    peak = float(np.abs(audio).max()) if len(audio) else 0.0
    if peak <= 0:
        return audio
    above = np.nonzero(np.abs(audio) >= peak * threshold)[0]
    start = int(above[0]) if len(above) else 0
    return np.concatenate([np.zeros(int(sr * lead_sec), dtype=audio.dtype), audio[start:]])


def write_server_config(gsv_root: Path, gpt: str, sovits: str, device: str, is_half: bool) -> Path:
    """GPT-SoVITS の推論設定（custom 節のみ）をサーバー専用ファイルに書く。"""
    path = gsv_root / SERVER_CONFIG
    path.write_text(
        "custom:\n"
        "  bert_base_path: GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large\n"
        "  cnhuhbert_base_path: GPT_SoVITS/pretrained_models/chinese-hubert-base\n"
        f"  device: {device}\n"
        f"  is_half: {'true' if is_half else 'false'}\n"
        f"  t2s_weights_path: {gpt}\n"
        "  version: v4\n"
        f"  vits_weights_path: {sovits}\n",
        encoding="utf-8",
    )
    return path


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gsv-root", type=Path, default=DEFAULT_GSV_ROOT)
    p.add_argument("--gpt", default=DEFAULT_GPT, help="GPTの重み（gsv-root からの相対パス）")
    p.add_argument("--sovits", default=DEFAULT_SOVITS, help="SoVITSの重み（gsv-root からの相対パス）")
    p.add_argument("--ref-audio", default=DEFAULT_REF_AUDIO, help="お手本の音声（3〜10秒）")
    p.add_argument("--ref-text", default=DEFAULT_REF_TEXT, help="お手本の音声の文字起こし（一字一句同じに）")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--device", default="cuda", help="cuda / cpu")
    p.add_argument("--pitch-scale", type=float, default=1.15, help="声の高さの倍率（librosaで後から上げる）")
    p.add_argument("--speed", type=float, default=1.25, help="リクエストで指定が無いときの話す速さ")
    p.add_argument("--sample-steps", type=int, default=32, help="v4の音の仕上げ回数（減らすと少し速い）")
    p.add_argument("--seed", type=int, default=1234, help="固定すると同じ文は同じ読み方になる（-1でランダム）")
    p.add_argument("--lead-silence", type=float, default=0.2, help="先頭の無音（秒）")
    return p.parse_args(argv)


class Synthesizer:
    """GPT-SoVITS の TTS を1つ保持して合成する（GPU推論は1件ずつに直列化する）。"""

    def __init__(self, args: argparse.Namespace):
        gsv_root = args.gsv_root.resolve()
        # GPT-SoVITS はルートからの相対パス（GPT_SoVITS/pretrained_models 等）を前提にしているので合わせる
        os.chdir(gsv_root)
        sys.path.insert(0, str(gsv_root))
        sys.path.insert(0, str(gsv_root / "GPT_SoVITS"))

        from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config

        for rel in (args.gpt, args.sovits):
            if not (gsv_root / rel).exists():
                raise FileNotFoundError(f"重みが見つからない: {gsv_root / rel}")
        if not Path(args.ref_audio).exists():
            raise FileNotFoundError(f"お手本の音声が見つからない: {args.ref_audio}")

        t0 = time.time()
        config = write_server_config(gsv_root, args.gpt, args.sovits, args.device,
                                     is_half=args.device != "cpu")
        self._tts = TTS(TTS_Config(str(config)))
        log.info("モデル読み込み完了 (%.1fs)", time.time() - t0)

        self.gpt = args.gpt
        self.sovits = args.sovits
        self.ref_audio = args.ref_audio
        self.ref_text = args.ref_text
        self.settings = {
            "pitch_scale": args.pitch_scale,
            "speed": args.speed,
            "sample_steps": args.sample_steps,
            "seed": args.seed,
            "lead_silence": args.lead_silence,
        }
        self._lock = threading.Lock()

    def synthesize(self, text: str, speed: float | None = None) -> bytes:
        import librosa
        import numpy as np
        import soundfile as sf

        s = self.settings
        req = {
            "text": text,
            "text_lang": "ja",
            "ref_audio_path": self.ref_audio,
            "prompt_text": self.ref_text,
            "prompt_lang": "ja",
            "text_split_method": "cut5",
            "speed_factor": s["speed"] if speed is None else speed,
            "sample_steps": s["sample_steps"],
            "seed": s["seed"],
        }
        with self._lock:
            sr, audio = next(self._tts.run(req))
        y = audio.astype(np.float32) / 32768.0
        if s["pitch_scale"] != 1.0:
            y = librosa.effects.pitch_shift(y, sr=sr, n_steps=pitch_semitones(s["pitch_scale"]))
        y = normalize_lead_silence(y, sr, s["lead_silence"])
        y = y / max(1.0, float(np.abs(y).max()))
        buf = io.BytesIO()
        sf.write(buf, y, sr, format="WAV", subtype="PCM_16")
        return buf.getvalue()


def make_handler(synth: Synthesizer):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # 標準のアクセスログは使わない
            pass

        def _send_json(self, code: int, obj: dict) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "engine": "gsv", "gpt": synth.gpt,
                                      "sovits": synth.sovits, "ref": synth.ref_audio,
                                      "settings": synth.settings})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/synthesize":
                self._send_json(404, {"error": "not found"})
                return
            text = ""
            try:
                length = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                text = req.get("text", "")
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("text が空")
                speed = validate_speed(req["speed"]) if req.get("speed") is not None else None
                t0 = time.perf_counter()
                wav = synth.synthesize(text, speed)
            except ValueError as e:
                self._send_json(400, {"error": str(e)})
                return
            except Exception as e:  # 合成失敗はクライアントに返してサーバーは動かし続ける
                log.exception("合成エラー: %s", text)
                self._send_json(500, {"error": f"{type(e).__name__}: {e}"})
                return
            log.info("合成 %.2fs speed=%s %s", time.perf_counter() - t0, speed, text[:30])
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav)))
            self.end_headers()
            self.wfile.write(wav)

    return Handler


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    synth = Synthesizer(args)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(synth))
    log.info("GPT-SoVITSサーバー起動: http://%s:%d  設定=%s", args.host, args.port, synth.settings)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log.info("停止")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
