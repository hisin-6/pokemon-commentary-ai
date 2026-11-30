"""Style-Bert-VITS2 音声合成サーバー（ADR-010）。

パイプライン（プロジェクトの venv）と SBV2（別の venv）は Python 環境が別なので、
SBV2 はこのサーバーとして別プロセスで立て、パイプラインからは HTTP で呼ぶ
（`src/output/sbv2_client.py`）。VOICEVOX と同じ「ローカルの合成サーバー」扱い。

⚠️ Style-Bert-VITS2 の venv（Windows側Python）で実行すること:
    C:\\Users\\rotat\\Style-Bert-VITS2\\venv\\Scripts\\python.exe scripts\\sbv2_server.py

既定値は 2026-11-30 の試聴で採用した「設定E」:
    モデル kurepi_e13_s1000 / 声の高さ ×1.15 / 声色（フォルマント）×1.12 / 話速・抑揚はそのまま
値は起動オプションで変えられる（--help 参照）。リクエストごとの上書きも可能。

API:
    GET  /health      → {"status": "ok", "model": ..., "settings": {...}}
    POST /synthesize  JSON {"text": "...", 任意で設定キーの上書き} → audio/wav（16bit mono）

VRAM: 推論はピーク約1.8GB（BERT込み・2026-11-30実測）。--device cpu でGPUを使わずに動かせる。
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# 同じフォルダの聴き比べスクリプトと声色加工を共有する
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sbv2_step_compare import transform_voice  # noqa: E402

DEFAULT_SBV2_ROOT = Path(r"C:\Users\rotat\Style-Bert-VITS2")
DEFAULT_PORT = 5100

# リクエストで上書きできる設定キーと型
SETTING_TYPES = {
    "sdp_ratio": float,
    "noise": float,
    "noise_w": float,
    "length": float,
    "style": str,
    "style_weight": float,
    "pitch_scale": float,
    "intonation_scale": float,
    "formant_shift": float,
}

log = logging.getLogger("sbv2_server")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sbv2-root", type=Path, default=DEFAULT_SBV2_ROOT)
    p.add_argument("--model-name", default="kurepi")
    p.add_argument("--model-file", default="kurepi_e13_s1000.safetensors",
                   help="model_assets/<model-name>/ 内のモデルファイル名")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--device", default="cuda", help="cuda / cpu")
    p.add_argument("--sdp-ratio", type=float, default=0.2)
    p.add_argument("--noise", type=float, default=0.6)
    p.add_argument("--noise-w", type=float, default=0.8)
    p.add_argument("--length", type=float, default=1.0, help="話速（小さいほど速い）")
    p.add_argument("--style", default="Neutral")
    p.add_argument("--style-weight", type=float, default=1.0)
    p.add_argument("--pitch-scale", type=float, default=1.15, help="声の高さ（設定E=1.15）")
    p.add_argument("--intonation-scale", type=float, default=1.0)
    p.add_argument("--formant-shift", type=float, default=1.12, help="声色（設定E=1.12）")
    return p.parse_args(argv)


def merge_settings(base: dict, overrides: dict) -> dict:
    """既定設定にリクエストの上書きを適用する（未知のキーは ValueError）。"""
    merged = dict(base)
    for key, value in overrides.items():
        if key not in SETTING_TYPES:
            raise ValueError(f"未知の設定キー: {key}")
        merged[key] = SETTING_TYPES[key](value)
    return merged


class Synthesizer:
    """TTSModel を1つ保持して合成する（GPU推論は1件ずつに直列化する）。"""

    def __init__(self, args: argparse.Namespace):
        sbv2_root = args.sbv2_root.resolve()
        # SBV2 はルートからの相対パス（bert/ や dict_data/）を前提にしているので合わせる
        os.chdir(sbv2_root)
        sys.path.insert(0, str(sbv2_root))

        from style_bert_vits2.constants import Languages
        from style_bert_vits2.nlp import bert_models
        from style_bert_vits2.tts_model import TTSModel

        model_dir = sbv2_root / "model_assets" / args.model_name
        model_path = model_dir / args.model_file
        if not model_path.exists():
            raise FileNotFoundError(f"モデルが見つからない: {model_path}")

        t0 = time.time()
        bert_models.load_model(Languages.JP, device_map=args.device)
        bert_models.load_tokenizer(Languages.JP)
        self._tts = TTSModel(
            model_path=model_path,
            config_path=model_dir / "config.json",
            style_vec_path=model_dir / "style_vectors.npy",
            device=args.device,
        )
        self._tts.load()
        log.info("モデル読み込み完了 %s (%.1fs)", model_path.name, time.time() - t0)

        self.model_file = args.model_file
        self.settings = {
            "sdp_ratio": args.sdp_ratio,
            "noise": args.noise,
            "noise_w": args.noise_w,
            "length": args.length,
            "style": args.style,
            "style_weight": args.style_weight,
            "pitch_scale": args.pitch_scale,
            "intonation_scale": args.intonation_scale,
            "formant_shift": args.formant_shift,
        }
        self._lock = threading.Lock()

    def synthesize(self, text: str, overrides: dict | None = None) -> bytes:
        from scipy.io import wavfile

        s = merge_settings(self.settings, overrides or {})
        use_world = s["formant_shift"] != 1.0
        with self._lock:
            sr, audio = self._tts.infer(
                text,
                sdp_ratio=s["sdp_ratio"],
                noise=s["noise"],
                noise_w=s["noise_w"],
                length=s["length"],
                style=s["style"],
                style_weight=s["style_weight"],
                # フォルマントを変えるときは高さ・抑揚もWORLD再合成側でまとめて処理する
                pitch_scale=1.0 if use_world else s["pitch_scale"],
                intonation_scale=1.0 if use_world else s["intonation_scale"],
            )
        if use_world:
            audio = transform_voice(sr, audio, s["pitch_scale"], s["intonation_scale"],
                                    s["formant_shift"])
        buf = io.BytesIO()
        wavfile.write(buf, sr, audio)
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
                self._send_json(200, {"status": "ok", "model": synth.model_file,
                                      "settings": synth.settings})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/synthesize":
                self._send_json(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                text = req.pop("text", "")
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("text が空")
                t0 = time.perf_counter()
                wav = synth.synthesize(text, req)
            except ValueError as e:
                self._send_json(400, {"error": str(e)})
                return
            except Exception as e:  # 合成失敗はクライアントに返してサーバーは動かし続ける
                log.exception("合成エラー: %s", text if "text" in locals() else "")
                self._send_json(500, {"error": f"{type(e).__name__}: {e}"})
                return
            log.info("合成 %.2fs %s", time.perf_counter() - t0, text[:30])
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
    log.info("SBV2サーバー起動: http://%s:%d  設定=%s", args.host, args.port, synth.settings)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log.info("停止")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
