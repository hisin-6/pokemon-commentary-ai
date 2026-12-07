"""GPT-SoVITS の「文頭の音が抜ける」問題の切り分け：合成→faster-whisperで文字起こしして先頭を比べる。

起動中の api_v2.py（localhost:9880）を使う。SBV2 の venv（faster-whisper・soundfile 入り）で実行する:
  C:\\Users\\rotat\\Style-Bert-VITS2\\venv\\Scripts\\python.exe scripts\\gsv_head_drop_test.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gsv_ab_test import REF_DIR, REFS, get, synthesize  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TEXTS = {
    "gabu": "ガブリアスのじしん、ドドゲザンにバツグンだ！一気に半分以上削り取った。",
    "oikaze": "おいかぜで素早さアップ！これで次のターンから主導権を握れるぞ。",
    "fuiuchi": "ふいうち！相手が優先度の高い先制技で仕掛けてきたね。",
}
# (ラベル, 文頭に付ける文字列, seed)
VARIANTS = [
    ("plain_s1", "", 1),
    ("plain_s2", "", 2),
    ("plain_s1234", "", 1234),
    ("maru", "。", 1234),
    ("ten", "、", 1234),
]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:9880")
    p.add_argument("--gpt", default="GPT_weights_v4/kurepi-e15.ckpt")
    p.add_argument("--sovits", default="SoVITS_weights_v4/kurepi_e8_s2440_l32.pth")
    p.add_argument("--ref", default="r28-11")
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "gsv_head_test")
    p.add_argument("--transcribe-only", action="store_true", help="合成せず、--out の既存WAVを文字起こしだけする")
    p.add_argument("--whisper-device", default="cpu",
                   help="cpu（既定）/ cuda。SBV2のvenvはcuBLAS 12が無くcudaだと失敗する")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    files = []
    if not args.transcribe_only:
        get(args.url, "/set_gpt_weights", weights_path=args.gpt)
        get(args.url, "/set_sovits_weights", weights_path=args.sovits)
    ref_file, ref_text = REFS[args.ref]
    for tkey, text in TEXTS.items():
        for vlabel, prefix, seed in VARIANTS:
            f = args.out / f"{tkey}_{vlabel}.wav"
            if not args.transcribe_only:
                f.write_bytes(synthesize(args.url, prefix + text, REF_DIR / ref_file, ref_text, seed))
                print("合成", f.name, flush=True)
            files.append((tkey, vlabel, f))

    from faster_whisper import WhisperModel

    compute = "int8" if args.whisper_device == "cpu" else "int8_float16"
    model = WhisperModel("large-v3", device=args.whisper_device, compute_type=compute)
    print("\n=== 文字起こし（先頭が抜けていないか） ===")
    for tkey, vlabel, f in files:
        segs, _ = model.transcribe(str(f), language="ja", beam_size=5)
        text = "".join(s.text for s in segs).strip()
        print(f"{tkey:8s} {vlabel:12s} {text}")


if __name__ == "__main__":
    main()
