"""イベント別に話す速さを変えたらどう聞こえるかのデモ（速さ固定版と聴き比べる）。

起動中の api_v2.py（localhost:9880）を使う。GPT-SoVITS 同梱の Python で実行する:
  C:\\Users\\rotat\\GPT-SoVITS\\GPT-SoVITS-v2pro-20250604\\runtime\\python.exe scripts\\gsv_tempo_demo.py
出力: gsv_tempo_demo/demo_varied.wav（イベント別）/ demo_flat.wav（全部 --flat 倍）
"""

from __future__ import annotations

import argparse
import io
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gsv_ab_test import REF_DIR, REFS, get, synthesize  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PITCH_SEMITONES = 12 * math.log2(1.15)

# (イベントの種類, 速さ, 文)
LINES = [
    ("開始", 1.2, "さあ、対戦スタートです。相手の先発をよく見ていこう。"),
    ("解説", 1.25, "相手のほうが素早いから、ここは守りから入るのがよさそうだね。"),
    ("効果抜群", 1.45, "よしっ、効果ばつぐん！一気に半分以上削ったよ！"),
    ("ピンチ", 1.05, "うーん、体力がもうほとんど残ってない……ここは耐えてほしい。"),
    ("勝利", 1.35, "やった、勝った！最後まで読み合いが熱かったね！"),
]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:9880")
    p.add_argument("--gpt", default="GPT_weights_v4/kurepi-e15.ckpt")
    p.add_argument("--sovits", default="SoVITS_weights_v4/kurepi_e8_s2440_l32.pth")
    p.add_argument("--ref", default="r28-11")
    p.add_argument("--flat", type=float, default=1.25)
    p.add_argument("--gap", type=float, default=0.6, help="文と文の間の無音（秒）")
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "gsv_tempo_demo")
    args = p.parse_args()

    import librosa
    import numpy as np
    import soundfile as sf

    args.out.mkdir(parents=True, exist_ok=True)
    get(args.url, "/set_gpt_weights", weights_path=args.gpt)
    get(args.url, "/set_sovits_weights", weights_path=args.sovits)
    ref_file, ref_text = REFS[args.ref]

    for name, use_varied in (("demo_varied", True), ("demo_flat", False)):
        parts, sr = [], None
        for kind, speed, text in LINES:
            sp = speed if use_varied else args.flat
            wav = synthesize(args.url, text, REF_DIR / ref_file, ref_text, 1234, {"speed_factor": sp})
            y, sr = sf.read(io.BytesIO(wav), dtype="float32")
            parts += [np.zeros(int(sr * args.gap), dtype="float32"),
                      librosa.effects.pitch_shift(y, sr=sr, n_steps=PITCH_SEMITONES)]
            print(f"{name}: {kind} x{sp}", flush=True)
        z = np.concatenate(parts)
        sf.write(args.out / f"{name}.wav", z / max(1.0, float(np.abs(z).max())), sr)
    print(f"完了: {args.out.resolve()}")


if __name__ == "__main__":
    main()
