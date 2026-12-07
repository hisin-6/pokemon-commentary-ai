"""GPT-SoVITS v4 の速度テスト：sample_steps を変えて、合成時間と音質を比べる。

起動中の api_v2.py（localhost:9880）を使う。GPT-SoVITS 同梱の Python（librosa・soundfile 入り）で実行する:
  C:\\Users\\rotat\\GPT-SoVITS\\GPT-SoVITS-v2pro-20250604\\runtime\\python.exe scripts\\gsv_speed_test.py

出力: <out>/<文番号>_steps<N>.wav（librosaで+2.42半音・先頭に無音0.5秒）
"""

from __future__ import annotations

import argparse
import io
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gsv_ab_test import DEFAULT_TEXTS, REF_DIR, REFS, get, synthesize  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PITCH_SEMITONES = 12 * math.log2(1.15)
LEAD_SILENCE = 0.5


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:9880")
    p.add_argument("--gpt", default="GPT_weights_v4/kurepi-e15.ckpt")
    p.add_argument("--sovits", default="SoVITS_weights_v4/kurepi_e8_s2440_l32.pth")
    p.add_argument("--ref", default="r28-11")
    p.add_argument("--steps", default="32,16,8,4")
    p.add_argument("--speed", type=float, default=1.0, help="話す速さ speed_factor（大きいほど早口）")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "gsv_speed_test")
    args = p.parse_args()

    import librosa
    import numpy as np
    import soundfile as sf

    args.out.mkdir(parents=True, exist_ok=True)
    get(args.url, "/set_gpt_weights", weights_path=args.gpt)
    get(args.url, "/set_sovits_weights", weights_path=args.sovits)
    ref_file, ref_text = REFS[args.ref]
    # 1回目はウォームアップ（初回だけ遅いのを計測から外す）
    synthesize(args.url, DEFAULT_TEXTS[0], REF_DIR / ref_file, ref_text, args.seed)

    print(f"{'steps':>5} {'合成時間':>8} {'音声長':>7} {'倍率(時間/音声)':>14}")
    for steps in [int(s) for s in args.steps.split(",")]:
        total_t = total_a = 0.0
        for i, text in enumerate(DEFAULT_TEXTS, 1):
            t0 = time.perf_counter()
            wav = synthesize(args.url, text, REF_DIR / ref_file, ref_text, args.seed, {"sample_steps": steps, "speed_factor": args.speed})
            total_t += time.perf_counter() - t0
            y, sr = sf.read(io.BytesIO(wav), dtype="float32")
            total_a += len(y) / sr
            z = librosa.effects.pitch_shift(y, sr=sr, n_steps=PITCH_SEMITONES)
            z = np.concatenate([np.zeros(int(sr * LEAD_SILENCE), dtype=z.dtype), z])
            z = z / max(1.0, float(np.abs(z).max()))
            suffix = "" if args.speed == 1.0 else f"_speed{args.speed:.2f}"
            sf.write(args.out / f"{i:02d}_steps{steps:02d}{suffix}.wav", z, sr)
        print(f"{steps:>5} {total_t:>7.1f}s {total_a:>6.1f}s {total_t / total_a:>14.2f}", flush=True)
    print(f"完了: {args.out.resolve()}")


if __name__ == "__main__":
    main()
