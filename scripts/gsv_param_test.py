"""GPT-SoVITS 学習済みモデルの「自然さ」改善の切り分け：ノイズ源・GPTエポック・サンプリング設定を振って聴き比べる。

起動中の api_v2.py（localhost:9880）を使う。SBV2 の venv（pyworld・soundfile 入り）で実行する:
  C:\\Users\\rotat\\Style-Bert-VITS2\\venv\\Scripts\\python.exe scripts\\gsv_param_test.py

出力: <out>/<文番号>_<パターン>.wav（再生機器の頭切れ対策で先頭に0.5秒の無音を足す）
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gsv_ab_test import DEFAULT_TEXTS, REF_DIR, REFS, apply_setting_e, get, synthesize  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOVITS = "SoVITS_weights_v4/kurepi_e8_s2440_l32.pth"
GPT = {e: f"GPT_weights_v4/kurepi-e{e}.ckpt" for e in (5, 10, 15)}
LEAD_SILENCE = 0.5

# (ラベル, GPTエポック, 設定Eをかけるか, API上書き)  ※API既定: temperature=1, top_k=15, top_p=1
PATTERNS = [
    ("P0_base_E", 15, True, {}),
    ("P1_base_raw", 15, False, {}),          # 設定E（WORLD後加工）なし＝ノイズ源の切り分け
    ("P2_gpt5_E", 5, True, {}),
    ("P3_gpt10_E", 10, True, {}),
    ("P4_temp08_E", 15, True, {"temperature": 0.8}),
    ("P5_temp12_E", 15, True, {"temperature": 1.2}),
    ("P6_topk30_E", 15, True, {"top_k": 30}),
]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:9880")
    p.add_argument("--ref", default="r28-11")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "gsv_param_test")
    args = p.parse_args()

    import numpy as np
    import soundfile as sf

    args.out.mkdir(parents=True, exist_ok=True)
    get(args.url, "/set_sovits_weights", weights_path=SOVITS)
    ref_file, ref_text = REFS[args.ref]
    current = None
    for label, gpt_epoch, use_e, extra in sorted(PATTERNS, key=lambda x: x[1]):
        if gpt_epoch != current:
            get(args.url, "/set_gpt_weights", weights_path=GPT[gpt_epoch])
            current = gpt_epoch
        for i, text in enumerate(DEFAULT_TEXTS, 1):
            wav = synthesize(args.url, text, REF_DIR / ref_file, ref_text, args.seed, extra)
            if use_e:
                sr, y = apply_setting_e(wav)
                y = y.astype(np.float64) / 32767
            else:
                y, sr = sf.read(io.BytesIO(wav), dtype="float64")
            y = np.concatenate([np.zeros(int(sr * LEAD_SILENCE)), y])
            sf.write(args.out / f"{i:02d}_{label}.wav", y, sr)
        print("done", label, flush=True)
    print(f"完了: {args.out.resolve()}")


if __name__ == "__main__":
    main()
