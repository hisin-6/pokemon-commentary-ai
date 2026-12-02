"""SBV2の声の「機械っぽさ」原因切り分け用：同じ文を加工パターン違いで合成して聴き比べる。

起動中の scripts/sbv2_server.py（localhost:5100）に設定を上書きしたリクエストを送り、
<out>/<文番号>_<パターン>.wav を保存する。モデルは読み直さない（サーバー起動時のモデルのまま）。

パターン:
  A_raw        加工なし（SBV2の素の声）
  B_sbv2pitch  SBV2内蔵の高さ変更のみ（×1.15・WORLDを通らない）
  C_worldonly  WORLDで分析→再合成するだけ（高さ・声色はほぼ変えない）＝WORLD自体の劣化を聴く
  D_current    現行の設定E（WORLDで高さ×1.15・声色×1.12）

使い方（Windows PowerShell・SBV2サーバー起動中に）:
  venv\\Scripts\\python.exe scripts\\sbv2_ab_test.py
  venv\\Scripts\\python.exe scripts\\sbv2_ab_test.py --text "好きな文" --out sbv2_ab_test
  venv\\Scripts\\python.exe scripts\\sbv2_ab_test.py --preset smooth   # 設定Eのまま揺らぎ系を振る（S0〜S6）
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

DEFAULT_URL = "http://127.0.0.1:5100/synthesize"

PATTERNS: dict[str, dict] = {
    "A_raw": {"pitch_scale": 1.0, "formant_shift": 1.0},
    "B_sbv2pitch": {"pitch_scale": 1.15, "formant_shift": 1.0},
    # formant_shift==1.0 だとWORLDを通らないため、ごく僅かにずらしてWORLD経由にする
    "C_worldonly": {"pitch_scale": 1.0, "formant_shift": 1.0001},
    "D_current": {"pitch_scale": 1.15, "formant_shift": 1.12},
}

# --preset smooth: 声質は設定E（D_current）のまま、揺らぎ系パラメータだけ振る
# 既定値: sdp_ratio=0.2 / noise=0.6 / noise_w=0.8
_E = {"pitch_scale": 1.15, "formant_shift": 1.12}
SMOOTH_PATTERNS: dict[str, dict] = {
    "S0_current": {**_E},
    "S1_noise04": {**_E, "noise": 0.4},
    "S2_noise02": {**_E, "noise": 0.2},
    "S3_sdp00": {**_E, "sdp_ratio": 0.0},
    "S4_sdp05": {**_E, "sdp_ratio": 0.5},
    "S5_noisew05": {**_E, "noise_w": 0.5},
    "S6_combo": {**_E, "noise": 0.3, "noise_w": 0.6, "sdp_ratio": 0.0},
}

PRESETS = {"diagnose": PATTERNS, "smooth": SMOOTH_PATTERNS}

DEFAULT_TEXTS = [
    "ガブリアスのじしん、ドドゲザンにバツグンだ！一気に半分以上削り取った。",
    "おいかぜで素早さアップ！これで次のターンから主導権を握れるぞ。",
    "ふいうち！相手が優先度の高い先制技で仕掛けてきたね。",
]


def synthesize(url: str, text: str, overrides: dict) -> bytes:
    body = json.dumps({"text": text, **overrides}).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as res:
        return res.read()


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default=DEFAULT_URL)
    p.add_argument("--text", action="append", help="合成する文（複数指定可・省略時は既定の3文）")
    p.add_argument("--preset", choices=sorted(PRESETS), default="diagnose",
                   help="diagnose=加工の切り分け（A〜D）/ smooth=設定Eのまま揺らぎ系パラメータを振る（S0〜S6）")
    p.add_argument("--out", type=Path, default=None,
                   help="出力先（省略時は sbv2_ab_test / sbv2_ab_test_smooth）")
    args = p.parse_args(argv)

    patterns = PRESETS[args.preset]
    out = args.out or Path("sbv2_ab_test" if args.preset == "diagnose" else f"sbv2_ab_test_{args.preset}")
    texts = args.text or DEFAULT_TEXTS
    out.mkdir(parents=True, exist_ok=True)
    for i, text in enumerate(texts, 1):
        print(f"[{i}] {text}")
        for name, overrides in patterns.items():
            path = out / f"{i:02d}_{name}.wav"
            path.write_bytes(synthesize(args.url, text, overrides))
            print(f"    {name} → {path}")
    print(f"完了: {out.resolve()}")


if __name__ == "__main__":
    main()
