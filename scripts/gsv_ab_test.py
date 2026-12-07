"""GPT-SoVITS のゼロショット（学習なし）お試し：SBV2の S6 と同じ文を合成して聴き比べる。

起動中の GPT-SoVITS api_v2.py（localhost:9880）に、お手本クリップ（参照音声）と文を送って合成する。
モデル（v2ProPlus / v4）は /set_sovits_weights で切り替える。

出力: <out>/<文番号>_<モデル>_<参照クリップ>_{raw,E}.wav
  raw = GPT-SoVITSの素の声 / E = 設定E（WORLDで高さ×1.15・声色×1.12）をかけたもの
  比較用に SBV2 の S6（sbv2_ab_test_smooth/0X_S6_combo.wav）があればコピーする。

使い方（Windows PowerShell）:
  1) GPT-SoVITS サーバーを起動（SBV2サーバーは止めてVRAMを空けておく）
     cd C:\\Users\\rotat\\GPT-SoVITS\\GPT-SoVITS-v2pro-20250604
     .\\runtime\\python.exe api_v2.py -c GPT_SoVITS/configs/tts_infer_kurepi.yaml
  2) 別のPowerShellで（pyworld が入っている SBV2 の venv を使う）
     cd C:\\Users\\rotat\\AITuberProject
     C:\\Users\\rotat\\Style-Bert-VITS2\\venv\\Scripts\\python.exe scripts\\gsv_ab_test.py

学習済みモデルの聴き比べ（GPT × SoVITS の全組み合わせ・パスはサーバーの作業フォルダ＝GPT-SoVITSフォルダからの相対でも可・行継続はPowerShellのバッククォート）:
  ...\\python.exe scripts\\gsv_ab_test.py --refs r28-11 --no-raw --out gsv_ft_test `
      --gpt GPT_weights_v4/kurepi-e15.ckpt `
      --sovits SoVITS_weights_v4/kurepi_e2_s610_l32.pth,SoVITS_weights_v4/kurepi_e8_s2440_l32.pth
  --gpt/--sovits を省略すると事前学習モデル（v2PP / v4）でのゼロショット。
  比較の基準として、事前学習v4のゼロショット（zs_v4）も --with-zeroshot で一緒に作れる。
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sbv2_ab_test import DEFAULT_TEXTS  # noqa: E402  S6と同じ3文
from sbv2_step_compare import transform_voice  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_URL = "http://127.0.0.1:9880"
GSV_ROOT = Path(r"C:\Users\rotat\GPT-SoVITS\GPT-SoVITS-v2pro-20250604")
REF_DIR = Path(r"C:\Users\rotat\Style-Bert-VITS2\Data\kurepi\wavs")

# GPTの重み(s1v3)は v2ProPlus / v4 共通。SoVITSの重みだけ切り替える
GPT_WEIGHTS = "GPT_SoVITS/pretrained_models/s1v3.ckpt"
MODELS = {
    "v2PP": "GPT_SoVITS/pretrained_models/v2Pro/s2Gv2ProPlus.pth",
    "v4": "GPT_SoVITS/pretrained_models/gsv-v4-pretrained/s2Gv4.pth",
}

# お手本クリップ（3〜10秒・SBV2学習データ esd.list から）
REFS = {
    "r27-9": ("レコーディング (27)-9.wav",
              "ティファニーはパピーにムギュッと抱き着きながら、チュチュッとキスをし、センキュと言った。"),
    "r28-11": ("レコーディング (28)-11.wav",
               "その映画の出演者である彼が、主犯である可能性はフィフティーフィフティーだ。"),
    "r6-0": ("レコーディング (6)-0.wav",
             "ヴァンダーヴォットタイム中は、いわゆるパーティーのようで晴れやかです。"),
}

SETTING_E = {"pitch_scale": 1.15, "intonation_scale": 1.0, "formant_shift": 1.12}


def get(url: str, path: str, **params) -> None:
    q = urllib.parse.urlencode(params)
    with urllib.request.urlopen(f"{url}{path}?{q}", timeout=300) as res:
        body = res.read().decode("utf-8", "replace")
    if '"success"' not in body:
        raise RuntimeError(f"{path} 失敗: {body}")


def synthesize(url: str, text: str, ref_path: Path, ref_text: str, seed: int,
               extra: dict | None = None) -> bytes:
    """extra: temperature / top_k / top_p / speed_factor 等の上書き"""
    payload = {
        "text": text,
        "text_lang": "ja",
        "ref_audio_path": str(ref_path),
        "prompt_text": ref_text,
        "prompt_lang": "ja",
        "text_split_method": "cut5",
        "seed": seed,
        "media_type": "wav",
        **(extra or {}),
    }
    req = urllib.request.Request(
        f"{url}/tts", data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as res:
            return res.read()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"/tts 失敗: {e.read().decode('utf-8', 'replace')}") from e


def apply_setting_e(wav_bytes: bytes) -> tuple[int, "object"]:
    import soundfile as sf

    audio, sr = sf.read(io.BytesIO(wav_bytes), dtype="float64")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return sr, transform_voice(sr, audio, **SETTING_E)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default=DEFAULT_URL)
    p.add_argument("--models", default=",".join(MODELS), help=f"カンマ区切り（{','.join(MODELS)}）")
    p.add_argument("--refs", default=",".join(REFS), help=f"カンマ区切り（{','.join(REFS)}）")
    p.add_argument("--gpt", default="", help="学習済みGPT重み（カンマ区切り）")
    p.add_argument("--sovits", default="", help="学習済みSoVITS重み（カンマ区切り）")
    p.add_argument("--with-zeroshot", action="store_true", help="学習済みモデルと一緒に事前学習v4のゼロショットも作る")
    p.add_argument("--no-raw", action="store_true", help="加工なし(raw)を保存せず設定E版だけ保存する")
    p.add_argument("--seed", type=int, default=1234, help="固定すると聴き比べで条件が揃う")
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "gsv_ab_test")
    args = p.parse_args()

    import soundfile as sf

    args.out.mkdir(parents=True, exist_ok=True)

    # 比較用に SBV2 の S6 をコピー
    s6_dir = PROJECT_ROOT / "sbv2_ab_test_smooth"
    for i in range(1, len(DEFAULT_TEXTS) + 1):
        s6 = s6_dir / f"{i:02d}_S6_combo.wav"
        if s6.exists():
            shutil.copy2(s6, args.out / f"{i:02d}_SBV2_S6.wav")

    # (ラベル, GPT重み, SoVITS重み) の組み合わせを作る
    combos: list[tuple[str, str, str]] = []
    if args.gpt or args.sovits:
        gpts = [g for g in args.gpt.split(",") if g] or [GPT_WEIGHTS]
        sovitss = [s for s in args.sovits.split(",") if s] or [MODELS["v4"]]
        for g in gpts:
            for sv in sovitss:
                combos.append((f"{Path(g).stem}__{Path(sv).stem}", g, sv))
        if args.with_zeroshot:
            combos.insert(0, ("zs_v4", GPT_WEIGHTS, MODELS["v4"]))
    else:
        combos = [(m, GPT_WEIGHTS, MODELS[m]) for m in args.models.split(",")]

    current_gpt = None
    for label, gpt, sovits in combos:
        print(f"== {label}")
        if gpt != current_gpt:
            get(args.url, "/set_gpt_weights", weights_path=gpt)
            current_gpt = gpt
        get(args.url, "/set_sovits_weights", weights_path=sovits)
        for ref_key in args.refs.split(","):
            ref_file, ref_text = REFS[ref_key]
            ref_path = REF_DIR / ref_file
            for i, text in enumerate(DEFAULT_TEXTS, 1):
                wav = synthesize(args.url, text, ref_path, ref_text, args.seed)
                base = args.out / f"{i:02d}_{label}_{ref_key}"
                if not args.no_raw:
                    Path(f"{base}_raw.wav").write_bytes(wav)
                sr, y = apply_setting_e(wav)
                sf.write(f"{base}_E.wav", y, sr)
                print(f"  {base.name} ({sr}Hz)")
    print(f"完了: {args.out.resolve()}")


if __name__ == "__main__":
    main()
