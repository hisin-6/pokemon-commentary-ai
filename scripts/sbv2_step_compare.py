"""Style-Bert-VITS2 ステップ聴き比べ用の音声を一括生成する。

学習で保存された kurepi_eXX_sXXXX.safetensors の各モデルで、実況っぽいセリフ
（rvc_epoch_compare.py と同じ4文）を合成し、聴き比べ用のwavを並べて保存する。
RVC版（renders/rvc_compare/）と同じセリフなので、そのまま聴き比べられる。

⚠️ Style-Bert-VITS2 の venv（Windows側Python）で実行すること:
    C:\\Users\\rotat\\Style-Bert-VITS2\\venv\\Scripts\\python.exe scripts\\sbv2_step_compare.py

例:
    # 既定（s1000, s5000, s10000, 最終）
    ...python.exe scripts\\sbv2_step_compare.py
    # 全モデル
    ...python.exe scripts\\sbv2_step_compare.py --steps all
    # step1000で声の高さを3段階
    ...python.exe scripts\\sbv2_step_compare.py --steps 1000 --pitch-scales 1.05,1.1,1.15
    # 指定ステップのみ
    ...python.exe scripts\\sbv2_step_compare.py --steps 3000,8000,14552

前提:
- 実況パイプラインや学習と同時に動かさないこと（推論VRAMは実行後に表示する）
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SBV2_ROOT = Path(r"C:\Users\rotat\Style-Bert-VITS2")
DEFAULT_OUT = PROJECT_ROOT / "renders" / "sbv2_compare"
DEFAULT_STEPS = "1000,5000,10000,last"

SENTENCES = [
    "さあ、いよいよ対戦スタートです！今日もよろしくお願いします！",
    "おっと、ここでガブリアスに交代！読み合いが熱いですね。",
    "急所に当たった！これは大きいダメージです！",
    "やった〜！勝ちました！みんな応援ありがとう！",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sbv2-root", type=Path, default=DEFAULT_SBV2_ROOT)
    p.add_argument("--model-name", default="kurepi")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--steps", default=DEFAULT_STEPS,
                   help="'all' または '1000,5000,last' のようなカンマ区切り（last=最終モデル）")
    p.add_argument("--device", default="cuda")
    p.add_argument("--sdp-ratio", type=float, default=0.2, help="大きいほどテンポに緩急がつく")
    p.add_argument("--noise", type=float, default=0.6)
    p.add_argument("--noise-w", type=float, default=0.8)
    p.add_argument("--length", type=float, default=1.0, help="話速（小さいほど速い）")
    p.add_argument("--style", default="Neutral")
    p.add_argument("--style-weight", type=float, default=1.0)
    p.add_argument("--pitch-scales", default="1.0",
                   help="声の高さ（カンマ区切りで複数可・例 1.0,1.05,1.1）。1.0以外はpyworldで再合成するので若干音質が落ちる")
    p.add_argument("--intonation-scale", type=float, default=1.0, help="抑揚の幅（1.0以外は若干音質が落ちる）")
    p.add_argument("--formant-shift", type=float, default=1.0,
                   help="声色（フォルマント）の倍率。1.1前後で声道が短い＝子供っぽい響きになる。"
                        "1.0以外のときは高さ・抑揚もこのスクリプト側のWORLD再合成でまとめて処理する")
    p.add_argument("--tag", default="", help="出力ファイル名の末尾に付ける名前（パターン比較用）")
    return p.parse_args()


def transform_voice(
    sr: int, audio, pitch_scale: float, intonation_scale: float, formant_shift: float,
):
    """WORLDで分析→高さ・抑揚・フォルマントを変えて再合成する。

    フォルマントはスペクトル包絡を周波数軸方向に引き伸ばす（formant_shift>1で響きが高くなる）。
    """
    import numpy as np
    import pyworld

    x = audio.astype(np.float64)
    if np.abs(x).max() > 1.0:  # int16で来た場合
        x = x / 32768.0
    f0, t = pyworld.harvest(x, sr)
    sp = pyworld.cheaptrick(x, f0, t, sr)
    ap = pyworld.d4c(x, f0, t, sr)

    voiced = f0 > 0
    if voiced.any():
        logf0 = np.log(f0[voiced])
        mean = logf0.mean()
        f0[voiced] = np.exp(mean + (logf0 - mean) * intonation_scale) * pitch_scale

    if formant_shift != 1.0:
        n = sp.shape[1]
        src = np.arange(n) / formant_shift  # 新しいビンkは元のビン k/alpha を参照
        sp = np.stack([np.interp(src, np.arange(n), row) for row in sp])
        ap = np.stack([np.interp(src, np.arange(n), row) for row in ap])

    y = pyworld.synthesize(f0, sp, ap, sr)
    y = y / max(1.0, np.abs(y).max())
    return (y * 32767).astype(np.int16)


def list_models(model_dir: Path, name: str, steps_arg: str) -> list[tuple[int, Path]]:
    models = []
    for p in model_dir.glob(f"{name}_e*_s*.safetensors"):
        step = int(p.stem.rsplit("_s", 1)[1])
        models.append((step, p))
    models.sort()
    if not models:
        raise RuntimeError(f"モデルが見つからない: {model_dir}")
    if steps_arg != "all":
        wanted = set()
        for s in steps_arg.split(","):
            s = s.strip()
            wanted.add(models[-1][0] if s == "last" else int(s))
        missing = wanted - {st for st, _ in models}
        if missing:
            print(f"[warn] 見つからないステップ: {sorted(missing)}（あるのは {[st for st, _ in models]}）")
        models = [m for m in models if m[0] in wanted]
    if not models:
        raise RuntimeError("対象モデルが0個")
    return models


def main() -> None:
    args = parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    # SBV2 はルートからの相対パス（bert/ や dict_data/）を前提にしているので合わせる
    sbv2_root = args.sbv2_root.resolve()
    os.chdir(sbv2_root)
    sys.path.insert(0, str(sbv2_root))

    import torch
    from scipy.io import wavfile
    from style_bert_vits2.constants import Languages
    from style_bert_vits2.nlp import bert_models
    from style_bert_vits2.tts_model import TTSModel

    model_dir = sbv2_root / "model_assets" / args.model_name
    models = list_models(model_dir, args.model_name, args.steps)
    pitch_scales = [float(x) for x in args.pitch_scales.split(",")]

    t0 = time.time()
    bert_models.load_model(Languages.JP, device_map=args.device)
    bert_models.load_tokenizer(Languages.JP)
    print(f"[BERT] ロード完了 ({time.time() - t0:.1f}s)")

    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    for step, path in models:
        tts = TTSModel(
            model_path=path,
            config_path=model_dir / "config.json",
            style_vec_path=model_dir / "style_vectors.npy",
            device=args.device,
        )
        t1 = time.time()
        use_world = args.formant_shift != 1.0
        for ps in pitch_scales:
            suffix = "" if ps == 1.0 and args.intonation_scale == 1.0 else f"_p{ps:.2f}"
            if args.intonation_scale != 1.0:
                suffix += f"_i{args.intonation_scale:.2f}"
            if use_world:
                suffix += f"_f{args.formant_shift:.2f}"
            if args.tag:
                suffix = f"_{args.tag}"
            for i, text in enumerate(SENTENCES, 1):
                sr, audio = tts.infer(
                    text,
                    sdp_ratio=args.sdp_ratio,
                    noise=args.noise,
                    noise_w=args.noise_w,
                    length=args.length,
                    style=args.style,
                    style_weight=args.style_weight,
                    pitch_scale=1.0 if use_world else ps,
                    intonation_scale=1.0 if use_world else args.intonation_scale,
                )
                if use_world:
                    audio = transform_voice(sr, audio, ps, args.intonation_scale, args.formant_shift)
                wavfile.write(str(out / f"s{i}_step{step:05d}{suffix}.wav"), sr, audio)
        print(f"[SBV2] step{step:05d}（{path.name}）完了 {time.time() - t1:.1f}s / {len(SENTENCES)}文")
        tts.unload()
        del tts

    if args.device.startswith("cuda"):
        peak = torch.cuda.max_memory_allocated() / 1024**2
        reserved = torch.cuda.max_memory_reserved() / 1024**2
        print(f"[VRAM] ピーク確保 {peak:.0f}MiB / 予約 {reserved:.0f}MiB（BERT込み・PyTorch計測値）")

    meta = {
        "sentences": SENTENCES,
        "steps": [st for st, _ in models],
        "models": [p.name for _, p in models],
        "sdp_ratio": args.sdp_ratio,
        "noise": args.noise,
        "noise_w": args.noise_w,
        "length": args.length,
        "style": args.style,
        "style_weight": args.style_weight,
        "pitch_scales": pitch_scales,
        "intonation_scale": args.intonation_scale,
        "formant_shift": args.formant_shift,
        "tag": args.tag,
    }
    (out / "settings.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n完了 → {out}")


if __name__ == "__main__":
    main()
