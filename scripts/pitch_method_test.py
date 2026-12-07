"""設定E（高さ×1.15・声色×1.12）を WORLD 以外の方法でかけて、ノイズの少ない方法を探す。

GPT-SoVITS 同梱の Python（praat-parselmouth・librosa 入り）で実行する:
  C:\\Users\\rotat\\GPT-SoVITS\\GPT-SoVITS-v2pro-20250604\\runtime\\python.exe scripts\\pitch_method_test.py

入力: gsv_param_test/0X_P1_base_raw.wav（後加工なし・先頭0.5秒無音つき）
出力: gsv_param_test/0X_M*.wav
  M1_praat   Praat「Change Gender」（PSOLA）で高さ×1.15・フォルマント×1.12
  M2_librosa librosa の位相ボコーダで +2.42半音（フォルマントも一緒に×1.15上がる）
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import soundfile as sf

PITCH = 1.15
FORMANT = 1.12
D = Path(__file__).resolve().parent.parent / "gsv_param_test"


def praat_change_gender(y: np.ndarray, sr: int) -> np.ndarray:
    import parselmouth
    from parselmouth.praat import call

    snd = parselmouth.Sound(y, sampling_frequency=sr)
    pitch = snd.to_pitch(pitch_floor=75, pitch_ceiling=600)
    median = call(pitch, "Get quantile", 0, 0, 0.5, "Hertz")
    out = call(snd, "Change gender", 75, 600, FORMANT, median * PITCH, 1.0, 1.0)
    return out.values[0]


def librosa_shift(y: np.ndarray, sr: int) -> np.ndarray:
    import librosa

    return librosa.effects.pitch_shift(y, sr=sr, n_steps=12 * math.log2(PITCH))


for i in (1, 2, 3):
    y, sr = sf.read(D / f"{i:02d}_P1_base_raw.wav", dtype="float64")
    for label, fn in (("M1_praat", praat_change_gender), ("M2_librosa", librosa_shift)):
        z = fn(y, sr)
        z = z / max(1.0, np.abs(z).max())
        sf.write(D / f"{i:02d}_{label}.wav", z, sr)
        print("done", i, label, flush=True)
