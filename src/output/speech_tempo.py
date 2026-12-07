"""実況の話す速さ（GPT-SoVITS の speed_factor）を決める（ADR-011）。

2026-12-07 の聴き比べ: speed 1.0 はゆっくり、1.45 は速いがあり得る範囲。
全部同じ速さより、イベントに合わせて変えたほうが自然に聞こえた。

- ``tempo_for(event_type, text)``: イベントの種類と実況文の言葉から速さを決める
- ``fit_tempo(speed, duration, available)``: 次の実況までに言い終わらない長さなら、
  上限まで速くした速さを返す（パス1.2で全実況のタイミングが確定してから使う）
"""

from __future__ import annotations

BASE_TEMPO = 1.25
MIN_TEMPO = 1.0
MAX_TEMPO = 1.45
EXCITED_TEMPO = 1.45
TENSE_TEMPO = 1.05

# イベントの種類ごとの基本の速さ（無いものは BASE_TEMPO）
EVENT_TEMPO: dict[str, float] = {
    "battle_start": 1.2,
    "move_used": 1.25,
    "move_single": 1.3,
    "faint": 1.35,
    "opponent_faint": 1.35,
    "battle_end": 1.3,
    "filler": 1.2,
    "prediction": 1.2,
    "prediction_payoff": 1.3,
}

# 盛り上がり（速くする）・ピンチ／ため（ゆっくりにする）の手がかり
_EXCITED_WORDS = (
    "急所", "ばつぐん", "抜群", "やった", "きた", "決まった", "一撃", "勝った", "勝ち", "倒した",
    "すごい", "うわ", "えっ",
)
_TENSE_WORDS = (
    "ピンチ", "まずい", "やばい", "苦しい", "耐えて", "お願い", "負け", "残念", "くやしい", "悔しい",
    "……", "…",
)


def tempo_for(event_type: str | None, text: str) -> float:
    """イベントの種類と実況文から、話す速さ（speed_factor）を返す。

    盛り上がりとピンチの手がかりが両方ある文は、基本の速さのままにする。
    """
    base = EVENT_TEMPO.get(event_type or "", BASE_TEMPO)
    excited = any(w in text for w in _EXCITED_WORDS) or text.count("！") + text.count("!") >= 2
    tense = any(w in text for w in _TENSE_WORDS)
    if excited and not tense:
        return EXCITED_TEMPO
    if tense and not excited:
        return TENSE_TEMPO
    return base


def fit_tempo(speed: float, duration: float, available: float | None,
              max_tempo: float = MAX_TEMPO) -> float:
    """``speed`` で合成した音声（``duration`` 秒）が ``available`` 秒に収まらなければ、
    収まる速さ（上限 ``max_tempo``）を返す。収まる・制限なしなら ``speed`` のまま。

    話す速さと音声の長さはほぼ反比例する（区切りの無音があるので厳密ではない）。
    """
    if available is None or available <= 0 or duration <= available:
        return speed
    needed = speed * duration / available
    return round(min(max(needed, speed), max_tempo), 3)
