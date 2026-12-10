"""ランクバトルのレートを、録画の最後に映る結果画面から読み取る（2026-12-10）。

結果画面（「マスターボール級 ランクIII」のパネル）のレートは数え上げではなく切り替わる:
試合前のレート → 増減（「-12.327」が一瞬浮かぶ）→ 試合後のレート（動画の最後まで）。
試合前の表示は1.5秒ほどのこともあれば、0.1〜0.2秒しか出ないこともある（実機
2026-12-09 16-24-34）。そこで、動画の終わり TAIL_SEC 秒を COARSE_STEP_SEC 秒ごとに読んで
パネルが出た時刻を探し、その直前は1フレームずつ、後ろは FINE_STEP_SEC 秒ごとに読み直す。

- 試合後 = 最後に読めた値
- 試合前 = 試合後の値が初めて出るより前に読めた値（一番多く読めたもの）。OCRの崩れを
  避けるため、試合後との差が MAX_RATING_CHANGE 以内のものだけ
- 試合前が読めなかったときは「試合後 − 増減」で求める
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

log = logging.getLogger(__name__)

TAIL_SEC = 15.0
COARSE_STEP_SEC = 0.5
FINE_STEP_SEC = 0.1
FINE_BEFORE_SEC = 0.6   # パネルが見つかった時刻のこれだけ前から
FINE_AFTER_SEC = 2.0    # これだけ後まで細かく読む
MAX_RATING_CHANGE = 80.0
# 1920x1080 基準の割合。順位・レートの行と、その下に浮かぶ増減を含む範囲
_CROP_Y = (0.38, 0.53)
_CROP_X = (0.50, 0.99)

_RATING_RE = re.compile(r"レ.?[ー一-]?ト\s*(\d{3,4})\s*[.,．・]\s*(\d{3})")
_DELTA_RE = re.compile(r"^([+＋\-－−ー一])\s*(\d{1,3})\s*[.,．・]\s*(\d{3})$")


def parse_frame_texts(texts: list[str]) -> tuple[float | None, float | None]:
    """1フレーム分のOCR文字列から (レート, 増減) を取り出す（無ければ None）。"""
    joined = "".join(t.replace(" ", "") for t in texts)
    m = _RATING_RE.search(joined)
    rating = float(f"{m.group(1)}.{m.group(2)}") if m else None
    delta = None
    for t in texts:
        d = _DELTA_RE.match(t.replace(" ", ""))
        if d:
            sign = 1 if d.group(1) in "+＋" else -1
            delta = sign * float(f"{d.group(2)}.{d.group(3)}")
            break
    return rating, delta


def summarize(frames: list[tuple[float | None, float | None]]) -> dict | None:
    """フレームごとの (レート, 増減) から試合前・試合後・増減をまとめる。読めなければ None。"""
    ratings = [r for r, _ in frames if r is not None]
    if not ratings:
        return None
    after = ratings[-1]
    earlier = [r for r in ratings[:ratings.index(after)] if abs(r - after) <= MAX_RATING_CHANGE]
    # 一番多く読めた値（同数なら先に出た値）
    before = max(earlier, key=lambda r: (earlier.count(r), -earlier.index(r))) if earlier else None
    deltas = [d for _, d in frames if d is not None and abs(d) <= MAX_RATING_CHANGE]
    delta = max(set(deltas), key=deltas.count) if deltas else None

    if before is None and delta is not None:
        before = round(after - delta, 3)
    if delta is None and before is not None:
        delta = round(after - before, 3)
    if before is not None and delta is not None and abs(after - before - delta) > 0.01:
        log.warning("[レート] 試合前%.3f・試合後%.3f と増減%+.3f が合いません（試合前の読みを優先）",
                    before, after, delta)
        delta = round(after - before, 3)
    return {"rating_before": before, "rating_after": after, "rating_delta": delta}


def read_rating_from_video(video_path: str | Path, reader) -> dict | None:
    """動画の終わりの結果画面からレートを読む。読めなければ None。

    reader は easyocr.Reader（readtext を持つもの）。
    """
    import cv2  # パイプライン外（テスト等）で import だけするときに cv2 を要求しない

    cap = cv2.VideoCapture(str(video_path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
        if duration <= 0:
            return None

        def read_at(t: float):
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, frame = cap.read()
            if not ok:
                return None, None
            h, w = frame.shape[:2]
            crop = frame[int(h * _CROP_Y[0]):int(h * _CROP_Y[1]), int(w * _CROP_X[0]):int(w * _CROP_X[1])]
            return parse_frame_texts([r[1] for r in reader.readtext(crop)])

        start = max(0.0, duration - TAIL_SEC)
        coarse = {round(start + i * COARSE_STEP_SEC, 2): None
                  for i in range(int((duration - start) / COARSE_STEP_SEC) + 1)}
        appeared = None
        for t in coarse:
            coarse[t] = read_at(t)
            if appeared is None and coarse[t][0] is not None:
                appeared = t
        readings = {t: v for t, v in coarse.items() if v is not None}
        if appeared is not None:
            # パネルが見つかる直前は1フレームずつ（試合前が3フレームほどしか出ない試合がある）
            t = max(start, appeared - FINE_BEFORE_SEC)
            while t < min(duration, appeared + FINE_AFTER_SEC):
                readings[round(t, 3)] = read_at(t)
                t += 1.0 / fps if t < appeared else FINE_STEP_SEC
    finally:
        cap.release()
    result = summarize([readings[t] for t in sorted(readings)])
    if result:
        log.info("[レート] %s: 試合前 %s → 試合後 %s（増減 %s）", Path(video_path).stem,
                 result["rating_before"], result["rating_after"], result["rating_delta"])
    else:
        log.info("[レート] %s: 結果画面のレートが見つかりませんでした", Path(video_path).stem)
    return result
