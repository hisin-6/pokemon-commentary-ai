"""試合ごとの手入力情報（構築名・レギュレーション）の保存・読み込み（2026-12-10）。

対戦画面に文字で出ないので、試合ランチャー（scripts/match_launcher_gui.py）で入力する。
解析用フォルダ（renders/_record_only/<動画名>）の match_info.json に置き、戦況DB
（matches）にも反映する。スキャンし直しても消えないよう、DB記録のたびにここから読む。
"""

from __future__ import annotations

import json
from pathlib import Path

MATCH_INFO_FILENAME = "match_info.json"
MATCH_INFO_KEYS = ("build_name", "regulation")
RECORD_ONLY_DIR = Path("renders/_record_only")


def save_match_info(folder: Path | str, info: dict) -> Path:
    """folder/match_info.json に構築名・レギュレーションを書く（空の項目は消す）。
    既にある項目のうち info に無いものは残す。"""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    data = load_match_info(folder)
    for key in MATCH_INFO_KEYS:
        if key in info:
            value = (info[key] or "").strip()
            if value:
                data[key] = value
            else:
                data.pop(key, None)
    path = folder / MATCH_INFO_FILENAME
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_match_info(folder: Path | str) -> dict:
    """folder/match_info.json を読む。無い・壊れていれば空の辞書。"""
    try:
        data = json.loads((Path(folder) / MATCH_INFO_FILENAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: data[k] for k in MATCH_INFO_KEYS if isinstance(data.get(k), str) and data[k]}


def find_match_info(match_id: str, *folders: Path | str | None) -> dict:
    """渡されたフォルダ、次に解析用フォルダ（renders/_record_only/<match_id>）の順に
    match_info.json を探して最初に見つかったものを返す。"""
    for folder in [*folders, RECORD_ONLY_DIR / match_id]:
        if folder is None:
            continue
        info = load_match_info(folder)
        if info:
            return info
    return {}
