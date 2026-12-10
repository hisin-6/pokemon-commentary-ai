"""型の入力（持ち物・特性・技）を図鑑DBの書き方にそろえる（2026-12-10）。

手入力では「きあいのたすき（正: きあいのタスキ）」「DDラリアット（正: ＤＤラリアット）」
「ライチュウナイトY（正: ライチュウナイトＹ）」のような書き方の違いが出る。
試合中の表示（持ち物の発動等）は図鑑DBの書き方で記録されるので、そろえないと
持ち物の使い手を埋める処理などで一致しない。
全角・半角（NFKC）とひらがな・カタカナの違いだけを吸収し、それ以上の推測（似た名前への
置き換え）はしない。そろえられなかった名前は呼び出し側に返して警告に使う。
"""

from __future__ import annotations

import sqlite3
import unicodedata
from functools import lru_cache
from pathlib import Path

from src.pokedb.mega_stone_data import MEGA_STONES

DEFAULT_POKEDB_PATH = Path("data/pokedb.sqlite")


def name_key(text: str) -> str:
    """書き方の違いを吸収した比較用のキー（全角・半角をそろえ、ひらがなをカタカナにする）。"""
    s = unicodedata.normalize("NFKC", text or "").strip()
    return "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in s)


@lru_cache(maxsize=4)
def _tables(db_path: str) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {"item": {}, "ability": {}, "move": {}}
    path = Path(db_path)
    if path.exists():
        conn = sqlite3.connect(str(path))
        try:
            for kind, table in (("item", "items"), ("ability", "abilities"), ("move", "moves")):
                for (name,) in conn.execute(f"SELECT name_ja FROM {table}"):
                    if name:
                        out[kind].setdefault(name_key(name), name)
        except sqlite3.OperationalError:
            pass
        finally:
            conn.close()
    for stone in MEGA_STONES:  # 新しいメガストーンは図鑑DBの持ち物に無い
        out["item"].setdefault(name_key(stone), stone)
    return out


def canonical_name(kind: str, text: str, db_path: Path | str = DEFAULT_POKEDB_PATH) -> str | None:
    """kind（item/ability/move）の図鑑DBの書き方を返す。見つからなければ None。"""
    if not text:
        return None
    return _tables(str(db_path))[kind].get(name_key(text))


def canonicalize_set(entry: dict, db_path: Path | str = DEFAULT_POKEDB_PATH) -> tuple[dict, list[str]]:
    """型1匹分の持ち物・特性・メガ後特性・技を図鑑DBの書き方にそろえる。
    Returns: (そろえた型, 見つからなかった名前の説明リスト)。見つからない名前はそのまま残す。"""
    out = dict(entry)
    unknown: list[str] = []

    def _fix(kind: str, label: str, value: str) -> str:
        if not value:
            return value
        canon = canonical_name(kind, value, db_path)
        if canon is None:
            unknown.append(f"{label}「{value}」")
            return value
        return canon

    out["item"] = _fix("item", "持ち物", entry.get("item") or "")
    out["ability"] = _fix("ability", "特性", entry.get("ability") or "")
    out["mega_ability"] = _fix("ability", "メガ後特性", entry.get("mega_ability") or "")
    out["moves"] = [_fix("move", "技", m) for m in entry.get("moves") or []]
    return out, unknown
