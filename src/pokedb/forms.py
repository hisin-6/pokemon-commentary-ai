"""すがた違い（ヒスイバクフーン・ロトムのフォルム等）の引き口（2026-12-10）。

pokemon テーブルは基本のすがたしか持たないので、すがた違いの特性・タイプ・覚える技は
pokemon_forms / pokemon_form_moves（scripts/update_champions_roster.py --forms で作る）から引く。
バトル中のメッセージは「バクフーン」のように基本の名前でしか出ないため、
型の入力ではポケモン名は基本の名前のまま、すがたは別の欄で持つ。
表が無い古いDBでは、すがた違いは無いものとして扱う。
"""

from __future__ import annotations

import sqlite3
from functools import lru_cache
from pathlib import Path

DEFAULT_POKEDB_PATH = Path("data/pokedb.sqlite")
# すがたの覚える技がこれより少なければ、専用技だけのデータとみなして基本のすがたの技と合わせる
_FULL_LEARNSET_MIN = 10


def _connect(db_path: Path | str) -> sqlite3.Connection | None:
    path = Path(db_path)
    if not path.exists():
        return None
    return sqlite3.connect(str(path))


def forms_for_species(name_ja: str, db_path: Path | str = DEFAULT_POKEDB_PATH) -> list[str]:
    """そのポケモンのすがたの名前（ヒスイ 等）の一覧。すがた違いが無ければ空。"""
    conn = _connect(db_path)
    if conn is None or not name_ja:
        return []
    try:
        return [r[0] for r in conn.execute(
            "SELECT form_name FROM pokemon_forms WHERE base_name_ja = ? ORDER BY id", (name_ja,))]
    except sqlite3.OperationalError:
        return []
    finally:
        conn.close()


def form_info(name_ja: str, form: str, db_path: Path | str = DEFAULT_POKEDB_PATH) -> dict | None:
    """すがたの {name_ja, types, abilities, moves}。見つからなければ None。
    実況のタイプ相性の計算で何度も呼ばれるので、同じ引数の結果は覚えておく（コピーを返す）。"""
    info = _form_info_cached(name_ja, form, str(db_path))
    if info is None:
        return None
    return {k: list(v) if isinstance(v, list) else v for k, v in info.items()}


@lru_cache(maxsize=512)
def _form_info_cached(name_ja: str, form: str, db_path: str) -> dict | None:
    conn = _connect(db_path)
    if conn is None or not name_ja or not form:
        return None
    try:
        row = conn.execute(
            "SELECT id, name_ja, type1, type2, abilities FROM pokemon_forms "
            "WHERE base_name_ja = ? AND form_name = ?", (name_ja, form)).fetchone()
        if row is None:
            return None
        moves = sorted({r[0] for r in conn.execute(
            "SELECT m.name_ja FROM pokemon_form_moves fm JOIN moves m ON m.id = fm.move_id "
            "WHERE fm.form_id = ?", (row[0],))})
        return {"name_ja": row[1], "types": [t for t in (row[2], row[3]) if t],
                "abilities": [a for a in (row[4] or "").split(" / ") if a], "moves": moves}
    except sqlite3.OperationalError:
        return None
    finally:
        conn.close()


def pokemon_options(name_ja: str, form: str = "",
                    db_path: Path | str = DEFAULT_POKEDB_PATH) -> tuple[list[str], list[str]]:
    """そのポケモン（すがた）が持てる特性と覚える技（入力の候補用）。分からなければ空。
    すがたの覚える技のデータが無ければ基本のすがたの技を使い、少なければ（ロトムのフォルムは
    専用技だけが入っている）基本のすがたの技と合わせる。"""
    info = form_info(name_ja, form, db_path) if form else None
    conn = _connect(db_path)
    if conn is None or not name_ja:
        return [], []
    try:
        row = conn.execute("SELECT id, ability1, ability2, ability_hidden FROM pokemon "
                           "WHERE name_ja = ?", (name_ja,)).fetchone()
        base_abilities = [a for a in row[1:] if a] if row else []
        base_moves = sorted({r[0] for r in conn.execute(
            "SELECT m.name_ja FROM pokemon_moves pm JOIN moves m ON m.id = pm.move_id "
            "WHERE pm.pokemon_id = ?", (row[0],))}) if row else []
    except sqlite3.OperationalError:
        base_abilities, base_moves = [], []
    finally:
        conn.close()
    if info:
        moves = info["moves"]
        if len(moves) < _FULL_LEARNSET_MIN:
            moves = sorted(set(moves) | set(base_moves))
        return info["abilities"] or base_abilities, moves
    return base_abilities, base_moves
