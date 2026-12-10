"""メガシンカの静的データ（タイプ・特性・メガストーン）の引き口。

`src/pokedb/type_chart.py`と同じ設計思想: ゲーム根幹ルールの静的データであり、
非公式の対戦統計・使用率データとは別物。

2026-12-10: メガストーン単位の表（`mega_stone_data.py`・自動生成）に切り替えた。
リザードン・ライチュウ（X/Y）やルカリオ・ガブリアス・アブソル（通常/Z）のように
1種類のポケモンに複数のメガシンカがあるため、ポケモン名だけでは1つに決められない。
決められないときは None を返す（呼び出し側は元のタイプのまま扱う）。
以前はリザードン＝メガリザードンX（ほのお/ドラゴン）で固定していた。
"""

from __future__ import annotations

import unicodedata

from src.pokedb.mega_stone_data import MEGA_STONES


def _norm(text: str) -> str:
    """全角・半角の違い（リザードナイトＸ / X）を吸収する。"""
    return unicodedata.normalize("NFKC", text or "").strip()


_BY_STONE: dict[str, dict] = {_norm(stone): {"stone": stone, **e} for stone, e in MEGA_STONES.items()}


def get_mega_by_stone(stone: str) -> dict | None:
    """メガストーン名から {stone, base, mega, ability, types} を引く。メガストーンでなければ None。"""
    return _BY_STONE.get(_norm(stone))


def megas_for_species(base_name_ja: str) -> list[dict]:
    """そのポケモンのメガシンカ（ストーン単位）の一覧。メガシンカしなければ空。"""
    return [e for e in _BY_STONE.values() if e["base"] == base_name_ja]


def find_mega_form(base_name_ja: str, text: str = "", stone: str | None = None) -> dict | None:
    """メガシンカ後の姿を1つに決める。決め手の優先順:
    1. メガシンカのメッセージ「リザードンは メガリザードンXに メガシンカした!」の姿の名前
       （実際の画面に出たものなので、登録した型より確か）
    2. 持っているメガストーン（そのポケモン用のストーンなら）
    3. そのポケモンのメガシンカが1種類しか無ければそれ
    決められなければ None。
    """
    candidates = megas_for_species(base_name_ja)
    if not candidates:
        return None
    by_text = _find_by_text(candidates, text) if text else None
    if by_text:
        return by_text
    if stone:
        entry = get_mega_by_stone(stone)
        if entry and entry["base"] == base_name_ja:
            return entry
    return candidates[0] if len(candidates) == 1 else None


def _find_by_text(candidates: list[dict], text: str) -> dict | None:
    if text:
        normalized = _norm(text)
        # 「メガリザードン」は X/Y どちらの名前にも含まれるので、長い名前から照合する
        hits = [e for e in sorted(candidates, key=lambda e: -len(e["mega"]))
                if _norm(e["mega"]) in normalized]
        if hits and (len(hits) == 1 or len(_norm(hits[0]["mega"])) > len(_norm(hits[1]["mega"]))):
            return hits[0]
    return None


def get_mega_types(base_name_ja: str, mega_name: str | None = None) -> list[str] | None:
    """メガシンカ後のタイプを引く。mega_name（メガリザードンX 等）が分かればその姿、
    無ければそのポケモンのメガシンカが1種類のときだけ返す。決められない・メガシンカしない
    ポケモンは None（呼び出し側は元のタイプをそのまま使うこと）。"""
    form = find_mega_form(base_name_ja, text=mega_name or "")
    return list(form["types"]) if form else None
