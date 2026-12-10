"""src/pokedb/canonical_names.py（型の入力を図鑑DBの書き方にそろえる・2026-12-10）の単体テスト。"""

import sqlite3

from src.pokedb.canonical_names import canonical_name, canonicalize_set, name_key


def _db(path):
    conn = sqlite3.connect(path)
    conn.executescript("""
    CREATE TABLE items (name_ja TEXT); CREATE TABLE abilities (name_ja TEXT); CREATE TABLE moves (name_ja TEXT);
    INSERT INTO items VALUES ('きあいのタスキ'), ('たべのこし');
    INSERT INTO abilities VALUES ('いかく'), ('すなおこし');
    INSERT INTO moves VALUES ('ＤＤラリアット'), ('すてゼリフ'), ('おいかぜ'), ('１０まんばりき');
    """)
    conn.commit()
    conn.close()


def test_name_key():
    assert name_key("きあいのたすき") == name_key("きあいのタスキ")
    assert name_key("DDラリアット") == name_key("ＤＤラリアット")


def test_canonicalize(tmp_path):
    db = tmp_path / "p.sqlite"
    _db(db)
    entry = {"pokemon": "ガオガエン", "form": "", "item": "きあいのたすき", "ability": "いかく",
             "mega_ability": "", "moves": ["DDラリアット", "すてぜりふ", "10まんばりき", "おいかえ"]}
    fixed, unknown = canonicalize_set(entry, db)
    assert fixed["item"] == "きあいのタスキ"
    assert fixed["moves"] == ["ＤＤラリアット", "すてゼリフ", "１０まんばりき", "おいかえ"]
    # 似た名前への置き換えはしない（おいかえ→おいかぜ は推測になるので警告だけ）
    assert unknown == ["技「おいかえ」"]
    # 新しいメガストーンは図鑑DBの持ち物に無くても、メガストーン表の書き方にそろえる
    assert canonical_name("item", "ライチュウナイトY", db) == "ライチュウナイトＹ"
    assert canonical_name("item", "", db) is None
