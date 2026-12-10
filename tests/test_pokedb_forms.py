"""src/pokedb/forms.py（すがた違いの特性・技・2026-12-10）の単体テスト。"""

import sqlite3

from src.pokedb.forms import form_info, forms_for_species, pokemon_options


def _make_db(path, with_forms=True):
    conn = sqlite3.connect(path)
    conn.executescript("""
    CREATE TABLE pokemon (id INTEGER, name_ja TEXT, ability1 TEXT, ability2 TEXT, ability_hidden TEXT);
    CREATE TABLE moves (id INTEGER, name_ja TEXT);
    CREATE TABLE pokemon_moves (pokemon_id INTEGER, move_id INTEGER);
    INSERT INTO pokemon VALUES (157, 'バクフーン', 'もうか', NULL, 'もらいび');
    INSERT INTO pokemon VALUES (94, 'ゲンガー', 'のろわれボディ', NULL, NULL);
    INSERT INTO moves VALUES (1, 'ふんか'), (2, 'シャドーボール'), (3, 'かえんほうしゃ');
    INSERT INTO pokemon_moves VALUES (157, 1), (157, 3), (94, 2);
    """)
    if with_forms:
        conn.executescript("""
        CREATE TABLE pokemon_forms (id INTEGER PRIMARY KEY, base_pokemon_id INTEGER, base_name_ja TEXT,
            form_name TEXT, name_ja TEXT, type1 TEXT, type2 TEXT, abilities TEXT);
        CREATE TABLE pokemon_form_moves (form_id INTEGER, move_id INTEGER);
        INSERT INTO pokemon_forms VALUES (1, 157, 'バクフーン', 'ヒスイ', 'ヒスイバクフーン', 'ほのお', 'ゴースト',
            'もうか / おみとおし');
        INSERT INTO pokemon_form_moves VALUES (1, 1), (1, 2);
        """)
    conn.commit()
    conn.close()


def test_forms_and_options(tmp_path):
    db = tmp_path / "p.sqlite"
    _make_db(db)
    assert forms_for_species("バクフーン", db) == ["ヒスイ"]
    assert forms_for_species("ゲンガー", db) == []
    info = form_info("バクフーン", "ヒスイ", db)
    assert info["types"] == ["ほのお", "ゴースト"]
    # 基本のすがたとヒスイのすがたで特性・技の候補が変わる
    assert pokemon_options("バクフーン", "", db) == (["もうか", "もらいび"], ["かえんほうしゃ", "ふんか"])
    # すがたの技のデータが少ない（ロトムのフォルムは専用技だけ）ときは基本のすがたの技と合わせる
    assert pokemon_options("バクフーン", "ヒスイ", db) == (
        ["もうか", "おみとおし"], ["かえんほうしゃ", "ふんか", "シャドーボール"])
    # 無いすがたは基本のすがたの候補
    assert pokemon_options("バクフーン", "アローラ", db)[0] == ["もうか", "もらいび"]


def test_old_db_without_forms_table(tmp_path):
    db = tmp_path / "p.sqlite"
    _make_db(db, with_forms=False)
    assert forms_for_species("バクフーン", db) == []
    assert form_info("バクフーン", "ヒスイ", db) is None
    assert pokemon_options("バクフーン", "ヒスイ", db)[0] == ["もうか", "もらいび"]
    assert pokemon_options("バクフーン", "", tmp_path / "無い.sqlite") == ([], [])


def test_full_form_learnset_is_used_as_is(tmp_path, monkeypatch):
    """すがたの技のデータが十分にあれば、基本のすがたの技は混ぜない（ヒスイは覚えない技がある）。"""
    import src.pokedb.forms as forms
    db = tmp_path / "p.sqlite"
    _make_db(db)
    monkeypatch.setattr(forms, "_FULL_LEARNSET_MIN", 2)
    assert pokemon_options("バクフーン", "ヒスイ", db)[1] == ["ふんか", "シャドーボール"]
