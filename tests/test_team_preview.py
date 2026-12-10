"""src/pokedb/team_preview.py の単体テスト（2026-08-24新設）。

選出前チームプレビュー（自分・相手それぞれ6匹の種族名のみ）の保存・読み込み・
プロンプト用ヒント整形・自分の構築プリセットの保存/読込。
"""

import json
import sys
from pathlib import Path

_ROOT = str(Path(__file__).parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.pokedb.team_preview import (
    TEAM_PREVIEW_FILENAME,
    format_team_preview_hint,
    load_own_team_presets,
    load_team_preview,
    save_own_team_preset,
    save_team_preview,
)


class TestSaveLoadTeamPreview:
    def test_round_trip(self, tmp_path):
        save_team_preview(tmp_path, ["コノヨザル", "ガオガエン"], ["リザードン", "オオニューラ"])
        data = load_team_preview(tmp_path)
        assert data == {
            "own_team": ["コノヨザル", "ガオガエン"],
            "opponent_team": ["リザードン", "オオニューラ"],
            "own_sets": [],
            "opponent_sets": [],
        }

    def test_creates_missing_directory(self, tmp_path):
        target = tmp_path / "not_yet_created"
        save_team_preview(target, ["コノヨザル"], [])
        assert (target / TEAM_PREVIEW_FILENAME).exists()

    def test_blank_entries_excluded(self, tmp_path):
        """GUIで空欄のまま保存した場合、空文字は構築リストから除外する
        （6匹揃っていなくても保存できる仕様）。"""
        save_team_preview(tmp_path, ["コノヨザル", "", "ガオガエン"], ["", "", ""])
        data = load_team_preview(tmp_path)
        assert data["own_team"] == ["コノヨザル", "ガオガエン"]
        assert data["opponent_team"] == []

    def test_load_missing_file_returns_none(self, tmp_path):
        assert load_team_preview(tmp_path) is None

    def test_load_corrupt_file_returns_none(self, tmp_path):
        (tmp_path / TEAM_PREVIEW_FILENAME).write_text("not json{{{", encoding="utf-8")
        assert load_team_preview(tmp_path) is None

    def test_load_non_dict_json_returns_none(self, tmp_path):
        (tmp_path / TEAM_PREVIEW_FILENAME).write_text("[1, 2, 3]", encoding="utf-8")
        assert load_team_preview(tmp_path) is None

    def test_includes_created_at_timestamp(self, tmp_path):
        save_team_preview(tmp_path, ["コノヨザル"], [])
        raw = json.loads((tmp_path / TEAM_PREVIEW_FILENAME).read_text(encoding="utf-8"))
        assert "created_at" in raw


class TestFormatTeamPreviewHint:
    def test_both_sides_present(self):
        hint = format_team_preview_hint(
            {"own_team": ["コノヨザル", "ガオガエン"], "opponent_team": ["リザードン"]})
        assert hint == (
            "自分の構築（選出前・種族のみ）: コノヨザル / ガオガエン ／ "
            "相手の構築（選出前・種族のみ）: リザードン"
        )

    def test_only_opponent_present(self):
        hint = format_team_preview_hint({"own_team": [], "opponent_team": ["リザードン"]})
        assert "自分の構築" not in hint
        assert "相手の構築（選出前・種族のみ）: リザードン" in hint

    def test_both_empty_returns_empty_string(self):
        assert format_team_preview_hint({"own_team": [], "opponent_team": []}) == ""

    def test_missing_keys_treated_as_empty(self):
        assert format_team_preview_hint({}) == ""


class TestOwnTeamPresets:
    def test_save_and_load_round_trip(self, tmp_path):
        path = tmp_path / "own_team_presets.json"
        save_own_team_preset("いつもの構築", ["コノヨザル", "ガオガエン"], path=path)
        presets = load_own_team_presets(path=path)
        assert presets == {"いつもの構築": ["コノヨザル", "ガオガエン"]}

    def test_multiple_presets_coexist(self, tmp_path):
        path = tmp_path / "own_team_presets.json"
        save_own_team_preset("構築A", ["コノヨザル"], path=path)
        save_own_team_preset("構築B", ["ガオガエン"], path=path)
        presets = load_own_team_presets(path=path)
        assert set(presets.keys()) == {"構築A", "構築B"}

    def test_overwrites_same_name(self, tmp_path):
        path = tmp_path / "own_team_presets.json"
        save_own_team_preset("構築A", ["コノヨザル"], path=path)
        save_own_team_preset("構築A", ["ガオガエン"], path=path)
        presets = load_own_team_presets(path=path)
        assert presets == {"構築A": ["ガオガエン"]}

    def test_load_missing_file_returns_empty_dict(self, tmp_path):
        assert load_own_team_presets(path=tmp_path / "nope.json") == {}

    def test_load_corrupt_file_returns_empty_dict(self, tmp_path):
        path = tmp_path / "own_team_presets.json"
        path.write_text("not json{{{", encoding="utf-8")
        assert load_own_team_presets(path=path) == {}



class TestPreviewForDb:
    """選出前の6匹の戦況DBへの反映（2026-12-10）。"""

    def test_db_info_fills_own_team_from_build_preset(self, tmp_path):
        from src.pokedb.team_preview import match_info_for_db
        presets = tmp_path / "presets.json"
        save_own_team_preset("Big6", ["リザードン", "ガブリアス"], path=presets)
        preview = {"own_team": [], "opponent_team": ["エルフーン", "キラフロル"]}
        assert match_info_for_db(preview, "Big6", presets_path=presets) == {
            "player_preview": "リザードン / ガブリアス", "opponent_preview": "エルフーン / キラフロル"}
        # 自分の6匹を入力してあればそちらを使う
        assert match_info_for_db({"own_team": ["イダイトウ"], "opponent_team": []}, "Big6",
                                 presets_path=presets) == {"player_preview": "イダイトウ"}
        assert match_info_for_db(None) == {}

    def test_apply_to_db_after_scan(self, tmp_path):
        """スキャンした後に入力しても、戦況DBの試合に反映できる。"""
        import sqlite3
        from src.analytics.situation_warehouse import record_match
        from src.pokedb.team_preview import apply_team_preview_to_db
        db = tmp_path / "s.sqlite"
        record_match({"match_id": "2026-12-09 16-40-36", "player_team": "ガブリアス",
                      "opponent_team": "エルフーン", "mirror": 0}, [], db_path=db)
        scan = tmp_path / "scan"
        scan.mkdir()
        (scan / "render_info.json").write_text(
            json.dumps({"video": "D:\\ゲーム録画\\2026-12-09 16-40-36.mp4"}), encoding="utf-8")
        save_team_preview(scan, ["ガブリアス"], ["ガブリアス", "エルフーン"])

        assert apply_team_preview_to_db(scan, db_path=db) == "2026-12-09 16-40-36"
        conn = sqlite3.connect(db)
        row = conn.execute("SELECT player_preview, opponent_preview, mirror FROM matches").fetchone()
        conn.close()
        # 相手の6匹にガブリアスがいるので同名ミラーの目印も付け直す
        assert row == ("ガブリアス", "ガブリアス / エルフーン", 1)

    def test_apply_to_db_unknown_match(self, tmp_path):
        from src.pokedb.team_preview import apply_team_preview_to_db
        save_team_preview(tmp_path / "x", ["ガブリアス"], [])
        assert apply_team_preview_to_db(tmp_path / "x", db_path=tmp_path / "s.sqlite") is None


class TestTeamSets:
    """自分の構築の型（持ち物・特性・メガ後特性・技・2026-12-10）。"""

    def test_mega_ability_from_stone(self):
        from src.pokedb.team_preview import normalize_set
        e = normalize_set({"pokemon": "リザードン", "item": "リザードナイトＹ", "moves": ["ねっぷう", ""]})
        assert e["mega_ability"] == "ひでり"
        assert e["moves"] == ["ねっぷう"]
        # 手で入れたメガ後特性はそのまま
        assert normalize_set({"pokemon": "リザードン", "item": "リザードナイトＹ",
                              "mega_ability": "かたいツメ"})["mega_ability"] == "かたいツメ"
        # ほかのポケモンのストーンでは入れない
        assert normalize_set({"pokemon": "ガブリアス", "item": "リザードナイトＹ"})["mega_ability"] == ""

    def test_preset_sets_round_trip_keeps_other_builds(self, tmp_path):
        from src.pokedb.team_preview import load_own_team_sets
        presets = tmp_path / "presets.json"
        save_own_team_preset("Big6", ["リザードン", "ガブリアス"], path=presets,
                             sets=[{"pokemon": "リザードン", "item": "リザードナイトＸ", "ability": "もうか",
                                    "moves": ["フレアドライブ", "ドラゴンクロー"]}])
        save_own_team_preset("別構築", ["イダイトウ"], path=presets)  # 型なしで保存
        sets = load_own_team_sets("Big6", presets)
        assert [e["pokemon"] for e in sets] == ["リザードン", "ガブリアス"]
        assert sets[0]["mega_ability"] == "かたいツメ"
        assert sets[0]["moves"] == ["フレアドライブ", "ドラゴンクロー"]
        assert sets[1]["item"] == ""
        assert sets[0]["form"] == ""
        assert load_own_team_presets(presets) == {"Big6": ["リザードン", "ガブリアス"], "別構築": ["イダイトウ"]}
        # 古い形式（presets だけ）のファイルも読める
        old = tmp_path / "old.json"
        old.write_text(json.dumps({"presets": {"A": ["ゲンガー"]}}), encoding="utf-8")
        assert load_own_team_sets("A", old)[0]["pokemon"] == "ゲンガー"

    def test_preview_sets_take_priority(self, tmp_path):
        from src.pokedb.team_preview import team_sets_for_match
        presets = tmp_path / "presets.json"
        save_own_team_preset("Big6", ["リザードン"], path=presets,
                             sets=[{"pokemon": "リザードン", "item": "リザードナイトＸ"}])
        assert team_sets_for_match(None, "Big6", presets)[0]["item"] == "リザードナイトＸ"
        save_team_preview(tmp_path / "m", ["リザードン"], [],
                          own_sets=[{"pokemon": "リザードン", "item": "リザードナイトＹ"}, {"pokemon": "ゲンガー"}])
        preview = load_team_preview(tmp_path / "m")
        assert len(preview["own_sets"]) == 1  # 中身の無い型は書かない
        assert team_sets_for_match(preview, "Big6", presets)[0]["item"] == "リザードナイトＹ"

    def test_apply_sets_fills_item_owner(self, tmp_path):
        """持ち物の発動の使い手を、構築の持ち物から埋める（試合に出たポケモンだけ）。"""
        import sqlite3
        from src.analytics.situation_warehouse import record_match
        from src.pokedb.team_preview import apply_team_sets_to_db
        db = tmp_path / "s.sqlite"
        record_match({"match_id": "A", "player_team": "リザードン / エルフーン"},
                     [{"seq": 1, "side": "自分", "kind": "item", "detail": "きあいのタスキ"},
                      {"seq": 2, "side": "自分", "kind": "item", "detail": "オボンのみ"},
                      {"seq": 3, "side": "相手", "kind": "item", "detail": "きあいのタスキ"}], db_path=db)
        presets = tmp_path / "presets.json"
        save_own_team_preset("Big6", ["リザードン", "エルフーン", "ガブリアス"], path=presets, sets=[
            {"pokemon": "エルフーン", "item": "きあいのタスキ", "moves": ["おいかぜ"]},
            {"pokemon": "ガブリアス", "item": "オボンのみ"}])  # ガブリアスは出ていない
        assert apply_team_sets_to_db("A", None, "Big6", db_path=db, presets_path=presets) == 1
        assert apply_team_sets_to_db("A", None, "無い構築", db_path=db, presets_path=presets) is None
        conn = sqlite3.connect(db)
        owners = conn.execute("SELECT side, detail, pokemon FROM actions ORDER BY seq").fetchall()
        sets = conn.execute("SELECT side, pokemon, item, move1, move2 FROM match_team_sets").fetchall()
        conn.close()
        assert owners == [("自分", "きあいのタスキ", "エルフーン"), ("自分", "オボンのみ", None),
                          ("相手", "きあいのタスキ", None)]
        assert sets == [("自分", "エルフーン", "きあいのタスキ", "おいかぜ", None),
                        ("自分", "ガブリアス", "オボンのみ", None, None)]

    def test_form_is_kept(self, tmp_path):
        """すがた（ヒスイ 等）は型に残り、すがただけでも中身ありとして保存される。"""
        from src.pokedb.team_preview import load_own_team_sets
        presets = tmp_path / "presets.json"
        save_own_team_preset("B", ["バクフーン"], path=presets,
                             sets=[{"pokemon": "バクフーン", "form": "ヒスイ"}])
        assert load_own_team_sets("B", presets)[0]["form"] == "ヒスイ"


class TestOpponentForms:
    """相手のすがた（2026-12-10・相手のヒスイバクフーン等）。"""

    def test_round_trip_and_hint(self, tmp_path):
        save_team_preview(tmp_path, ["リザードン"], ["バクフーン", "ゲンガー"],
                          opponent_sets=[{"pokemon": "バクフーン", "form": "ヒスイ"}, {"pokemon": "ゲンガー"}])
        data = load_team_preview(tmp_path)
        assert [(e["pokemon"], e["form"]) for e in data["opponent_sets"]] == [("バクフーン", "ヒスイ")]
        assert format_team_preview_hint(data) == (
            "自分の構築（選出前・種族のみ）: リザードン ／ 相手の構築（選出前・種族のみ）: バクフーン(ヒスイ) / ゲンガー")

    def test_apply_opponent_forms_to_db(self, tmp_path):
        import sqlite3
        from src.analytics.situation_warehouse import record_match
        from src.pokedb.team_preview import apply_team_sets_to_db
        db = tmp_path / "s.sqlite"
        record_match({"match_id": "A", "opponent_team": "バクフーン"}, [], db_path=db)
        preview = {"own_team": [], "opponent_team": ["バクフーン"],
                   "opponent_sets": [{"pokemon": "バクフーン", "form": "ヒスイ"}]}
        assert apply_team_sets_to_db("A", preview, None, db_path=db,
                                     presets_path=tmp_path / "無い.json") == 0
        conn = sqlite3.connect(db)
        rows = conn.execute("SELECT side, pokemon, form, item FROM match_team_sets").fetchall()
        conn.close()
        assert rows == [("相手", "バクフーン", "ヒスイ", None)]


class TestLinkBuildName:
    """選出入力で読み込んだプリセット名をその試合の構築名にする（2026-12-10）。"""

    def test_link_and_apply_sets(self, tmp_path, monkeypatch):
        import sqlite3
        from src.analytics.situation_warehouse import record_match
        from src.pokedb.team_preview import apply_team_preview_to_db, link_build_name
        monkeypatch.chdir(tmp_path)  # data/own_team_presets.json・renders/_record_only を tmp に
        save_own_team_preset("雷鳴の森", ["アシレーヌ", "ボーマンダ"], path="data/own_team_presets.json",
                             sets=[{"pokemon": "アシレーヌ", "item": "たべのこし"}])
        db = tmp_path / "s.sqlite"
        record_match({"match_id": "A", "player_team": "アシレーヌ"},
                     [{"seq": 1, "side": "自分", "kind": "item", "detail": "たべのこし"}], db_path=db)
        scan = Path("renders/_record_only/A")
        save_team_preview(scan, ["アシレーヌ", "ボーマンダ"], [])

        assert link_build_name(scan, "雷鳴の森") == ("雷鳴の森", True)
        assert apply_team_preview_to_db(scan, db_path=db) == "A"
        conn = sqlite3.connect(db)
        assert conn.execute("SELECT build_name FROM matches").fetchone() == ("雷鳴の森",)
        assert conn.execute("SELECT pokemon FROM actions WHERE kind = 'item'").fetchone() == ("アシレーヌ",)
        conn.close()
        # ランチャー等で付けた別の構築名は上書きしない
        assert link_build_name(scan, "砂上の茶会") == ("雷鳴の森", False)
