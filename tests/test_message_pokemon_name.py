"""繰り出し/気絶メッセージのポケモン名補正（2026-12-09）の単体テスト。

実機 2026-12-09_16-24-34 で発覚:
  - 「ブブレイズを繰り出した!」（ソウブレイズの誤読）が道具「ブレイズカセット」に
    負けてポケモン扱いされず、存在しないポケモンが相手の場に最後まで残った
  - 「ゼグレイプはたおれた!」（セグレイブの誤読）がどの候補にも当たらず、
    気絶メッセージの帰属先が見つからなかった
"""

import sqlite3

import pytest

from src.pipeline import BattlePhaseClassifier, BattleStateTracker, FieldPokemon, Pipeline
from src.pokedb.classifier import PokeClassifier, _fix_known_misread


@pytest.fixture(scope="module")
def clf(tmp_path_factory):
    db_path = tmp_path_factory.mktemp("pokedb_msg") / "test.sqlite"
    conn = sqlite3.connect(db_path)
    conn.executescript("""
        CREATE TABLE pokemon (
            id INTEGER PRIMARY KEY, name_ja TEXT NOT NULL, name_en TEXT NOT NULL,
            type1 TEXT, type2 TEXT, ability1 TEXT, ability2 TEXT, ability_hidden TEXT
        );
        CREATE TABLE moves (
            id INTEGER PRIMARY KEY, name_ja TEXT NOT NULL, name_en TEXT NOT NULL,
            category TEXT, power INTEGER
        );
        CREATE TABLE abilities (id INTEGER PRIMARY KEY, name_ja TEXT NOT NULL, name_en TEXT NOT NULL);
        CREATE TABLE items (id INTEGER PRIMARY KEY, name_ja TEXT NOT NULL, name_en TEXT NOT NULL);
        CREATE TABLE pokemon_moves (pokemon_id INTEGER, move_id INTEGER);

        INSERT INTO pokemon (id, name_ja, name_en) VALUES
          (1, 'ソウブレイズ', 'Ceruledge'),
          (2, 'セグレイブ', 'Baxcalibur'),
          (3, 'グレイシア', 'Glaceon'),
          (4, 'ポリゴンＺ', 'Porygon-Z'),
          (5, 'ライチュウ', 'Raichu'),
          (6, 'レジエレキ', 'Regieleki');
        INSERT INTO items VALUES (1, 'ブレイズカセット', 'Burn Drive');
    """)
    conn.commit()
    conn.close()
    return PokeClassifier(db_path=str(db_path))


class TestMatchPokemonName:
    def test_misread_that_classify_turns_into_item(self, clf):
        assert clf.classify("ブブレイズ").category != "pokemon"  # 前提: 従来は道具に化ける
        assert clf.match_pokemon_name("ブブレイズ") == "ソウブレイズ"

    def test_dakuten_misread_on_both_sides(self, clf):
        assert clf.match_pokemon_name("ゼグレイプ") == "セグレイブ"

    def test_halfwidth_alnum(self, clf):
        assert clf.match_pokemon_name("ポリゴンZ") == "ポリゴンＺ"

    def test_exact_name(self, clf):
        assert clf.match_pokemon_name("ライチュウ") == "ライチュウ"

    @pytest.mark.parametrize("text", ["", "4sは", "あいうえお", "ソウ"])
    def test_garbage_is_rejected(self, clf, text):
        assert clf.match_pokemon_name(text) is None


class TestPorygonZMisread:
    """2026-12-29実機: 「ポリゴンZ」が名前表示・メッセージとも「ボリゴンス」と読まれ、
    classify() が「不明」を返していた。"""

    @pytest.mark.parametrize("text", ["ポリゴンZ", "ポリゴンＺ", "ボリゴンス", "ボリゴンスの", "ボリゴンスは", "ボリゴンz", "ボリゴン2"])
    def test_classified_as_porygon_z(self, clf, text):
        r = clf.classify(text)
        assert (r.category, r.canonical_ja, r.confident) == ("pokemon", "ポリゴンＺ", True)
        assert clf.match_pokemon_name(text) == "ポリゴンＺ"

    @pytest.mark.parametrize("text", ["ボリゴンスピード", "ポリゴン２", "ポリゴン"])
    def test_other_text_is_not_rewritten(self, text):
        assert _fix_known_misread(text) == text

    @pytest.mark.parametrize("name", ["ボリゴンス", "ボリゴンz", "ボリゴン2"])
    def test_pivot_message_takes_it_off_the_field(self, clf, name):
        """「〜は 〇〇の元へ 戻っていく!」（ボルトチェンジ等）で控えに戻る。"""
        p = Pipeline.__new__(Pipeline)
        p._classifier = clf
        p._battle_tracker = BattleStateTracker()
        slot = FieldPokemon(name="ポリゴンＺ", on_field=True)
        p._battle_tracker._player.append(slot)
        p._phase_classifier = BattlePhaseClassifier()
        p._update_switch_out([{"text": t, "confidence": 0.9, "bbox": None}
                              for t in (f"{name}は", "もと", "もど", "ヒシンの元ヘ", "戻っていく!")])
        assert slot.on_field is False
        assert p._phase_classifier._faint_guard is True  # 次は代わりを選ぶ画面

    def test_status_message(self, clf):
        p = Pipeline.__new__(Pipeline)
        p._classifier = clf
        p._battle_tracker = BattleStateTracker()
        slot = FieldPokemon(name="ポリゴンＺ", on_field=True)
        p._battle_tracker._player.append(slot)
        p._handle_message_event({"type": "status", "pokemon": "ボリゴンス", "status": "やけど"})
        assert slot.status == "やけど"


class TestDDLariatMisread:
    """2026-12-29 21-40-58: 「ＤＤラリアット」が半角・小文字で読まれ、3回とも記録されなかった。"""

    @pytest.mark.parametrize("text", ["ddラリアット", "dラリアット", "dロラリアット", "DDラリアット", "ＤＤラリアット"])
    def test_rewritten_to_db_name(self, text):
        assert _fix_known_misread(text) == "ＤＤラリアット"


class TestHandleMessageEvent:
    def _pipe(self, clf):
        p = Pipeline.__new__(Pipeline)
        p._classifier = clf
        p._battle_tracker = BattleStateTracker()
        p._recent_sendouts = []
        p._sendout_history = []
        p._now = lambda: 100.0
        return p

    def test_misread_opponent_switch_in_is_corrected(self, clf):
        p = self._pipe(clf)
        p._handle_message_event({"type": "opponent_switch_in", "pokemon": "ブブレイズ"})
        assert [s.name for s in p._battle_tracker._opponent] == ["ソウブレイズ"]

    def test_unresolvable_opponent_switch_in_is_not_registered(self, clf):
        p = self._pipe(clf)
        p._handle_message_event({"type": "opponent_switch_in", "pokemon": "あいうえお"})
        assert p._battle_tracker._opponent == []

    def test_misread_opponent_faint_is_attributed(self, clf):
        p = self._pipe(clf)
        p._battle_tracker._opponent.append(FieldPokemon(name="セグレイブ", on_field=True))
        p._handle_message_event({"type": "opponent_faint", "pokemon": "ゼグレイプ"})
        assert p._battle_tracker._opponent[0].fainted is True

    @pytest.mark.parametrize("side,event", [("_player", "faint"), ("_opponent", "opponent_faint")])
    def test_faint_with_name_fragment_uses_roster_name(self, clf, side, event):
        """「ボ / マンダは / たおれた!」の切れ端を別のポケモンにしない（2026-12-29 21-29-27）。"""
        p = self._pipe(clf)
        p._action_log = []
        getattr(p._battle_tracker, side).append(FieldPokemon(name="ボーマンダ", on_field=True))
        p._handle_message_event({"type": event, "pokemon": "マンダ"})
        p._handle_message_event({"type": event, "pokemon": "ボーマンダ"})
        assert [a["pokemon"] for a in p._action_log] == ["ボーマンダ"]

    def test_message_events_are_logged_as_actions(self, clf):
        """繰り出し・気絶メッセージが戦況DBの行動ログに積まれる（2026-12-09）。"""
        p = self._pipe(clf)
        p._action_log = []
        p._handle_message_event({"type": "opponent_switch_in", "pokemon": "ブブレイズ"})
        p._handle_message_event({"type": "opponent_faint", "pokemon": "ソウブレイズ"})
        assert [(a["kind"], a["side"], a["pokemon"]) for a in p._action_log] == [
            ("switch_in", "相手", "ソウブレイズ"),
            ("faint", "相手", "ソウブレイズ"),
        ]


    @pytest.mark.parametrize("raw", ["ひにになれてる", "ラ"])
    def test_unresolvable_player_switch_in_is_not_registered(self, clf, raw):
        """名前が表示される前の二つ名や、名前の切れ端を自分のポケモンとして登録しない
        （実機2026-12-09_17-24-15・17-02-58）。"""
        p = self._pipe(clf)
        p._action_log = []
        p._handle_message_event({"type": "switch_in", "pokemon": raw})
        assert p._battle_tracker._player == []
        assert p._action_log == []
