"""戦況DBの試合サマリー（matches）と行動ログ（actions）の記録（2026-12-09）。"""

import sqlite3
from pathlib import Path

from src.analytics.situation_warehouse import clear_match, record_match, record_situation
from src.output.render_sink import RenderSink
from src.pipeline import BattleStateTracker, FieldPokemon, Pipeline
import src.pipeline as pipeline_module


def _rows(db, sql, *args):
    conn = sqlite3.connect(db)
    try:
        return conn.execute(sql, args).fetchall()
    finally:
        conn.close()


class TestWarehouse:
    def test_record_match_replaces_previous_rows(self, tmp_path):
        db = tmp_path / "s.sqlite"
        record_match({"match_id": "m", "outcome": "負け"},
                     [{"seq": 1, "kind": "move", "detail": "じしん"}] * 3, db_path=db)
        record_match({"match_id": "m", "outcome": "勝ち"},
                     [{"seq": 1, "kind": "move", "detail": "まもる"}], db_path=db)
        assert _rows(db, "SELECT outcome FROM matches") == [("勝ち",)]
        assert _rows(db, "SELECT detail FROM actions WHERE match_id='m'") == [("まもる",)]

    def test_clear_match_clears_all_tables(self, tmp_path):
        db = tmp_path / "s.sqlite"
        record_situation({"match_id": "m"}, db_path=db)
        record_match({"match_id": "m"}, [{"seq": 1, "kind": "faint"}], db_path=db)
        record_match({"match_id": "other"}, [{"seq": 1, "kind": "faint"}], db_path=db)
        assert clear_match("m", db_path=db) == 1
        assert _rows(db, "SELECT match_id FROM matches") == [("other",)]
        assert _rows(db, "SELECT match_id FROM actions") == [("other",)]


def _pipe(tmp_path, now=10.0):
    p = Pipeline.__new__(Pipeline)
    p._battle_tracker = BattleStateTracker()
    p._action_log = []
    p._move_effectiveness = {}
    p._render_sink = None
    p._game_mode = "champions"
    p._battle_result = "勝ち"
    p._battle_surrendered = True
    p._now = lambda: now
    return p


class TestBuildMatchRecord:
    def test_actions_and_summary(self, tmp_path):
        p = _pipe(tmp_path)
        p._battle_tracker.game_turn = 3
        p._battle_tracker._player.append(FieldPokemon(name="ガブリアス", on_field=True))
        p._battle_tracker._opponent.append(FieldPokemon(name="エルフーン", on_field=True))
        p._record_action("switch_in", "player", "ガブリアス")
        p._record_action("move", "自分", "ガブリアス", detail="じしん",
                         entry="T1:ガブリアスのじしん", turn="1")
        p._move_effectiveness["T1:ガブリアスのじしん"] = "バツグン"
        p._record_action("faint", "opponent", "エルフーン")

        match, actions = p._build_match_record("m")

        assert [(a["seq"], a["kind"], a["side"], a["pokemon"], a["tentative"]) for a in actions] == [
            (1, "switch_in", "自分", "ガブリアス", 0),
            (2, "move", "自分", "ガブリアス", 0),
            # 繰り出しが記録されていない相手は、最初の行動の直前に推定の繰り出しを補う
            (3, "switch_in", "相手", "エルフーン", 1),
            (4, "faint", "相手", "エルフーン", 0),
        ]
        assert actions[1]["detail"] == "じしん"
        assert actions[1]["turn"] == "1"
        assert actions[1]["effectiveness"] == "バツグン"
        assert match["outcome"] == "勝ち"
        assert match["surrendered"] == 1
        assert match["turns"] == 3
        assert match["game_mode"] == "champions"
        assert match["player_team"] == "ガブリアス"
        assert match["opponent_team"] == "エルフーン"
        assert match["mirror"] == 0

    def test_fainted_without_message_is_appended(self, tmp_path):
        """気絶メッセージを取りこぼし、HP等の別経路で気絶が確定した場合も行動ログに残す。"""
        p = _pipe(tmp_path)
        p._battle_tracker._opponent.append(FieldPokemon(name="ゲンガー", fainted=True))
        _, actions = p._build_match_record("m")
        assert [(a["kind"], a["side"], a["pokemon"], a["event_time"]) for a in actions] == [
            ("faint", "相手", "ゲンガー", None)]

    def test_mirror_flag(self, tmp_path):
        p = _pipe(tmp_path)
        p._battle_tracker._player.append(FieldPokemon(name="オオニューラ"))
        p._battle_tracker._opponent.append(FieldPokemon(name="オオニューラ"))
        match, _ = p._build_match_record("m")
        assert match["mirror"] == 1

    def test_mirror_flag_from_team_preview(self, tmp_path):
        """自分側の同名個体を認識できなくても、選出プレビューにいればミラー扱いにする。"""
        p = _pipe(tmp_path)
        p._render_sink = RenderSink(tmp_path / "out")
        (tmp_path / "out" / "team_preview.json").write_text(
            '{"own_team": ["オオニューラ"], "opponent_team": ["レジドラゴ"]}', encoding="utf-8")
        p._battle_tracker._opponent.append(FieldPokemon(name="オオニューラ"))
        match, _ = p._build_match_record("m")
        assert match["mirror"] == 1
        assert match["player_preview"] == "オオニューラ"

    def test_starter_switched_back_in_later_gets_tentative_sendout(self, tmp_path):
        """先発が後で出し直されても、最初の行動の前に推定の繰り出しを補う（2026-12-10）。"""
        p = _pipe(tmp_path)
        p._record_action("switch_in", "自分", "ヒードラン")
        p._record_action("mega_evolution", "自分", "ボーマンダ")
        p._record_action("move", "自分", "ボーマンダ", detail="ハイパーボイス")
        p._record_action("switch_in", "自分", "ゴリランダー")
        p._record_action("switch_in", "自分", "ボーマンダ")
        _, actions = p._build_match_record("m")
        assert [(a["kind"], a["pokemon"], a["tentative"]) for a in actions] == [
            ("switch_in", "ヒードラン", 0),
            ("switch_in", "ボーマンダ", 1),
            ("mega_evolution", "ボーマンダ", 0),
            ("move", "ボーマンダ", 0),
            ("switch_in", "ゴリランダー", 0),
            ("switch_in", "ボーマンダ", 0),
        ]

    def test_tentative_move_corrected_later(self, tmp_path):
        p = _pipe(tmp_path)
        p._record_action("move", "相手", "エルフーン", detail="おいかぜ",
                         entry="T2:エルフーンのおいかぜ", tentative=True, turn="2")
        # 後付け修正と同じ書き換え（_update_move_log 内の処理）
        for a in p._action_log:
            if a["entry"] == "T2:エルフーンのおいかぜ":
                a["pokemon"], a["tentative"] = "ペリッパー", False
        _, actions = p._build_match_record("m")
        move = [a for a in actions if a["kind"] == "move"][0]
        assert (move["pokemon"], move["tentative"]) == ("ペリッパー", 0)


def test_posthoc_writes_match_and_actions(tmp_path, monkeypatch):
    """後付け生成（--record-only含む）の最後に matches / actions が書かれる。"""
    p = _pipe(tmp_path)
    p._render_sink = RenderSink(tmp_path / "out")
    p._video_path = str(tmp_path / "battle.mp4")
    p._situation_db_path = tmp_path / "s.sqlite"
    p._record_only = True
    p._tts = None
    p._pending_render_events = [
        {"event_time": 1.0, "event_type": "battle_start", "game_state": {"ocr_text": ""},
         "battle_context": {}, "move_log": [], "render_context": None},
    ]
    p._record_action("move", "自分", "ガブリアス", detail="じしん", entry="T1:ガブリアスのじしん", turn="1")
    monkeypatch.setattr(pipeline_module, "_call_bedrock_text", lambda *a, **k: ("x", "a"))

    p._generate_posthoc_commentary()

    db = p._situation_db_path
    assert _rows(db, "SELECT match_id, outcome FROM matches") == [("battle", "勝ち")]
    assert _rows(db, "SELECT pokemon, detail FROM actions WHERE kind='move'") == [("ガブリアス", "じしん")]


def test_starting_lineup_is_logged_once(tmp_path):
    """バトル開始時に場にいるポケモンを繰り出しとして積む。直前に同じ繰り出しが
    積まれていれば重複させない（事前検出キャッシュ経由の先発が行動ログに無かった）。"""
    p = _pipe(tmp_path, now=100.0)
    p._SENDOUT_CARRYOVER_SEC = 25.0
    p._battle_tracker._player.append(FieldPokemon(name="ボーマンダ", on_field=True))
    p._battle_tracker._player.append(FieldPokemon(name="ヒードラン", on_field=True))
    p._battle_tracker._opponent.append(FieldPokemon(name="ヤバソチャ", on_field=True))
    p._battle_tracker._opponent.append(FieldPokemon(name="ゲンガー", on_field=False))
    p._record_action("switch_in", "player", "ボーマンダ")  # メッセージ経由で記録済み

    p._log_starting_lineup()

    assert [(a["side"], a["pokemon"]) for a in p._action_log] == [
        ("自分", "ボーマンダ"), ("自分", "ヒードラン"), ("相手", "ヤバソチャ")]


def test_interrupted_scan_does_not_touch_db(tmp_path, monkeypatch):
    """動画を途中で止めた場合、途中までのデータで前回の記録を上書きしない。"""
    p = _pipe(tmp_path)
    p._render_sink = RenderSink(tmp_path / "out")
    p._video_path = str(tmp_path / "battle.mp4")
    p._situation_db_path = tmp_path / "s.sqlite"
    p._record_only = True
    p._tts = None
    p._scan_interrupted = True
    record_match({"match_id": "battle", "outcome": "勝ち"},
                 [{"seq": 1, "kind": "move", "detail": "前回の記録"}], db_path=p._situation_db_path)
    p._pending_render_events = [
        {"event_time": 1.0, "event_type": "battle_start", "game_state": {"ocr_text": ""},
         "battle_context": {}, "move_log": [], "render_context": None},
    ]
    monkeypatch.setattr(pipeline_module, "_call_bedrock_text", lambda *a, **k: ("x", "a"))

    p._generate_posthoc_commentary()

    db = p._situation_db_path
    assert _rows(db, "SELECT detail FROM actions") == [("前回の記録",)]
    assert _rows(db, "SELECT COUNT(*) FROM situations") == [(0,)]


def test_battle_start_counts_as_turn_one(tmp_path):
    """バトル開始でT1を始め、先発の繰り出しはT0のまま記録する（2026-12-10）。"""
    p = _pipe(tmp_path)
    p._battle_tracker._player.append(FieldPokemon(name="ヒードラン", on_field=True))
    p._log_starting_lineup()
    p._start_first_turn()
    p._record_action("mega_evolution", "自分", "ボーマンダ")
    p._start_first_turn()  # 2回呼んでもT1のまま
    assert p._battle_tracker.game_turn == 1
    assert [(a["kind"], a["turn"]) for a in p._action_log] == [
        ("switch_in", "0"), ("mega_evolution", "1")]


def test_duplicate_faint_is_logged_once(tmp_path):
    """同じ気絶を誤読違いで2回拾っても1件にする。時間を空けた再気絶は残す（2026-12-10）。"""
    t = {"now": 319.5}
    p = _pipe(tmp_path)
    p._now = lambda: t["now"]
    p._record_action("faint", "opponent", "セグレイブ")
    t["now"] = 319.8
    p._record_action("faint", "相手", "セグレイブ")
    p._record_action("faint", "player", "セグレイブ")  # 陣営が違えば別の個体
    t["now"] = 400.0
    p._record_action("faint", "opponent", "セグレイブ")  # さいきのいのり後の再気絶
    assert [(a["side"], a["event_time"]) for a in p._action_log] == [
        ("相手", 319.5), ("自分", 319.8), ("相手", 400.0)]
