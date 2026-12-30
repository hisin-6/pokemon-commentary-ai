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


# ── 技の結果（move_effects）・まもる/ひるみ・スキャン結果の保存（2026-12-10） ──

def _panel(player=(), opponent=()):
    """戦況パネルのスナップショット。各要素は (名前, HP%, 状態異常)。"""
    def side(items):
        return [{"name": n, "hp_pct": hp, "status": st, "hp_text": None} for n, hp, st in items]
    return {"player": side(player), "opponent": side(opponent)}


class TestMoveEffects:
    def test_record_match_writes_and_replaces_effects(self, tmp_path):
        db = tmp_path / "s.sqlite"
        effect = {"action_seq": 1, "side": "相手", "pokemon": "エルフーン", "result": "damage",
                  "hp_before": 100.0, "hp_after": 40.0}
        record_match({"match_id": "m"}, [{"seq": 1, "kind": "move"}], db_path=db,
                     effects=[effect, effect])
        record_match({"match_id": "m"}, [{"seq": 1, "kind": "move"}], db_path=db, effects=[effect])
        assert _rows(db, "SELECT action_seq, pokemon, result, hp_before, hp_after FROM move_effects") == [
            (1, "エルフーン", "damage", 100.0, 40.0)]
        clear_match("m", db_path=db)
        assert _rows(db, "SELECT COUNT(*) FROM move_effects") == [(0,)]

    def test_effects_are_observed_until_next_move(self, tmp_path):
        """技から次の技までの区間の変化だけをその技の結果にする。"""
        p = _pipe(tmp_path)
        p._panel_state_history = [
            (9.0, _panel(player=[("ボーマンダ", 100.0, None)],
                         opponent=[("エルフーン", 100.0, None), ("ガブリアス", 100.0, None)])),
            (11.0, _panel(player=[("ボーマンダ", 100.0, None)],
                          opponent=[("エルフーン", 40.0, None), ("ガブリアス", 70.0, "やけど")])),
            (21.0, _panel(player=[("ボーマンダ", 50.0, None)],
                          opponent=[("エルフーン", 40.0, None), ("ガブリアス", 70.0, "やけど")])),
        ]
        p._protect_history = [(32.0, "相手側", "ガブリアス")]
        p._miss_history = [41.0]
        actions = [
            {"seq": 1, "event_time": 10.0, "kind": "move", "side": "自分", "pokemon": "ボーマンダ"},
            {"seq": 2, "event_time": 20.0, "kind": "move", "side": "相手", "pokemon": "ガブリアス"},
            {"seq": 3, "event_time": 30.0, "kind": "move", "side": "自分", "pokemon": "ボーマンダ"},
            {"seq": 4, "event_time": 40.0, "kind": "move", "side": "相手", "pokemon": "エルフーン"},
            {"seq": 5, "event_time": None, "kind": "faint", "side": "相手", "pokemon": "エルフーン"},
        ]

        effects = p._build_move_effects(actions)

        assert [(e["action_seq"], e["result"], e["side"], e["pokemon"],
                 e["hp_before"], e["hp_after"], e["detail"]) for e in effects] == [
            (1, "damage", "相手", "エルフーン", 100.0, 40.0, None),
            (1, "damage", "相手", "ガブリアス", 100.0, 70.0, None),
            (1, "status", "相手", "ガブリアス", None, None, "やけど"),
            (2, "damage", "自分", "ボーマンダ", 100.0, 50.0, None),
            (3, "protect", "相手", "ガブリアス", None, None, None),
            (4, "miss", None, None, None, None, None),
        ]

    def test_fainted_target_disappearing_from_panel_is_faint(self, tmp_path):
        p = _pipe(tmp_path)
        p._battle_tracker._opponent.append(FieldPokemon(name="エルフーン", fainted=True))
        p._panel_state_history = [
            (9.0, _panel(opponent=[("エルフーン", 30.0, None), ("ガブリアス", 100.0, None)])),
            (11.0, _panel(opponent=[("ガブリアス", 100.0, None)])),
        ]
        actions = [{"seq": 1, "event_time": 10.0, "kind": "move", "side": "自分", "pokemon": "ボーマンダ"}]
        effects = p._build_move_effects(actions)
        assert [(e["result"], e["pokemon"], e["hp_before"], e["hp_after"]) for e in effects] == [
            ("faint", "エルフーン", 30.0, 0.0)]

    def test_faint_after_unchanged_snapshot_is_recorded(self, tmp_path):
        """技のあと一度は元のHPのまま映ってから消えた場合も気絶にする（2026-12-29
        21-23-19: ふぶきでイエッサンのHPが先に更新され、ポリゴンＺの気絶が漏れた）。"""
        p = _pipe(tmp_path)
        p._battle_tracker._player.append(FieldPokemon(name="ポリゴンＺ", fainted=True))
        p._battle_tracker._player.append(FieldPokemon(name="イエッサン", on_field=True))
        p._panel_state_history = [
            (9.0, _panel(player=[("ポリゴンＺ", 45.0, None), ("イエッサン", 69.0, None)])),
            (13.0, _panel(player=[("ポリゴンＺ", 45.0, None), ("イエッサン", 28.0, None)])),
            (15.0, _panel(player=[("イエッサン", 28.0, None)])),
        ]
        actions = [{"seq": 1, "event_time": 10.0, "kind": "move", "side": "相手", "pokemon": "ユキメノコ"}]
        assert [(e["result"], e["pokemon"], e["hp_before"], e["hp_after"])
                for e in p._build_move_effects(actions)] == [
            ("damage", "イエッサン", 69.0, 28.0), ("faint", "ポリゴンＺ", 45.0, 0.0)]

    def test_switched_out_pokemon_is_not_faint(self, tmp_path):
        """控えに戻って消えただけのポケモンは気絶にしない。"""
        p = _pipe(tmp_path)
        p._battle_tracker._player.append(FieldPokemon(name="ポリゴンＺ"))
        p._panel_state_history = [
            (9.0, _panel(player=[("ポリゴンＺ", 45.0, None)])),
            (13.0, _panel(player=[("ポリゴンＺ", 45.0, None)])),
            (15.0, _panel(player=[("ボーマンダ", 100.0, None)])),
        ]
        actions = [{"seq": 1, "event_time": 10.0, "kind": "move", "side": "相手", "pokemon": "ユキメノコ"}]
        assert p._build_move_effects(actions) == []

    def test_users_own_faint_is_not_its_moves_effect(self, tmp_path):
        """技を使ったあと、すなあらし等で自分が倒れてもその技の結果にはしない。"""
        p = _pipe(tmp_path)
        p._battle_tracker._opponent.append(FieldPokemon(name="カイリュー", fainted=True))
        p._panel_state_history = [
            (9.0, _panel(opponent=[("カイリュー", 5.0, None)])),
            (25.0, _panel(opponent=[])),
        ]
        actions = [{"seq": 1, "event_time": 10.0, "kind": "move", "side": "相手", "pokemon": "カイリュー"}]
        assert p._build_move_effects(actions) == []

    def test_posthoc_writes_move_effects(self, tmp_path, monkeypatch):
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
        p._panel_state_history = [(9.0, _panel(opponent=[("エルフーン", 100.0, None)])),
                                  (11.0, _panel(opponent=[("エルフーン", 60.0, None)]))]
        p._now = lambda: 10.0
        p._record_action("move", "自分", "ガブリアス", detail="じしん", entry="T1:ガブリアスのじしん", turn="1")
        monkeypatch.setattr(pipeline_module, "_call_bedrock_text", lambda *a, **k: ("x", "a"))

        p._generate_posthoc_commentary()

        assert _rows(p._situation_db_path,
                     "SELECT a.detail, e.pokemon, e.hp_after FROM move_effects e "
                     "JOIN actions a ON a.match_id = e.match_id AND a.seq = e.action_seq") == [
            ("じしん", "エルフーン", 60.0)]


def _ocr_msg(text):
    return {"text": text, "confidence": 0.9, "bbox": [[0, 800], [600, 800], [600, 860], [0, 860]]}


def test_protect_and_flinch_are_logged_as_actions(tmp_path):
    from unittest.mock import MagicMock
    p = _pipe(tmp_path)
    p._protect_history, p._flinch_history = [], []
    clf = MagicMock()
    clf.classify.side_effect = lambda t: MagicMock(category="pokemon", score=100, canonical_ja=t)
    p._classifier = clf
    p._update_protect_history([_ocr_msg("相手のガブリアスは攻撃から身を守った!")])
    p._update_flinch_history([_ocr_msg("エルフーンはひるんで技が出せない!")])
    assert [(a["kind"], a["side"], a["pokemon"]) for a in p._action_log] == [
        ("protect", "相手", "ガブリアス"), ("flinch", "自分", "エルフーン")]


class TestScanCache:
    def _scanned(self, tmp_path):
        p = _pipe(tmp_path)
        p._render_sink = RenderSink(tmp_path / "scan")
        p._video_path = "D:/録画/battle.mp4"
        p._pending_render_events = [
            {"event_time": 5.0, "event_type": "move_single", "game_state": {"ocr_text": "x"},
             "battle_context": {"turn": 1, "screens": {"player": ("リフレクター", 5)},
                                "team_preview_hint": "古いヒント"},
             "move_log": ["T1:ガブリアスのじしん"], "render_context": {"turn": 1}},
        ]
        p._panel_state_history = [(4.0, _panel(opponent=[("エルフーン", 100.0, None)]))]
        p._protect_history = [(6.0, "相手側", "エルフーン")]
        p._miss_history = [7.0]
        p._flinch_history = [(8.0, "自分側", "ガブリアス")]
        p._sendout_history = [(3.0, "opponent", "エルフーン")]
        p._battle_tracker._opponent.append(FieldPokemon(name="エルフーン", fainted=True))
        return p

    def test_round_trip(self, tmp_path):
        p = self._scanned(tmp_path)
        p._save_scan_cache()

        q = _pipe(tmp_path)
        q._battle_result = None
        q._team_preview_hint = "新しいヒント"
        q._load_scan_cache(tmp_path / "scan")

        ev = q._pending_render_events[0]
        assert ev["move_log"] == ["T1:ガブリアスのじしん"]
        assert ev["battle_context"]["screens"]["player"][0] == "リフレクター"
        # 選出前チームプレビューは今の team_preview.json の内容に置き換える
        assert ev["battle_context"]["team_preview_hint"] == "新しいヒント"
        assert q._protect_history == [(6.0, "相手側", "エルフーン")]
        assert q._miss_history == [7.0]
        assert q._flinch_history == [(8.0, "自分側", "ガブリアス")]
        assert q._sendout_history == [(3.0, "opponent", "エルフーン")]
        assert q._panel_state_history == p._panel_state_history
        assert q._battle_tracker.fainted_names() == (set(), {"エルフーン"})
        assert q._battle_result == "勝ち"

    def test_interrupted_scan_is_not_saved(self, tmp_path):
        p = self._scanned(tmp_path)
        p._scan_interrupted = True
        p._save_scan_cache()
        assert not (tmp_path / "scan" / Pipeline.SCAN_CACHE_NAME).exists()

    def test_rerun_clears_old_cache(self, tmp_path):
        p = self._scanned(tmp_path)
        p._save_scan_cache()
        RenderSink(tmp_path / "scan")  # 同じフォルダでスキャンし直す
        assert not (tmp_path / "scan" / Pipeline.SCAN_CACHE_NAME).exists()

    def test_run_from_scan_generates_without_touching_db(self, tmp_path, monkeypatch):
        p = self._scanned(tmp_path)
        (tmp_path / "scan" / "timeline.jsonl").write_text('{"time": 5.0}\n', encoding="utf-8")
        p._save_scan_cache()
        record_match({"match_id": "battle", "outcome": "勝ち"},
                     [{"seq": 1, "kind": "move", "detail": "スキャン時の記録"}],
                     db_path=tmp_path / "s.sqlite")

        q = _pipe(tmp_path)
        q._render_sink = RenderSink(tmp_path / "video")
        q._video_path = "D:/録画/battle.mp4"
        q._situation_db_path = tmp_path / "s.sqlite"
        q._from_scan = True
        q._tts = None
        q._persona = "neutral"
        q._ec2_url = None
        q._classifier = None
        q._TARGET_HINT_MAX_WINDOW_SEC = 20.0
        monkeypatch.setattr(pipeline_module, "_call_bedrock_text", lambda *a, **k: ("実況です", "a"))

        q.run_from_scan(tmp_path / "scan")

        assert q._render_sink.count == 1
        assert (tmp_path / "video" / "timeline.jsonl").read_text(encoding="utf-8") == '{"time": 5.0}\n'
        assert _rows(tmp_path / "s.sqlite", "SELECT detail FROM actions") == [("スキャン時の記録",)]
        assert _rows(tmp_path / "s.sqlite", "SELECT COUNT(*) FROM situations") == [(0,)]


# ── フィールド・運の要素・特性/持ち物・交代の種類・手入力情報（2026-12-10） ──

def _msg(text):
    """メッセージボックスROI内のOCR結果1件。"""
    return {"text": text, "confidence": 0.9, "bbox": [[200, 800], [900, 800], [900, 860], [200, 860]]}


def _classifier(pokemon=(), abilities=(), items=(), ability_owners=None):
    from unittest.mock import MagicMock

    def classify(text):
        for category, names in (("pokemon", pokemon), ("ability", abilities), ("item", items)):
            if text in names:
                return MagicMock(category=category, score=100, canonical_ja=text)
        return MagicMock(category="unknown", score=0, canonical_ja=text)
    clf = MagicMock()
    clf.classify.side_effect = classify
    clf.can_have_ability.side_effect = lambda p, a: a in (ability_owners or {}).get(p, ())
    return clf


class TestField:
    def test_field_start_and_end(self, tmp_path):
        p = _pipe(tmp_path)
        p._battle_tracker.game_turn = 1
        p._update_battle_conditions([_msg("あしもと足下にくさ草がおいしげった!")])
        p._update_battle_conditions([_msg("あしもと足下にくさ草がおいしげった!")])  # 同じ表示の再読
        assert p._battle_tracker.to_context()["field"] == "グラスフィールド"
        p._battle_tracker.game_turn = 5
        p._update_battle_conditions([_msg("足あしもとえ去ったー")])
        assert "field" not in p._battle_tracker.to_context()
        assert [(a["kind"], a["pokemon"], a["side"]) for a in p._action_log] == [
            ("field", "グラスフィールド", None), ("field_end", "グラスフィールド", None)]

    def test_field_replaced_by_other_field(self, tmp_path):
        p = _pipe(tmp_path)
        p._update_battle_conditions([_msg("足下にくさ草がおいしげった!")])
        p._update_battle_conditions([_msg("あしもと足下にでんき電気がかけめぐる!")])
        assert p._battle_tracker._field == "エレキフィールド"
        assert [a["pokemon"] for a in p._action_log] == ["グラスフィールド", "エレキフィールド"]

    def test_field_expires_after_max_turns(self, tmp_path):
        p = _pipe(tmp_path)
        p._update_battle_conditions([_msg("足下にくさ草がおいしげった!")])
        p._battle_tracker.game_turn = 8
        assert "field" not in p._battle_tracker.to_context()

    def test_situation_records_field(self, tmp_path):
        p = _pipe(tmp_path)
        p._situation_db_path = tmp_path / "s.sqlite"
        p._record_situation_snapshot("m", {"event_time": 1.0, "event_type": "move_single",
                                           "battle_context": {"field": "グラスフィールド"},
                                           "game_state": {}})
        assert _rows(p._situation_db_path, "SELECT field FROM situations") == [("グラスフィールド",)]


class TestLuck:
    def _p(self, tmp_path):
        p = _pipe(tmp_path)
        p._critical_history = []
        p._classifier = _classifier(pokemon=("フシギバナ", "ボーマンダ", "ヒードラン", "ゲンガー"))
        return p

    def test_critical_with_target(self, tmp_path):
        p = self._p(tmp_path)
        p._update_luck_events([_msg("あいて相手のフシギバナのきゅうしょあ急所に当たった!")])
        p._update_luck_events([_msg("あいて相手のフシギバナのきゅうしょ急所に当たった!")])  # 再読
        p._update_luck_events([_msg("ボーマンダのきゅうしょ急所に当たった!")])
        assert [(a["kind"], a["side"], a["pokemon"]) for a in p._action_log] == [
            ("critical", "相手", "フシギバナ"), ("critical", "自分", "ボーマンダ")]

    def test_critical_without_name(self, tmp_path):
        p = self._p(tmp_path)
        p._update_luck_events([_msg("きゅうしょ急所にあ当たった!")])
        assert [(a["kind"], a["side"], a["pokemon"]) for a in p._action_log] == [("critical", None, None)]

    def test_move_description_is_not_critical(self, tmp_path):
        """技の説明欄（メッセージボックスの外）の「急所に当たりやすい」は拾わない。"""
        p = self._p(tmp_path)
        p._update_luck_events([{"text": "急所に当たりやすい", "confidence": 0.9,
                                "bbox": [[1300, 300], [1800, 300], [1800, 350], [1300, 350]]}])
        assert p._action_log == []

    def test_immobilized_reasons(self, tmp_path):
        p = self._p(tmp_path)
        p._update_luck_events([_msg("ヒードランはこおうご凍ってしまって動けない!")])
        p._update_luck_events([_msg("あいて相手のゲンガーはからだがしびれて動けない!")])
        p._update_luck_events([_msg("ボーマンダはぐうぐう眠っている")])
        assert [(a["kind"], a["side"], a["pokemon"], a["detail"]) for a in p._action_log] == [
            ("immobilized", "自分", "ヒードラン", "こおり"),
            ("immobilized", "相手", "ゲンガー", "まひ"),
            ("immobilized", "自分", "ボーマンダ", "ねむり")]

    def test_falling_asleep_is_not_immobilized(self, tmp_path):
        """「眠ってしまった」は眠り状態になっただけ（実機17-02-58で二重記録していた）。"""
        p = self._p(tmp_path)
        p._update_luck_events([_msg("あいて相手のゲンガーはねむ眠ってしまった!")])
        assert p._action_log == []

    def test_critical_is_a_move_effect(self, tmp_path):
        p = self._p(tmp_path)
        p._critical_history = [(11.0, "相手側", "フシギバナ")]
        actions = [{"seq": 1, "event_time": 10.0, "kind": "move", "side": "自分", "pokemon": "ボーマンダ"}]
        assert [(e["result"], e["side"], e["pokemon"]) for e in p._build_move_effects(actions)] == [
            ("critical", "相手", "フシギバナ")]


class TestAbilityItemPopups:
    def _p(self, tmp_path):
        p = _pipe(tmp_path)
        t = p._battle_tracker
        t._player += [FieldPokemon(name="ゴリランダー", on_field=True),
                      FieldPokemon(name="ライチュウ", on_field=True)]
        t._opponent += [FieldPokemon(name="ゲンガー", on_field=True)]
        p._classifier = _classifier(
            pokemon=("ゴリランダー",), abilities=("グラスメイカー", "ひらいしん", "のろわれボディ"),
            items=("たべのこし", "きあいのタスキ"),
            ability_owners={"ゴリランダー": ("グラスメイカー",), "ライチュウ": ("ひらいしん",),
                            "ゲンガー": ("のろわれボディ",)})
        return p

    def test_ability_owner_and_item(self, tmp_path):
        p = self._p(tmp_path)
        p._record_ability_popups({"player": "グラスメイカー", "opp": "のろわれボディ"})
        p._record_ability_popups({"player": "グラスメイカー"})  # 出たままの表示の再読
        p._record_ability_popups({"player": "たべのこし ゴリランダー 167/192", "opp": "きあいのタスキ"})
        assert [(a["kind"], a["side"], a["pokemon"], a["detail"]) for a in p._action_log] == [
            ("ability", "自分", "ゴリランダー", "グラスメイカー"),
            ("ability", "相手", "ゲンガー", "のろわれボディ"),
            ("item", "自分", None, "たべのこし"),        # 場に2匹いるので使い手は決めない
            ("item", "相手", "ゲンガー", "きあいのタスキ"),  # 場に1匹だけ
        ]

    def test_mega_ability_goes_to_mega_evolved(self, tmp_path):
        """メガシンカ後の特性はデータに無いので、場のメガシンカ個体を使い手にする。"""
        p = self._p(tmp_path)
        p._battle_tracker._opponent.append(FieldPokemon(name="ライチュウ", on_field=True, mega_evolved=True))
        p._classifier = _classifier(abilities=("エレキメイカー",), ability_owners={})
        p._record_ability_popups({"opp": "エレキメイカー"})
        assert [(a["side"], a["pokemon"]) for a in p._action_log] == [("相手", "ライチュウ")]

    def test_mega_ability_uses_mega_form_ability(self, tmp_path):
        """メガシンカした個体はメガ後の特性で見る（2026-12-11）。元の特性（ひらいしん）は
        もう出ないので、メガライチュウYがいても「ひらいしん」の使い手にはしない。"""
        p = self._p(tmp_path)
        p._battle_tracker._player = [
            FieldPokemon(name="ライチュウ", on_field=True, mega_evolved=True, mega_form="メガライチュウY"),
            FieldPokemon(name="ゴリランダー", on_field=True)]
        p._classifier = _classifier(abilities=("ノーガード", "ひらいしん"),
                                    ability_owners={"ライチュウ": ("ひらいしん",)})
        p._record_ability_popups({"player": "ノーガード"})
        p._record_ability_popups({"player": "ひらいしん"})
        assert [(a["detail"], a["pokemon"]) for a in p._action_log] == [
            ("ノーガード", "ライチュウ"), ("ひらいしん", None)]

    def test_mega_ability_beats_other_base_ability_owner(self, tmp_path):
        """メガ後の特性が姿のデータから分かれば、場のもう1匹がいても使い手に決まる。"""
        p = self._p(tmp_path)
        p._battle_tracker._opponent = [
            FieldPokemon(name="ライチュウ", on_field=True, mega_evolved=True, mega_form="メガライチュウX"),
            FieldPokemon(name="レジエレキ", on_field=True)]
        p._classifier = _classifier(abilities=("エレキメイカー",), ability_owners={})
        p._record_ability_popups({"opp": "エレキメイカー"})
        assert [(a["side"], a["pokemon"]) for a in p._action_log] == [("相手", "ライチュウ")]

    def test_mega_message_in_mirror_marks_opponent(self, tmp_path):
        """同名ミラー戦で「相手のライチュウは…メガシンカした」は相手の個体に付ける
        （2026-12-11・16-24-34は両方にライチュウ）。"""
        p = self._p(tmp_path)
        own = FieldPokemon(name="ライチュウ", on_field=True)
        opp = FieldPokemon(name="ライチュウ", on_field=True)
        p._battle_tracker._player = [own]
        p._battle_tracker._opponent = [opp]
        assert p._find_mega_slot("あいて相手のライチュウ") is opp
        assert p._find_mega_slot("ライチュウ", before="相手の") is opp
        assert p._find_mega_slot("ライチュウ") is own

    def test_unknown_owner_does_not_add_inferred_sendout(self, tmp_path):
        p = self._p(tmp_path)
        p._record_ability_popups({"player": "たべのこし"})
        _, actions = p._build_match_record("m")
        assert [(a["kind"], a["pokemon"]) for a in actions] == [("item", None)]


def test_switch_in_types(tmp_path):
    actions = [
        {"kind": "switch_in", "side": "自分", "pokemon": "A", "turn": "0", "tentative": 0},
        {"kind": "switch_in", "side": "相手", "pokemon": "X", "turn": "0", "tentative": 0},
        {"kind": "switch_in", "side": "自分", "pokemon": "B", "turn": "2", "tentative": 0},  # 自分から交代
        {"kind": "faint", "side": "相手", "pokemon": "X", "turn": "3", "tentative": 0},
        {"kind": "move", "side": "自分", "pokemon": "B", "turn": "3", "tentative": 0},
        {"kind": "switch_in", "side": "相手", "pokemon": "Y", "turn": "4", "tentative": 0},  # ひんし後
        {"kind": "switch_in", "side": "相手", "pokemon": "Z", "turn": "5", "tentative": 0},  # 交代
        {"kind": "switch_in", "side": "自分", "pokemon": "C", "turn": "5", "tentative": 1},  # 推定
    ]
    Pipeline._label_switch_ins(actions)
    assert [a.get("detail") for a in actions if a["kind"] == "switch_in"] == [
        "先発", "先発", "交代", "ひんし後", "交代", None]


def test_match_record_includes_manual_info_and_rating(tmp_path):
    from src.analytics.match_info import save_match_info
    from src.pokedb.team_preview import save_team_preview
    p = _pipe(tmp_path)
    p._render_sink = RenderSink(tmp_path / "out")
    save_team_preview(tmp_path / "out", ["ガブリアス"], ["エルフーン"])
    save_match_info(tmp_path / "out", {"build_name": "Big6", "regulation": "M-D"})
    p._match_rating = {"rating_before": 1662.513, "rating_after": 1680.801, "rating_delta": 18.288}
    match, _ = p._build_match_record("m")
    assert (match["build_name"], match["regulation"], match["rating_before"], match["rating_after"],
            match["rating_delta"], match["player_preview"], match["opponent_preview"]) == (
        "Big6", "M-D", 1662.513, 1680.801, 18.288, "ガブリアス", "エルフーン")


def test_rating_decimals_survive_old_integer_column(tmp_path):
    """先に整数の列で足してしまったDBでも、小数のレートがそのまま入る。"""
    from src.analytics.situation_warehouse import update_match_info
    db = tmp_path / "s.sqlite"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE matches (match_id TEXT PRIMARY KEY, player_team TEXT, opponent_team TEXT, "
                 "player_preview TEXT, opponent_preview TEXT, rating_before INTEGER, rating_after INTEGER)")
    conn.execute("INSERT INTO matches (match_id) VALUES ('m')")
    conn.commit()
    conn.close()
    assert update_match_info("m", {"rating_after": 1675.669, "rating_delta": -12.327}, db_path=db)
    assert _rows(db, "SELECT rating_after, rating_delta FROM matches") == [(1675.669, -12.327)]


def test_old_db_gets_new_columns(tmp_path):
    """列を足す前に作ったDBにも、開いたときに新しい列が足される（既存の行は残る）。"""
    db = tmp_path / "old.sqlite"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE situations (id INTEGER PRIMARY KEY AUTOINCREMENT, match_id TEXT NOT NULL, "
                 "event_time REAL, turn TEXT, event_type TEXT, player_pokemon TEXT, opponent_pokemon TEXT, "
                 "weather TEXT, screens_player TEXT, screens_opponent TEXT, trick_room INTEGER, "
                 "tailwind_player INTEGER, tailwind_opponent INTEGER, type_hint TEXT, hp_player TEXT, "
                 "hp_opponent TEXT, outcome TEXT)")
    conn.execute("CREATE TABLE matches (match_id TEXT PRIMARY KEY, outcome TEXT)")
    conn.execute("INSERT INTO matches VALUES ('old', '勝ち')")
    conn.commit()
    conn.close()
    record_situation({"match_id": "m", "field": "グラスフィールド"}, db_path=db)
    assert _rows(db, "SELECT match_id, outcome, build_name FROM matches") == [("old", "勝ち", None)]
    assert _rows(db, "SELECT field FROM situations") == [("グラスフィールド",)]


def test_from_scan_uses_preview_from_scan_dir(tmp_path, monkeypatch):
    from src.pokedb.team_preview import save_team_preview
    p = TestScanCache()._scanned(tmp_path)
    p._save_scan_cache()
    save_team_preview(tmp_path / "scan", [], ["エルフーン", "キラフロル"])

    q = _pipe(tmp_path)
    q._render_sink = RenderSink(tmp_path / "video")
    q._video_path = "D:/録画/battle.mp4"
    q._situation_db_path = tmp_path / "s.sqlite"
    q._from_scan = True
    q._tts = None
    q._persona = "neutral"
    q._ec2_url = None
    q._classifier = None
    q._team_preview_hint = ""
    seen = []
    monkeypatch.setattr(pipeline_module, "_call_bedrock_text",
                        lambda ec2, gs, et, h, bc, *a, **k: seen.append(bc.get("team_preview_hint")) or ("x", "a"))

    q.run_from_scan(tmp_path / "scan")

    assert (tmp_path / "video" / "team_preview.json").exists()
    assert seen and "キラフロル" in seen[0]


class TestMatchInfoFile:
    def test_save_load_and_clear(self, tmp_path):
        from src.analytics.match_info import load_match_info, save_match_info
        save_match_info(tmp_path, {"build_name": " Big6 ", "regulation": "M-D"})
        save_match_info(tmp_path, {"regulation": ""})  # 空にすると消える・構築名は残る
        assert load_match_info(tmp_path) == {"build_name": "Big6"}
        assert load_match_info(tmp_path / "無い") == {}

    def test_find_prefers_given_folder(self, tmp_path, monkeypatch):
        from src.analytics import match_info
        monkeypatch.setattr(match_info, "RECORD_ONLY_DIR", tmp_path / "rec")
        match_info.save_match_info(tmp_path / "rec" / "m", {"build_name": "解析側"})
        assert match_info.find_match_info("m", None) == {"build_name": "解析側"}
        match_info.save_match_info(tmp_path / "video", {"build_name": "動画側"})
        assert match_info.find_match_info("m", tmp_path / "video") == {"build_name": "動画側"}


class TestRatingReader:
    def test_parse_frame(self):
        from src.analytics.rating_reader import parse_frame_texts
        assert parse_frame_texts(["順位 16254位", "レート 1687.996"]) == (1687.996, None)
        assert parse_frame_texts(["レート1675.669", "-12.327"]) == (1675.669, -12.327)
        assert parse_frame_texts(["+18.288"]) == (None, 18.288)
        assert parse_frame_texts(["マスターボール級"]) == (None, None)

    def test_summarize_before_and_after(self):
        from src.analytics.rating_reader import summarize
        frames = [(None, None)] + [(1687.996, None)] * 5 + [(1687.996, -12.327), (1675.669, None)] * 1 \
            + [(1675.669, None)] * 10
        assert summarize(frames) == {"rating_before": 1687.996, "rating_after": 1675.669,
                                     "rating_delta": -12.327}

    def test_summarize_before_from_delta(self):
        """試合前の表示を読み逃しても、増減が読めていれば試合後から求める。"""
        from src.analytics.rating_reader import summarize
        frames = [(None, 18.288)] + [(1680.801, None)] * 8
        assert summarize(frames) == {"rating_before": 1662.513, "rating_after": 1680.801,
                                     "rating_delta": 18.288}

    def test_summarize_ignores_one_frame_misread(self):
        from src.analytics.rating_reader import summarize
        frames = [(1667.996, None)] + [(1687.996, None)] * 4 + [(1675.669, None)] * 6
        assert summarize(frames)["rating_before"] == 1687.996

    def test_summarize_before_shown_for_one_frame(self):
        """試合前が1フレームしか映らなくても使う（実機16-24-34: 0.1〜0.2秒だけ表示）。
        試合後より後に出た読み違いや、桁が崩れた値は試合前にしない。"""
        from src.analytics.rating_reader import summarize
        frames = [(166.194, None), (1664.194, None)] + [(1679.874, None)] * 5 + [(1678.874, None)] \
            + [(1679.874, None)] * 3
        assert summarize(frames)["rating_before"] == 1664.194
        assert summarize(frames)["rating_delta"] == 15.68

    def test_summarize_only_after(self):
        from src.analytics.rating_reader import summarize
        assert summarize([(1680.801, None)] * 3) == {"rating_before": None, "rating_after": 1680.801,
                                                    "rating_delta": None}
        assert summarize([(None, None)]) is None
