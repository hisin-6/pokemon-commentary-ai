"""scripts/launcher_core.py（試合ランチャーの画面以外の処理・2026-12-10）の単体テスト。"""

import json
import sys
from pathlib import Path

_SCRIPTS_DIR = str(Path(__file__).parent.parent / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import launcher_core as core  # noqa: E402
from src.analytics.situation_warehouse import record_match  # noqa: E402


def _touch(path: Path, text: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_settings_round_trip_and_defaults(tmp_path):
    path = tmp_path / "settings.json"
    assert core.load_settings(path) == core.DEFAULT_SETTINGS  # ファイルが無ければ既定値
    settings = dict(core.DEFAULT_SETTINGS, ec2_url="http://1.2.3.4:5000", tts="gsv")
    core.save_settings(dict(settings, unknown="x"), path)
    assert core.load_settings(path) == settings
    _touch(path, "壊れたJSON")
    assert core.load_settings(path) == core.DEFAULT_SETTINGS


def test_list_videos_newest_first(tmp_path):
    for name in ("2026-12-09 16-24-34.mp4", "2026-12-10 21-00-00.mp4", "memo.txt"):
        _touch(tmp_path / name)
    assert [p.name for p in core.list_videos(tmp_path)] == [
        "2026-12-10 21-00-00.mp4", "2026-12-09 16-24-34.mp4"]
    assert core.list_videos(tmp_path / "無い") == []


def test_collect_status(tmp_path):
    db = tmp_path / "s.sqlite"
    record_match({"match_id": "A", "outcome": "勝ち", "build_name": "Big6", "regulation": "M-D",
                  "rating_before": 1664.194, "rating_after": 1679.874, "rating_delta": 15.68},
                 [], db_path=db)
    record_match({"match_id": "B", "outcome": "負け"}, [], db_path=db)
    root = tmp_path / "proj"
    # A: 記録済み＋スキャン結果あり＋選出入力済み＋パス1済み
    _touch(root / "renders/_record_only/A/scan_cache.json", "{}")
    _touch(root / "renders/_record_only/A/team_preview.json", json.dumps({"own_team": []}))
    _touch(root / "renders/A/manifest.jsonl", "{}\n{}\n")
    _touch(root / "renders/A/fillers.jsonl", "")
    # B: 記録はあるがスキャン結果が無い（古い記録）

    statuses = core.collect_status([Path("v/A.mp4"), Path("v/B.mp4"), Path("v/C.mp4")],
                                   core.load_db_matches(db), root=root)
    a, b, c = statuses
    assert (a.record_label, a.outcome, a.build_label, a.rating_label, a.preview_label, a.render_label) == (
        "済", "勝ち", "Big6 / M-D", "1664.194→1679.874（+15.680）", "入力済", "フィラー済")
    assert a.render_steps == ["パス1済（2件）", "フィラー済"]
    assert (b.record_label, b.outcome, b.build_label, b.rating_label, b.preview_label, b.render_label) == (
        "済（要再スキャン）", "負け", "－", "－", "未入力", "－")
    assert (c.record_label, c.outcome) == ("未", None)


def test_commands():
    settings = dict(core.DEFAULT_SETTINGS, ec2_url="http://1.2.3.4:5000")
    rec = core.record_only_cmd("py", Path("D:/録画/A.mp4"), settings)
    assert rec[:4] == ["py", "src/pipeline.py", "--input", str(Path("D:/録画/A.mp4"))]
    assert "--record-only" in rec
    scan = core.from_scan_cmd("py", "A", settings)
    assert scan[scan.index("--from-scan") + 1] == str(Path("renders/_record_only/A"))
    assert scan[scan.index("--render-out") + 1] == str(Path("renders/A"))
    assert scan[scan.index("--ec2-url") + 1] == "http://1.2.3.4:5000"
    assert "--ec2-url" not in core.from_scan_cmd("py", "A", core.DEFAULT_SETTINGS)


def test_team_preview_cmd_prefers_existing_folder(tmp_path):
    new = core.MatchStatus(stem="A", video=Path("A.mp4"))
    assert core.team_preview_cmd("py", new)[-1] == str(Path("renders/_record_only/A"))
    done = core.MatchStatus(stem="A", video=Path("A.mp4"),
                            preview_dir=core.PROJECT_ROOT / "renders" / "A")
    assert core.team_preview_cmd("py", done)[-1] == str(Path("renders/A"))


def test_summary_log_filter():
    assert core.is_summary_line("12:00:00 [INFO] [DB記録のみ] 完了: match_id=A")
    assert core.is_summary_line("12:00:00 [WARNING] 何か")
    assert not core.is_summary_line("12:00:00 [INFO] [OCR] ゴリランダーの / ねこだまし!")


def test_old_render_folder_with_underscore(tmp_path):
    _touch(tmp_path / "renders/2026-09-06_21-31-02/2026-09-06_21-31-02_commentary_biim.mp4")
    _touch(tmp_path / "renders/2026-09-06_21-31-02/team_preview.json", json.dumps({"own_team": []}))
    (s,) = core.collect_status([Path("v/2026-09-06 21-31-02.mp4")], {}, root=tmp_path)
    assert (s.render_label, s.preview_label) == ("合成済", "入力済")


def test_rating_label_without_before():
    s = core.MatchStatus(stem="A", video=Path("A.mp4"), rating_after=1680.801)
    assert s.rating_label == "?→1680.801"


def test_build_info_from_file_before_db(tmp_path):
    """DB記録より前にランチャーで入れた構築名も一覧に出る（ファイルから読む）。"""
    _touch(tmp_path / "renders/_record_only/A/match_info.json", json.dumps({"build_name": "Big6"}))
    (s,) = core.collect_status([Path("v/A.mp4")], {}, root=tmp_path)
    assert s.build_label == "Big6"


def test_apply_build_info(tmp_path):
    import sqlite3
    db = tmp_path / "data" / "battle_situations.sqlite"
    record_match({"match_id": "A", "player_team": "リザードン", "opponent_team": "エルフーン"}, [], db_path=db)
    _touch(tmp_path / "data/own_team_presets.json",
           json.dumps({"presets": {"Big6": ["リザードン", "ガブリアス"]}}, ensure_ascii=False))
    assert core.apply_build_info("A", "Big6", "M-D", root=tmp_path, db_path=db)
    assert not core.apply_build_info("B", "Big6", "M-D", root=tmp_path, db_path=db)  # DBに無い試合
    assert json.loads((tmp_path / "renders/_record_only/B/match_info.json").read_text(encoding="utf-8")) == {
        "build_name": "Big6", "regulation": "M-D"}
    conn = sqlite3.connect(db)
    row = conn.execute("SELECT build_name, regulation, player_preview FROM matches").fetchone()
    conn.close()
    assert row == ("Big6", "M-D", "リザードン / ガブリアス")
    assert core.load_build_names(tmp_path) == ["Big6"]


def test_match_detail(tmp_path):
    db = tmp_path / "s.sqlite"
    record_match(
        {"match_id": "A", "outcome": "勝ち", "surrendered": 1, "turns": 4, "player_team": "オオニューラ",
         "opponent_team": "セグレイブ", "rating_before": 1664.194, "rating_after": 1679.874},
        [{"seq": 1, "event_time": 115.0, "turn": 0, "side": "自分", "pokemon": "オオニューラ",
          "kind": "switch_in", "detail": "先発"},
         {"seq": 2, "event_time": 301.5, "turn": 4, "side": "自分", "pokemon": "オオニューラ",
          "kind": "move", "detail": "インファイト", "effectiveness": "バツグン"},
         {"seq": 3, "event_time": 305.0, "turn": 4, "side": None, "pokemon": None, "kind": "critical"}],
        db_path=db,
        effects=[{"action_seq": 2, "side": "相手", "pokemon": "セグレイブ", "result": "faint",
                  "hp_before": 60.0, "hp_after": 0.0}])
    detail = core.load_match_detail("A", db)
    assert [(r["turn"], r["time"], r["text"]) for r in detail["rows"]] == [
        ("0", "1分55秒", "繰り出し（先発）"),
        ("4", "5分01秒", "インファイト（バツグン） → 相手セグレイブ 気絶 60%→0%"),
        ("4", "5分05秒", "急所")]
    assert core.match_summary_lines(detail["match"])[0] == (
        "勝敗: 勝ち（降参）　ターン数: 4　構築: －　レート: 1664.194→1679.874（+15.680）")
    assert core.load_match_detail("無い", db) is None
    assert core.load_match_detail("A", tmp_path / "無い.sqlite") is None


def test_describe_tentative_and_status():
    assert core.describe_action({"kind": "move", "detail": "でんじほう", "tentative": 1},
                                [{"side": "相手", "pokemon": "オオニューラ", "result": "status",
                                  "detail": "まひ"}]) == "でんじほう ※推定 → 相手オオニューラ 状態異常（まひ）"
    assert core.describe_action({"kind": "item", "detail": "きあいのタスキ"}) == "持ち物: きあいのタスキ"


def test_apply_build_info_copies_team_sets(tmp_path):
    """構築名を保存すると、その構築の型も戦況DBに写り、試合の中身に出る（2026-12-10）。"""
    db = tmp_path / "data" / "battle_situations.sqlite"
    record_match({"match_id": "A", "player_team": "リザードン"}, [], db_path=db)
    _touch(tmp_path / "data/own_team_presets.json", json.dumps({
        "presets": {"Big6": ["リザードン"]},
        "sets": {"Big6": {"リザードン": {"item": "リザードナイトＹ", "ability": "もうか",
                                          "moves": ["ねっぷう", "エアスラッシュ"]}}}}, ensure_ascii=False))
    assert core.apply_build_info("A", "Big6", "M-D", root=tmp_path, db_path=db)
    detail = core.load_match_detail("A", db)
    assert core.team_set_lines(detail["team_sets"]) == [
        "自分 リザードン @リザードナイトＹ（もうか→ひでり）: ねっぷう / エアスラッシュ"]


def test_team_set_lines_with_form():
    assert core.team_set_lines([{"side": "自分", "pokemon": "バクフーン", "form": "ヒスイ",
                                 "item": "こだわりスカーフ", "ability": "おみとおし", "move1": "ふんか"}]) == [
        "自分 バクフーン(ヒスイ) @こだわりスカーフ（おみとおし）: ふんか"]


def _set_mtime(path: Path, t: float) -> None:
    import os
    os.utime(path, (t, t))


def test_scan_stale_when_source_newer(tmp_path):
    """スキャンの後に src/ のコードを直したら「スキャンが古い」になる（2026-12-13）。
    実機 16-56-13: HPの読み方を直したのに --from-scan で回して結果が変わらなかった。"""
    cache = tmp_path / "renders/_record_only/A/scan_cache.json"
    _touch(cache, "{}")
    _touch(tmp_path / "src/pipeline.py")
    _touch(tmp_path / "src/__pycache__/pipeline.cpython-312.py")  # キャッシュは数えない
    _set_mtime(cache, 1000)
    _set_mtime(tmp_path / "src/pipeline.py", 2000)
    _set_mtime(tmp_path / "src/__pycache__/pipeline.cpython-312.py", 9999)
    (s,) = core.collect_status([Path("v/A.mp4")], {"A": {"outcome": "勝ち"}}, root=tmp_path)
    assert (s.scan_stale, s.record_label, s.render_mode) == (True, "済（スキャンが古い）", "stale")
    assert core.render_button_label([s]) == "動画化（要再スキャン）"

    _set_mtime(cache, 3000)  # スキャンし直した
    (s,) = core.collect_status([Path("v/A.mp4")], {"A": {"outcome": "勝ち"}}, root=tmp_path)
    assert (s.scan_stale, s.record_label, s.render_mode) == (False, "済", "ready")
    assert core.render_button_label([s]) == "動画化（パス1）"


def test_render_mode_without_scan(tmp_path):
    """スキャン結果が無ければ「スキャンから」（DB記録→パス1）。src/ が無くても古い扱いにしない。"""
    (s,) = core.collect_status([Path("v/A.mp4")], {}, root=tmp_path)
    assert (s.render_mode, s.scan_stale) == ("scan_first", False)
    assert core.render_button_label([s]) == "動画化（スキャンから）"
    assert core.render_button_label([s, s]) == "動画化（パス1）"  # 複数選んだときは変えない
    assert core.render_button_label([]) == "動画化（パス1）"


def test_gap_commentary_cmd_relative_path_and_dry_run():
    settings = dict(core.DEFAULT_SETTINGS, ec2_url="http://1.2.3.4:5000", persona="neutral")
    render_dir = core.PROJECT_ROOT / "renders" / "2026-12-09 16-56-13"
    cmd = core.gap_commentary_cmd("py", render_dir, settings, dry_run=True)
    assert cmd[1] == "scripts/generate_gap_commentary.py"
    assert cmd[2] == str(Path("renders/2026-12-09 16-56-13"))   # 空白入りでも1つの引数
    assert cmd[cmd.index("--ec2-url") + 1] == "http://1.2.3.4:5000"
    assert cmd[cmd.index("--persona") + 1] == "neutral"
    assert cmd[-1] == "--dry-run"
    assert "--dry-run" not in core.gap_commentary_cmd("py", render_dir, settings, dry_run=False)


def test_render_tts_engine(tmp_path):
    assert core.render_tts_engine(tmp_path) == "voicevox"          # 記録が無い古い素材
    (tmp_path / "render_info.json").write_text('{"tts_engine": "sbv2"}', encoding="utf-8")
    assert core.render_tts_engine(tmp_path) == "sbv2"


def test_summary_log_shows_filler_lines():
    assert core.is_summary_line("    140.2s（2分20秒）  おっ、ここで動いてきたね")
    assert core.is_summary_line("INFO 無言区間 12箇所: 0〜89s")
    assert core.is_summary_line("INFO dry-run のためここまで（fillers.jsonl 未更新）")
    assert not core.is_summary_line("INFO [OCR] 140.2s ボーマンダ")


def test_to_wsl_path():
    assert core.to_wsl_path(r"C:\Users\rotat\AITuberProject") == "/mnt/c/Users/rotat/AITuberProject"
    assert core.to_wsl_path("/mnt/c/x") == "/mnt/c/x"


def test_compose_and_spoiler_cmd_run_in_wsl_with_space_in_name():
    render_dir = core.PROJECT_ROOT / "renders" / "2026-12-09 16-56-13"
    cmd = core.compose_cmd(render_dir)
    assert cmd[:2] == ["wsl.exe", "--cd"]
    assert "--exec" in cmd                       # シェルを通さない＝空白入りの名前が割れない
    assert cmd[cmd.index("python3") + 1] == "scripts/render_commentary_video.py"
    assert "renders/2026-12-09 16-56-13" in cmd
    assert cmd[-2:] == ["--layout", "biim"]
    spoiler = core.spoiler_check_cmd(render_dir)
    assert spoiler[-2:] == ["scripts/check_spoilers.py", "renders/2026-12-09 16-56-13"]


def test_summary_log_shows_spoiler_timeline_and_compose():
    assert core.is_summary_line(" ★F  310.0s ドリュウズを倒して")
    assert core.is_summary_line(" EV  275.9s ドリュウズには")
    assert core.is_summary_line("INFO 合成完了: renders/x/x_commentary_biim.mp4")


def test_pending_tts_count_and_render_steps(tmp_path):
    assert core.pending_tts_count(tmp_path) == 0                    # パス1前
    rows = [{"seq": 1, "tts_pending": True}, {"seq": 2, "duration": 1.2}, {"seq": 3, "tts_pending": True}]
    (tmp_path / "manifest.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    assert core.pending_tts_count(tmp_path) == 2
    assert core.render_steps(tmp_path) == ["パス1済（3件）", "音声待ち（2件）"]
    (tmp_path / "manifest.jsonl").write_text('{"seq": 1, "duration": 1.0}\n', encoding="utf-8")
    assert core.render_steps(tmp_path) == ["パス1済（1件）"]


def test_synthesize_tts_cmd_relative_path_and_force():
    render_dir = core.PROJECT_ROOT / "renders" / "2026-12-09 16-56-13"
    cmd = core.synthesize_tts_cmd("py", render_dir)
    assert cmd == ["py", "scripts/synthesize_tts.py", str(Path("renders/2026-12-09 16-56-13"))]
    assert core.synthesize_tts_cmd("py", render_dir, force=True)[-1] == "--force"


def test_gsv_server_cmd_and_health_url():
    cmd = core.gsv_server_cmd(core.DEFAULT_SETTINGS)
    assert cmd[0].endswith("python.exe") and cmd[1] == "scripts/gsv_server.py"
    assert core.gsv_server_cmd(dict(core.DEFAULT_SETTINGS, gsv_python="X"))[0] == "X"
    assert core.GSV_HEALTH_URL.endswith(":5200/health")
    assert not core.gsv_running("http://127.0.0.1:9/health", timeout=0.2)


def test_summary_log_shows_synthesize_lines():
    assert core.is_summary_line("INFO [合成] 3/46 #5 move_used t=40.1s 速さ1.25 (2.1秒) おっ")
    assert core.is_summary_line("INFO パス1.2 完了: 46件を合成（収まらず速くした 2件・それでも次の実況にかかる 0件）")
    assert core.is_summary_line("INFO 合成待ちの実況はありません（作り直すなら --force）")
