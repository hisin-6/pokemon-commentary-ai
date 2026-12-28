"""試合ランチャー（scripts/match_launcher_gui.py）の画面以外の処理（2026-12-10）。

動画フォルダの試合一覧と、試合ごとの進み具合（戦況DBへの記録・選出とレートの入力・
動画化）を集め、各工程のコマンドを組み立てる。tkinter を使わないので WSL でもテストできる。
"""

from __future__ import annotations

import json
import re
import sqlite3
import sys
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RECORD_ONLY_DIR = Path("renders/_record_only")   # --record-only の出力先（プロジェクトからの相対）
RENDERS_DIR = Path("renders")
SOURCE_DIR = Path("src")                         # スキャンの処理が入っているフォルダ
SITUATION_DB = Path("data/battle_situations.sqlite")
SCAN_CACHE_NAME = "scan_cache.json"               # Pipeline.SCAN_CACHE_NAME と同じ
TEAM_PREVIEW_NAME = "team_preview.json"           # src.pokedb.team_preview と同じ
MATCH_INFO_NAME = "match_info.json"               # src.analytics.match_info と同じ
VIDEO_SUFFIXES = (".mp4", ".mkv", ".mov")
SBV2_HEALTH_URL = "http://127.0.0.1:5100/health"
GSV_HEALTH_URL = "http://127.0.0.1:5200/health"   # scripts/gsv_server.py の DEFAULT_PORT

# 設定はリポジトリの外（ユーザーのホーム）に置く。EC2のURL等をgitに載せないため
SETTINGS_PATH = Path.home() / ".aituber_match_launcher.json"
DEFAULT_SETTINGS = {
    "video_dir": r"D:\ゲーム録画",
    "ec2_url": "",
    "tts": "sbv2",
    "persona": "neutral",
    "game_mode": "champions",
    "sbv2_python": r"C:\Users\rotat\Style-Bert-VITS2\venv\Scripts\python.exe",
    "gsv_python": r"C:\Users\rotat\GPT-SoVITS\GPT-SoVITS-v2pro-20250604\runtime\python.exe",
    "last_regulation": "",
}
TTS_ENGINES = ("sbv2", "gsv", "voicevox")


def load_settings(path: Path = SETTINGS_PATH) -> dict:
    settings = dict(DEFAULT_SETTINGS)
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(data, dict):
            settings.update({k: v for k, v in data.items() if k in DEFAULT_SETTINGS})
    except (OSError, ValueError):
        pass
    return settings


def save_settings(settings: dict, path: Path = SETTINGS_PATH) -> None:
    data = {k: settings.get(k, v) for k, v in DEFAULT_SETTINGS.items()}
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def list_videos(video_dir: Path | str) -> list[Path]:
    """動画フォルダの動画を新しい順（ファイル名＝録画日時の降順）で返す。"""
    folder = Path(video_dir)
    if not folder.is_dir():
        return []
    return sorted((p for p in folder.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES),
                  key=lambda p: p.name, reverse=True)


def load_db_matches(db_path: Path | str = SITUATION_DB) -> dict[str, dict]:
    """戦況DBの matches を match_id → 行 で返す（DBや表が無ければ空）。"""
    path = Path(db_path)
    if not path.exists():
        return {}
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        return {row["match_id"]: dict(row) for row in conn.execute("SELECT * FROM matches")}
    except sqlite3.OperationalError:
        return {}
    finally:
        conn.close()


@dataclass
class MatchStatus:
    stem: str
    video: Path
    recorded: bool = False          # 戦況DBに試合がある
    scanned: bool = False           # scan_cache.json がある（--from-scan できる）
    scan_stale: bool = False        # scan_cache.json が src/ のコードより古い（2026-12-13）
    outcome: str | None = None
    preview_dir: Path | None = None  # team_preview.json があるフォルダ
    build_name: str | None = None
    regulation: str | None = None
    rating_before: float | None = None
    rating_after: float | None = None
    rating_delta: float | None = None
    render_steps: list[str] = field(default_factory=list)  # 動画化の済んだ工程

    @property
    def record_label(self) -> str:
        if self.recorded and self.scanned:
            return "済（スキャンが古い）" if self.scan_stale else "済"
        if self.recorded:
            return "済（要再スキャン）"  # スキャン結果が無いので --from-scan はできない
        return "未"

    @property
    def render_mode(self) -> str:
        """動画化ボタンを押したときの動き（2026-12-13）。
        scan_first: スキャン結果が無い → DB記録（スキャン）→パス1を続けて行う
        stale:      スキャン結果がコードより古い → スキャンし直すか選ばせる
        ready:      そのまま --from-scan でパス1"""
        if not self.scanned:
            return "scan_first"
        return "stale" if self.scan_stale else "ready"

    @property
    def preview_label(self) -> str:
        return "入力済" if self.preview_dir is not None else "未入力"

    @property
    def build_label(self) -> str:
        parts = [p for p in (self.build_name, self.regulation) if p]
        return " / ".join(parts) if parts else "－"

    @property
    def rating_label(self) -> str:
        if self.rating_after is None:
            return "－"
        if self.rating_before is None:
            return f"?→{self.rating_after:.3f}"
        delta = self.rating_delta if self.rating_delta is not None else self.rating_after - self.rating_before
        return f"{self.rating_before:.3f}→{self.rating_after:.3f}（{delta:+.3f}）"

    @property
    def render_label(self) -> str:
        return self.render_steps[-1] if self.render_steps else "－"


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def render_steps(render_dir: Path) -> list[str]:
    """動画用フォルダ（renders/<動画名>）で済んでいる工程を順に返す。"""
    steps = []
    manifest = render_dir / "manifest.jsonl"
    if manifest.exists():
        lines = [ln for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
        steps.append(f"パス1済（{len(lines)}件）")
        pending = pending_tts_count(render_dir)
        if pending:
            steps.append(f"音声待ち（{pending}件）")
    if (render_dir / "fillers.jsonl").exists():
        steps.append("フィラー済")
    if any(render_dir.glob("*_commentary_biim.mp4")):
        steps.append("合成済")
    return steps


def find_render_dir(stem: str, root: Path = PROJECT_ROOT) -> Path:
    """動画用フォルダを返す。以前の動画は「日付_時刻」（空白を _ にした名前）で
    作っていたので、そちらがあればそれを使う。どちらも無ければ renders/<動画名>。"""
    for name in (stem, stem.replace(" ", "_")):
        if (root / RENDERS_DIR / name).is_dir():
            return root / RENDERS_DIR / name
    return root / RENDERS_DIR / stem


def newest_source_mtime(root: Path = PROJECT_ROOT) -> float | None:
    """src/ の中のPythonファイルでいちばん新しい更新時刻。無ければNone。"""
    times = [p.stat().st_mtime for p in (root / SOURCE_DIR).rglob("*.py")
             if "__pycache__" not in p.parts]
    return max(times) if times else None


def is_scan_stale(scan_cache: Path, source_mtime: float | None) -> bool:
    """スキャン結果が、スキャンの後に直したコードより古いか（2026-12-13）。
    --from-scan は動画を読み直さないので、HPやターンの読み方を直しても
    スキャンし直さない限り結果に出ない（16-56-13で実際にハマった）。"""
    if source_mtime is None or not scan_cache.exists():
        return False
    return scan_cache.stat().st_mtime < source_mtime


def render_button_label(statuses: list[MatchStatus]) -> str:
    """選んだ試合に合わせた動画化ボタンの名前。1試合を選んだときだけ変える。"""
    if len(statuses) != 1:
        return "動画化（パス1）"
    return {"scan_first": "動画化（スキャンから）",
            "stale": "動画化（要再スキャン）"}.get(statuses[0].render_mode, "動画化（パス1）")


def collect_status(videos: list[Path], db_matches: dict[str, dict],
                   root: Path = PROJECT_ROOT) -> list[MatchStatus]:
    out = []
    source_mtime = newest_source_mtime(root)
    for video in videos:
        stem = video.stem
        record_dir = root / RECORD_ONLY_DIR / stem
        render_dir = find_render_dir(stem, root)
        row = db_matches.get(stem) or {}
        manual = _read_json(record_dir / MATCH_INFO_NAME)
        status = MatchStatus(stem=stem, video=video, recorded=bool(row),
                             scanned=(record_dir / SCAN_CACHE_NAME).exists(),
                             scan_stale=is_scan_stale(record_dir / SCAN_CACHE_NAME, source_mtime),
                             outcome=row.get("outcome"),
                             build_name=row.get("build_name") or manual.get("build_name"),
                             regulation=row.get("regulation") or manual.get("regulation"),
                             rating_before=row.get("rating_before"),
                             rating_after=row.get("rating_after"),
                             rating_delta=row.get("rating_delta"))
        for folder in (record_dir, render_dir):
            if (folder / TEAM_PREVIEW_NAME).exists():
                status.preview_dir = folder
                break
        status.render_steps = render_steps(render_dir)
        out.append(status)
    return out


def record_only_cmd(python: str, video: Path, settings: dict) -> list[str]:
    return [python, "src/pipeline.py", "--input", str(video),
            "--end-model", "runs/detect/train_end_screen2/weights/best.pt", "--conf", "0.3",
            "--game-mode", settings.get("game_mode", "champions"), "--record-only"]


def from_scan_cmd(python: str, stem: str, settings: dict) -> list[str]:
    cmd = [python, "src/pipeline.py",
           "--from-scan", str(RECORD_ONLY_DIR / stem), "--render-out", str(RENDERS_DIR / stem),
           "--game-mode", settings.get("game_mode", "champions"),
           "--persona", settings.get("persona", "neutral"),
           "--tts", settings.get("tts", "sbv2"), "--debug-prompts"]
    if settings.get("ec2_url"):
        cmd += ["--ec2-url", settings["ec2_url"]]
    return cmd


def gap_commentary_cmd(python: str, render_dir: Path, settings: dict, dry_run: bool) -> list[str]:
    """パス1.5（無言区間のフィラー生成・2026-12-14）。dry_run=True は文面を出すだけで
    fillers.jsonl を書かない（音声合成もしない）。persona はパス1と同じ設定値を使う。"""
    try:
        rel = render_dir.relative_to(PROJECT_ROOT)
    except ValueError:
        rel = render_dir
    cmd = [python, "scripts/generate_gap_commentary.py", str(rel),
           "--ec2-url", settings.get("ec2_url", ""),
           "--persona", settings.get("persona", "neutral")]
    if dry_run:
        cmd.append("--dry-run")
    return cmd


def to_wsl_path(path: Path | str) -> str:
    """Windows のパス（C:\\Users\\...）を WSL から見えるパス（/mnt/c/Users/...）にする。"""
    raw = str(path).replace("\\", "/")
    if len(raw) >= 2 and raw[1] == ":":
        return f"/mnt/{raw[0].lower()}{raw[2:]}"
    return raw


def wsl_python_cmd(script: str, args: list[str], root: Path = PROJECT_ROOT) -> list[str]:
    """WSL の python3 でスクリプトを動かすコマンド（2026-12-14）。パス2は ffmpeg と字幕フォントの
    指定が WSL 前提なので、Windows のランチャーからは wsl.exe 経由で呼ぶ。
    --exec でシェルを通さないので、空白の入った動画名もそのまま1つの引数で渡る。"""
    return ["wsl.exe", "--cd", to_wsl_path(root), "--exec",
            "env", "PYTHONUNBUFFERED=1", "PYTHONIOENCODING=utf-8",
            "python3", script, *args]


def _rel_posix(render_dir: Path) -> str:
    try:
        return render_dir.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return to_wsl_path(render_dir)


def spoiler_check_cmd(render_dir: Path) -> list[str]:
    """ネタバレ検査（check_spoilers.py）。exit 1＝技名の先読み疑いあり。"""
    return wsl_python_cmd("scripts/check_spoilers.py", [_rel_posix(render_dir)])


def compose_cmd(render_dir: Path) -> list[str]:
    """パス2（biim風合成）。"""
    return wsl_python_cmd("scripts/render_commentary_video.py", [_rel_posix(render_dir), "--layout", "biim"])


def render_tts_engine(render_dir: Path) -> str:
    """パス1が使った音声合成エンジン（render_info.json の tts_engine・無ければ voicevox）。"""
    return _read_json(render_dir / "render_info.json").get("tts_engine", "voicevox")


def pending_tts_count(render_dir: Path) -> int:
    """manifest.jsonl に残っている音声合成待ち（tts_pending・--tts gsv のパス1）の件数。"""
    manifest = render_dir / "manifest.jsonl"
    if not manifest.exists():
        return 0
    count = 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            if json.loads(line).get("tts_pending"):
                count += 1
        except json.JSONDecodeError:
            continue
    return count


def synthesize_tts_cmd(python: str, render_dir: Path, force: bool = False) -> list[str]:
    """パス1.2（GPT-SoVITSで音声をまとめて合成・ADR-011・2026-12-17）。"""
    try:
        rel = render_dir.relative_to(PROJECT_ROOT)
    except ValueError:
        rel = render_dir
    cmd = [python, "scripts/synthesize_tts.py", str(rel)]
    if force:
        cmd.append("--force")
    return cmd


def team_preview_cmd(python: str, status: MatchStatus) -> list[str]:
    # 入力済みならそのフォルダ、まだなら解析用フォルダに保存する（戦況DBにすぐ反映され、
    # --from-scan でも使われる）
    folder = status.preview_dir or (PROJECT_ROOT / RECORD_ONLY_DIR / status.stem)
    try:
        folder = folder.relative_to(PROJECT_ROOT)
    except ValueError:
        pass
    return [python, "scripts/team_preview_gui.py", "--render-dir", str(folder)]


def read_ratings_cmd(python: str, videos: list[Path]) -> list[str]:
    return [python, "scripts/read_ratings.py", *[str(v) for v in videos]]


def apply_build_info(stem: str, build_name: str, regulation: str,
                     root: Path = PROJECT_ROOT, db_path: Path | None = None) -> bool:
    """構築名・レギュレーションを解析用フォルダの match_info.json に保存し、戦況DBにも
    反映する（2026-12-10）。自分の選出前の6匹が未入力なら構築名のプリセットで補う。
    Returns: 戦況DBにその試合があって反映できたら True（無くてもファイルには保存する）。
    """
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from src.analytics.match_info import save_match_info
    from src.analytics.situation_warehouse import update_match_info
    from src.pokedb.team_preview import apply_team_sets_to_db, load_team_preview, match_info_for_db

    record_dir = root / RECORD_ONLY_DIR / stem
    save_match_info(record_dir, {"build_name": build_name, "regulation": regulation})
    preview = None
    for folder in (record_dir, find_render_dir(stem, root)):
        preview = load_team_preview(folder)
        if preview:
            break
    info = {"build_name": build_name.strip() or None, "regulation": regulation.strip() or None}
    presets_path = root / "data" / "own_team_presets.json"
    info.update(match_info_for_db(preview, build_name.strip() or None, presets_path=presets_path))
    db = db_path or (root / SITUATION_DB)
    ok = update_match_info(stem, info, db_path=db)
    if ok:
        # 構築の型（持ち物・特性・技）も写し、持ち物の発動の使い手を埋める（2026-12-10）
        apply_team_sets_to_db(stem, preview, build_name.strip() or None, db_path=db,
                              presets_path=presets_path)
    return ok


def load_build_names(root: Path = PROJECT_ROOT) -> list[str]:
    """own_team_presets.json の構築名一覧（構築名の選択肢）。"""
    data = _read_json(root / "data" / "own_team_presets.json")
    presets = data.get("presets")
    return list(presets) if isinstance(presets, dict) else []


def sbv2_server_cmd(settings: dict) -> list[str]:
    return [settings.get("sbv2_python", DEFAULT_SETTINGS["sbv2_python"]), "scripts/sbv2_server.py"]


def gsv_server_cmd(settings: dict) -> list[str]:
    return [settings.get("gsv_python", DEFAULT_SETTINGS["gsv_python"]), "scripts/gsv_server.py"]


def gsv_running(url: str = GSV_HEALTH_URL, timeout: float = 1.0) -> bool:
    return sbv2_running(url, timeout)


def sbv2_running(url: str = SBV2_HEALTH_URL, timeout: float = 1.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as res:
            return res.status == 200
    except Exception:
        return False


# ログ欄に出す行（「詳しいログ」をオフにしたとき）。パイプラインはOCR結果を
# 毎フレーム出すので、全部出すと進み具合が読めない
_SUMMARY_LOG_KEYS = (
    "WARNING", "ERROR", "Traceback", "Error", "エラー",
    "[DB記録のみ]", "[戦況ウェアハウス]", "[スキャン結果", "[レンダ]", "[ターン]",
    "[技ログ] 検出", "[気絶", "バトル開始", "battle_end", "=== ", "[レート]",
    "無言区間", "フィラー", "dry-run", "破棄",
    # パス1.2（音声合成）
    "[合成]", "パス1.2", "合成待ち",
    # ネタバレ検査（タイムライン全部）・パス2
    " EV ", " ★F ", " 📺 ", "先読み", "⚠", "→ ", "fillers.jsonl",
    "実況 ", "スケジュール", "実況トラック", "字幕", "吹き出し", "合成完了", "ffmpegが失敗",
)
# パス1.5 が出すフィラーの文面の行（「  123.4s（2分03秒）  文面」）
_FILLER_LINE_RE = re.compile(r"^\s+\d+\.\ds")


def is_summary_line(line: str) -> bool:
    return any(key in line for key in _SUMMARY_LOG_KEYS) or bool(_FILLER_LINE_RE.match(line))


# ── 試合の中身（2026-12-10）────────────────────────────────────────

_KIND_LABELS = {
    "switch_in": "繰り出し", "mega_evolution": "メガシンカ", "faint": "気絶", "ability": "特性",
    "item": "持ち物", "field": "フィールド", "field_end": "フィールド終了", "protect": "まもる成功",
    "flinch": "ひるみ", "critical": "急所", "immobilized": "動けない",
}
_RESULT_LABELS = {"damage": "ダメージ", "faint": "気絶", "status": "状態異常", "protect": "防がれた",
                  "miss": "外れた", "critical": "急所"}


def format_mmss(seconds: float | None) -> str:
    """動画の時刻を「●分●秒」にする。"""
    if seconds is None:
        return ""
    total = int(seconds)
    return f"{total // 60}分{total % 60:02d}秒"


def describe_effect(effect: dict) -> str:
    """技の結果1件を文にする（例: 「→ 相手ライチュウ 100%→20%」）。"""
    target = f"{effect.get('side') or ''}{effect.get('pokemon') or ''}"
    label = _RESULT_LABELS.get(effect.get("result"), effect.get("result") or "")
    hp = ""
    if effect.get("hp_before") is not None and effect.get("hp_after") is not None:
        hp = f" {effect['hp_before']:g}%→{effect['hp_after']:g}%"
    detail = f"（{effect['detail']}）" if effect.get("detail") else ""
    return f"→ {target} {label}{hp}{detail}".replace("  ", " ")


def describe_action(action: dict, effects: list[dict] | None = None) -> str:
    """行動ログ1件を文にする（技なら技の結果も続ける）。"""
    kind = action.get("kind")
    detail = action.get("detail")
    if kind == "move":
        text = f"{detail or '？'}"
        if action.get("effectiveness"):
            text += f"（{action['effectiveness']}）"
    elif kind == "switch_in":
        text = f"繰り出し（{detail}）" if detail else "繰り出し"
    elif kind in ("ability", "item"):
        text = f"{_KIND_LABELS[kind]}: {detail or '？'}"
    elif kind == "immobilized":
        text = f"動けない（{detail}）" if detail else "動けない"
    else:
        text = _KIND_LABELS.get(kind, kind or "")
        if detail:
            text += f"（{detail}）"
    if action.get("tentative"):
        text += " ※推定"
    for effect in effects or []:
        text += " " + describe_effect(effect)
    return text


def load_match_detail(match_id: str, db_path: Path | str = SITUATION_DB) -> dict | None:
    """試合1件の中身（試合のまとめ・行動ログ＋技の結果）を戦況DBから読む。
    Returns: {"match": matches の行, "rows": [{"turn","time","side","pokemon","kind","text"}...]}。
    その試合が無ければ None。
    """
    path = Path(db_path)
    if not path.exists():
        return None
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        match = conn.execute("SELECT * FROM matches WHERE match_id = ?", (match_id,)).fetchone()
        if match is None:
            return None
        actions = [dict(r) for r in conn.execute(
            "SELECT * FROM actions WHERE match_id = ? ORDER BY seq", (match_id,))]
        effects: dict[int, list[dict]] = {}
        try:
            for r in conn.execute("SELECT * FROM move_effects WHERE match_id = ? ORDER BY id", (match_id,)):
                effects.setdefault(r["action_seq"], []).append(dict(r))
        except sqlite3.OperationalError:
            pass  # 古いDB（move_effects が無い）
        try:
            team_sets = [dict(r) for r in conn.execute(
                "SELECT * FROM match_team_sets WHERE match_id = ? ORDER BY id", (match_id,))]
        except sqlite3.OperationalError:
            team_sets = []  # 古いDB（match_team_sets が無い）
    finally:
        conn.close()
    rows = [{"turn": a.get("turn") or "", "time": format_mmss(a.get("event_time")),
             "side": a.get("side") or "", "pokemon": a.get("pokemon") or "", "kind": a.get("kind"),
             "text": describe_action(a, effects.get(a.get("seq")))} for a in actions]
    return {"match": dict(match), "rows": rows, "team_sets": team_sets}


def team_set_lines(team_sets: list[dict]) -> list[str]:
    """構築の型（match_team_sets）を画面の上に出す行にする（2026-12-10）。
    例: 「自分 リザードン @リザードナイトＹ（もうか→ひでり）: ねっぷう / エアスラッシュ / …」"""
    lines = []
    for t in team_sets:
        ability = t.get("ability") or ""
        if t.get("mega_ability"):
            ability = f"{ability or '？'}→{t['mega_ability']}"
        moves = " / ".join(m for m in (t.get(f"move{i}") for i in range(1, 5)) if m)
        head = f"{t.get('side') or ''} {t.get('pokemon') or ''}"
        if t.get("form"):
            head += f"({t['form']})"
        if t.get("item"):
            head += f" @{t['item']}"
        if ability:
            head += f"（{ability}）"
        lines.append(f"{head}: {moves or '－'}")
    return lines


def match_summary_lines(match: dict) -> list[str]:
    """試合のまとめを画面の上に出す行にする。"""
    status = MatchStatus(stem=match.get("match_id", ""), video=Path(""),
                         build_name=match.get("build_name"), regulation=match.get("regulation"),
                         rating_before=match.get("rating_before"), rating_after=match.get("rating_after"),
                         rating_delta=match.get("rating_delta"))
    outcome = match.get("outcome") or "不明"
    if match.get("surrendered"):
        outcome += "（降参）"
    lines = [f"勝敗: {outcome}　ターン数: {match.get('turns') or '？'}　"
             f"構築: {status.build_label}　レート: {status.rating_label}",
             f"自分の出したポケモン: {match.get('player_team') or '－'}",
             f"相手の出したポケモン: {match.get('opponent_team') or '－'}"]
    if match.get("player_preview") or match.get("opponent_preview"):
        lines.append(f"選出前の6匹: 自分 {match.get('player_preview') or '－'}／"
                     f"相手 {match.get('opponent_preview') or '－'}")
    if match.get("mirror"):
        lines.append("※同名ミラー戦（両陣営に同じポケモンがいる）")
    return lines
