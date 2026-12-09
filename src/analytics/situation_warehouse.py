"""対戦状況の記録倉庫（データウェアハウスの「箱」・改善ロードマップ「戦況推論強化」続き）。

将来的に「似たような状況では有利/不利だった」という経験則判断を行うための土台として、
処理した試合ごとの状況スナップショット（戦況・タイプ相性ヒント・HP等）と最終的な勝敗を
`data/battle_situations.sqlite`に蓄積する。

⚠️ 2026-08-04時点では**記録のみ**で、類似状況検索・判断ロジックは実装しない
（現時点の蓄積試合数ではサンプル数が少なすぎて統計的に意味のある判断ができないため。
十分な件数が溜まってから読み出し側を実装する）。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

DEFAULT_DB_PATH = Path("data/battle_situations.sqlite")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS situations (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id          TEXT NOT NULL,
    event_time        REAL,
    turn              TEXT,
    event_type        TEXT,
    player_pokemon    TEXT,
    opponent_pokemon  TEXT,
    weather           TEXT,
    screens_player    TEXT,
    screens_opponent  TEXT,
    trick_room        INTEGER,
    tailwind_player   INTEGER,
    tailwind_opponent INTEGER,
    type_hint         TEXT,
    hp_player         TEXT,
    hp_opponent       TEXT,
    outcome           TEXT
);
CREATE INDEX IF NOT EXISTS idx_situations_match_id ON situations(match_id);

-- 1試合1行（2026-12-09追加・対戦傾向の分析用）。チーム系の列は " / " 区切り
CREATE TABLE IF NOT EXISTS matches (
    match_id          TEXT PRIMARY KEY,
    recorded_at       TEXT,
    game_mode         TEXT,
    outcome           TEXT,     -- 勝ち/負け/NULL（未検出）
    surrendered       INTEGER,  -- 降参で終わったら1
    turns             INTEGER,
    player_team       TEXT,     -- 自分の場に出たポケモン（認識できた分）
    opponent_team     TEXT,     -- 相手の場に出たポケモン（認識できた分）
    player_preview    TEXT,     -- 選出前の自分の6匹（team_preview.jsonがあれば）
    opponent_preview  TEXT,     -- 選出前の相手の6匹（同上）
    mirror            INTEGER   -- 同じ種族が両陣営にいたら1（陣営の取り違えが起きやすい）
);

-- 行動1件1行（2026-12-09追加）。kind: move/switch_in/faint/mega_evolution
CREATE TABLE IF NOT EXISTS actions (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id          TEXT NOT NULL,
    seq               INTEGER,  -- 試合内の発生順
    event_time        REAL,     -- 動画内時刻（秒）。HP由来で時刻不明の気絶はNULL
    turn              TEXT,
    side              TEXT,     -- 自分/相手/NULL（不明）
    pokemon           TEXT,
    kind              TEXT,
    detail            TEXT,     -- kind=move の技名
    effectiveness     TEXT,     -- ばつぐん等（検出できた場合のみ）
    tentative         INTEGER   -- 使い手が推定のままなら1
);
CREATE INDEX IF NOT EXISTS idx_actions_match_id ON actions(match_id);
"""

_MATCH_COLUMNS = [
    "match_id", "recorded_at", "game_mode", "outcome", "surrendered", "turns",
    "player_team", "opponent_team", "player_preview", "opponent_preview", "mirror",
]
_ACTION_COLUMNS = [
    "seq", "event_time", "turn", "side", "pokemon", "kind", "detail",
    "effectiveness", "tentative",
]


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.executescript(_SCHEMA)
    return conn


def record_situation(snapshot: dict, db_path: Path = DEFAULT_DB_PATH) -> None:
    """1件の状況スナップショットを追記する。

    snapshot は situations テーブルの列名に対応するキーのみ使う（無い列は NULL）。
    match_id は必須（動画ファイル名（拡張子なし）等、試合を一意に識別できる文字列を
    想定。render_dir名は同じ動画でも出力先フォルダ名を変えて再実行すると別値に
    なってしまうため2026-08-09より非推奨）。
    """
    if "match_id" not in snapshot or not snapshot["match_id"]:
        raise ValueError("snapshot には match_id が必須です")

    columns = [
        "match_id", "event_time", "turn", "event_type", "player_pokemon",
        "opponent_pokemon", "weather", "screens_player", "screens_opponent",
        "trick_room", "tailwind_player", "tailwind_opponent", "type_hint",
        "hp_player", "hp_opponent", "outcome",
    ]
    values = [snapshot.get(c) for c in columns]

    conn = _connect(db_path)
    try:
        placeholders = ", ".join("?" for _ in columns)
        conn.execute(
            f"INSERT INTO situations ({', '.join(columns)}) VALUES ({placeholders})",
            values,
        )
        conn.commit()
    finally:
        conn.close()


def clear_match(match_id: str, db_path: Path = DEFAULT_DB_PATH) -> int:
    """指定match_idの既存行を全て削除する（同じ動画の再実行に備えた事前クリア）。

    record_situationは追記のみのため、同じmatch_idでパス1を再実行すると新旧の
    スナップショットが同じmatch_idの下に混在してしまう（RenderSinkが同種の事故を
    「前回素材の自動クリア」で防いでいるのと同じ問題。2026-08-08発見: バグ修正の
    検証で同じ動画を3回実行したところ、本来5行のところ20行に膨れ、未修正・一部
    修正・全修正の3世代が同一match_idの下に混在していた）。
    呼び出し側（`Pipeline._generate_posthoc_commentary`）が、1試合分の記録を
    開始する前に一度だけ呼ぶ想定。

    ⚠️2026-08-09追記: match_idをrender_dir名にしていた頃は、同じ動画でも
    出力先フォルダ名（--render-out）を変えて再実行すると別match_id扱いとなり
    このクリアが効かず重複が残るケースがあった（動画ファイル名ベースに変更して
    解消。既存DBの過去分の重複は別途手動クリーンアップが必要）。

    2026-12-09: matches / actions テーブルの同じ試合の行もまとめて削除する。

    Returns: 削除した situations の行数。
    """
    conn = _connect(db_path)
    try:
        cur = conn.execute("DELETE FROM situations WHERE match_id = ?", (match_id,))
        deleted = cur.rowcount
        conn.execute("DELETE FROM matches WHERE match_id = ?", (match_id,))
        conn.execute("DELETE FROM actions WHERE match_id = ?", (match_id,))
        conn.commit()
        return deleted
    finally:
        conn.close()


def backfill_outcome(match_id: str, outcome: str, db_path: Path = DEFAULT_DB_PATH) -> int:
    """指定match_idの全行にoutcome（"勝ち"/"負け"等）を後付けする。

    battle_end時点で初めて勝敗が確定するため、記録済みの全イベント行にまとめて反映する。
    Returns: 更新した行数。
    """
    conn = _connect(db_path)
    try:
        cur = conn.execute(
            "UPDATE situations SET outcome = ? WHERE match_id = ?", (outcome, match_id))
        conn.commit()
        return cur.rowcount
    finally:
        conn.close()


def count_situations(db_path: Path = DEFAULT_DB_PATH) -> int:
    """蓄積件数を返す（将来「十分溜まったか」を判断する目安用）。"""
    if not Path(db_path).exists():
        return 0
    conn = _connect(db_path)
    try:
        return conn.execute("SELECT COUNT(*) FROM situations").fetchone()[0]
    finally:
        conn.close()


def count_match_situations(match_id: str, db_path: Path = DEFAULT_DB_PATH) -> int:
    """指定match_idの記録件数を返す（--record-only の完了ログ用・2026-12-09）。"""
    if not Path(db_path).exists():
        return 0
    conn = _connect(db_path)
    try:
        return conn.execute(
            "SELECT COUNT(*) FROM situations WHERE match_id = ?", (match_id,)).fetchone()[0]
    finally:
        conn.close()


def record_match(match: dict, actions: list[dict],
                 db_path: Path = DEFAULT_DB_PATH) -> None:
    """1試合分の試合サマリー（matches）と行動ログ（actions）を書き込む（2026-12-09）。

    同じ match_id の既存行は置き換える（再実行で重複しない）。
    match は _MATCH_COLUMNS、actions の各要素は _ACTION_COLUMNS のキーを使う
    （無いキーは NULL）。
    """
    match_id = match.get("match_id")
    if not match_id:
        raise ValueError("match には match_id が必須です")
    conn = _connect(db_path)
    try:
        conn.execute("DELETE FROM matches WHERE match_id = ?", (match_id,))
        conn.execute("DELETE FROM actions WHERE match_id = ?", (match_id,))
        conn.execute(
            f"INSERT INTO matches ({', '.join(_MATCH_COLUMNS)}) "
            f"VALUES ({', '.join('?' for _ in _MATCH_COLUMNS)})",
            [match.get(c) for c in _MATCH_COLUMNS],
        )
        cols = ["match_id"] + _ACTION_COLUMNS
        conn.executemany(
            f"INSERT INTO actions ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})",
            [[match_id] + [a.get(c) for c in _ACTION_COLUMNS] for a in actions],
        )
        conn.commit()
    finally:
        conn.close()
