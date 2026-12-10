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
    outcome           TEXT,
    field             TEXT      -- グラスフィールド等（2026-12-10追加）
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
    mirror            INTEGER,  -- 同じ種族が両陣営にいたら1（陣営の取り違えが起きやすい）
    -- 以下は2026-12-10追加。構築名・レギュレーションはランチャーで手入力（match_info.json）、
    -- レートは録画の最後の結果画面から読み取る（rating_reader）
    build_name        TEXT,     -- 自分の構築名（own_team_presets.json の名前）
    regulation        TEXT,     -- レギュレーション（M-D等）
    rating_before     REAL,     -- 試合前のレート（1662.513 等）
    rating_after      REAL,     -- 試合後のレート
    rating_delta      REAL      -- 増減
);

-- 行動1件1行（2026-12-09追加）。kind: move/switch_in/faint/mega_evolution
-- （2026-12-10追加: protect=まもる成功 / flinch=ひるんで動けなかった /
--   critical=急所に当たった（side/pokemon は当たった側）/
--   immobilized=まひ・こおり・ねむり・こんらんで動けなかった（detail に理由）/
--   ability・item=特性・持ち物の発動（detail に名前。使い手が決められなければ pokemon は NULL）/
--   field・field_end=フィールドの開始・終了（pokemon にフィールド名）。
--   switch_in の detail: 先発/ひんし後/交代）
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

-- 技の結果（2026-12-10追加）。1行=1匹への結果で、actions の技の行に action_seq で紐づく。
-- 技が出てから次の技・交代までの間に戦況パネルで観測した変化（実況の「技の対象ヒント」と
-- 同じ観測）。result: damage/faint/status/protect/miss/critical
--   damage/faint: hp_before→hp_after（%・faint は hp_after=0）
--   status: detail に状態異常の名前
--   protect: side/pokemon は守った側
--   miss: 外れたことだけ分かる（side/pokemon は NULL）
--   critical: 急所に当たった（side/pokemon は当たった側・名前が読めなければ NULL）
-- 自分の反動・やけど等のダメージが同じ区間に入ることもある（side で区別できる）
CREATE TABLE IF NOT EXISTS move_effects (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id          TEXT NOT NULL,
    action_seq        INTEGER,  -- actions.seq（同じ match_id 内）
    side              TEXT,     -- 結果を受けた側（自分/相手/NULL）
    pokemon           TEXT,
    result            TEXT,
    hp_before         REAL,
    hp_after          REAL,
    detail            TEXT
);
CREATE INDEX IF NOT EXISTS idx_move_effects_match_id ON move_effects(match_id);

-- 構築の型（2026-12-10追加）。1行=1匹。自分の構築名のプリセット（own_team_presets.json の
-- sets）か、選出入力（team_preview.json の own_sets）から写す。発動しなかった持ち物・
-- 使わなかった技も残る。mega_ability はメガストーンから決まるメガシンカ後の特性
CREATE TABLE IF NOT EXISTS match_team_sets (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id          TEXT NOT NULL,
    side              TEXT,     -- 自分/相手
    pokemon           TEXT,     -- 基本の名前（バクフーン）。行動ログの名前とそろえる
    form              TEXT,     -- すがた（ヒスイ 等・基本のすがたなら NULL）
    item              TEXT,
    ability           TEXT,
    mega_ability      TEXT,
    move1             TEXT,
    move2             TEXT,
    move3             TEXT,
    move4             TEXT
);
CREATE INDEX IF NOT EXISTS idx_match_team_sets_match_id ON match_team_sets(match_id);
"""

_MATCH_COLUMNS = [
    "match_id", "recorded_at", "game_mode", "outcome", "surrendered", "turns",
    "player_team", "opponent_team", "player_preview", "opponent_preview", "mirror",
    "build_name", "regulation", "rating_before", "rating_after", "rating_delta",
]
# スキャンし直さずに後から書き換えられる matches の列（update_match_info）
MATCH_INFO_COLUMNS = ["player_preview", "opponent_preview", "build_name", "regulation",
                      "rating_before", "rating_after", "rating_delta"]

# 既存のDBに後から足した列（2026-12-10）。CREATE TABLE IF NOT EXISTS は既存の表に
# 列を足さないので、_connect で無ければ ALTER TABLE で足す（既存の行は NULL のまま）
_ADDED_COLUMNS = [
    ("situations", "field", "TEXT"),
    ("matches", "build_name", "TEXT"),
    ("matches", "regulation", "TEXT"),
    ("matches", "rating_before", "REAL"),
    ("matches", "rating_after", "REAL"),
    ("matches", "rating_delta", "REAL"),
    ("match_team_sets", "form", "TEXT"),
]
_ACTION_COLUMNS = [
    "seq", "event_time", "turn", "side", "pokemon", "kind", "detail",
    "effectiveness", "tentative",
]
_EFFECT_COLUMNS = [
    "action_seq", "side", "pokemon", "result", "hp_before", "hp_after", "detail",
]
_TEAM_SET_COLUMNS = [
    "side", "pokemon", "form", "item", "ability", "mega_ability", "move1", "move2", "move3", "move4",
]


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.executescript(_SCHEMA)
    for table, column, col_type in _ADDED_COLUMNS:
        existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        if column not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_type}")
    conn.commit()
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
        "hp_player", "hp_opponent", "outcome", "field",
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
    2026-12-10: move_effects・match_team_sets も同様。

    Returns: 削除した situations の行数。
    """
    conn = _connect(db_path)
    try:
        cur = conn.execute("DELETE FROM situations WHERE match_id = ?", (match_id,))
        deleted = cur.rowcount
        conn.execute("DELETE FROM matches WHERE match_id = ?", (match_id,))
        conn.execute("DELETE FROM actions WHERE match_id = ?", (match_id,))
        conn.execute("DELETE FROM move_effects WHERE match_id = ?", (match_id,))
        conn.execute("DELETE FROM match_team_sets WHERE match_id = ?", (match_id,))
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
                 db_path: Path = DEFAULT_DB_PATH,
                 effects: list[dict] | None = None) -> None:
    """1試合分の試合サマリー（matches）と行動ログ（actions）を書き込む（2026-12-09）。

    同じ match_id の既存行は置き換える（再実行で重複しない）。
    match は _MATCH_COLUMNS、actions の各要素は _ACTION_COLUMNS、effects（技の結果・
    2026-12-10）の各要素は _EFFECT_COLUMNS のキーを使う（無いキーは NULL）。
    """
    match_id = match.get("match_id")
    if not match_id:
        raise ValueError("match には match_id が必須です")
    conn = _connect(db_path)
    try:
        conn.execute("DELETE FROM matches WHERE match_id = ?", (match_id,))
        conn.execute("DELETE FROM actions WHERE match_id = ?", (match_id,))
        conn.execute("DELETE FROM move_effects WHERE match_id = ?", (match_id,))
        # 構築の型は呼び出し側が記録のあとに apply_team_sets_to_db で写し直す（行動ログを
        # 置き換えると持ち物の使い手の補完も消えるため、まとめてやり直す）
        conn.execute("DELETE FROM match_team_sets WHERE match_id = ?", (match_id,))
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
        cols = ["match_id"] + _EFFECT_COLUMNS
        conn.executemany(
            f"INSERT INTO move_effects ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})",
            [[match_id] + [e.get(c) for c in _EFFECT_COLUMNS] for e in (effects or [])],
        )
        conn.commit()
    finally:
        conn.close()


def update_match_info(match_id: str, info: dict, db_path: Path = DEFAULT_DB_PATH) -> bool:
    """後から分かる情報（構築名・レギュレーション・レート・選出前の6匹）を matches に反映する
    （2026-12-10）。スキャンし直さずに後から入力できるようにするため。
    info は MATCH_INFO_COLUMNS のキーを使う（無いキーは変更しない）。
    Returns: 該当する試合があれば True。
    """
    updates = {k: info[k] for k in MATCH_INFO_COLUMNS if k in info}
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT player_team, opponent_team, player_preview, opponent_preview "
            "FROM matches WHERE match_id = ?", (match_id,)).fetchone()
        if row is None:
            return False
        if "player_preview" in updates or "opponent_preview" in updates:
            # 同名ミラーの目印は選出前の6匹も見て決めているので付け直す
            def _names(*cols):
                return {n for c in cols if c for n in c.split(" / ")}
            player_preview = updates.get("player_preview", row[2])
            opponent_preview = updates.get("opponent_preview", row[3])
            updates["mirror"] = 1 if (_names(row[0], player_preview)
                                      & _names(row[1], opponent_preview)) else 0
        if updates:
            conn.execute(
                f"UPDATE matches SET {', '.join(f'{k} = ?' for k in updates)} WHERE match_id = ?",
                [*updates.values(), match_id])
            conn.commit()
        return True
    finally:
        conn.close()


def replace_team_sets(match_id: str, side: str, sets: list[dict],
                      db_path: Path = DEFAULT_DB_PATH) -> int:
    """その試合のその陣営の構築の型（match_team_sets）を置き換える（2026-12-10）。

    sets の各要素は {"pokemon", "form", "item", "ability", "mega_ability", "moves": [最大4つ]}。
    続けて、使い手が決まっていない持ち物の発動（actions.kind=item・pokemon が NULL）を
    構築の持ち物から埋める。ダブルバトルは同じ持ち物を1匹しか持てない（アイテムクローズ）ので、
    持ち物の名前だけで1匹に決まる。その試合に出ていないポケモンなら埋めない。
    Returns: 使い手を埋めた持ち物の発動の件数。
    """
    rows = []
    for s in sets:
        if not s.get("pokemon"):
            continue
        moves = [m for m in (s.get("moves") or []) if m][:4]
        moves += [None] * (4 - len(moves))
        rows.append([match_id, side, s["pokemon"], s.get("form") or None, s.get("item") or None,
                     s.get("ability") or None, s.get("mega_ability") or None, *moves])
    conn = _connect(db_path)
    try:
        conn.execute("DELETE FROM match_team_sets WHERE match_id = ? AND side = ?", (match_id, side))
        cols = ["match_id"] + _TEAM_SET_COLUMNS
        conn.executemany(
            f"INSERT INTO match_team_sets ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})",
            rows)
        filled = _fill_item_owners(conn, match_id, side)
        conn.commit()
        return filled
    finally:
        conn.close()


def _fill_item_owners(conn: sqlite3.Connection, match_id: str, side: str) -> int:
    team_col = "player_team" if side == "自分" else "opponent_team"
    row = conn.execute(f"SELECT {team_col} FROM matches WHERE match_id = ?", (match_id,)).fetchone()
    appeared = set((row[0] or "").split(" / ")) if row else set()
    owners: dict[str, list[str]] = {}
    for pokemon, item in conn.execute(
            "SELECT pokemon, item FROM match_team_sets WHERE match_id = ? AND side = ? "
            "AND item IS NOT NULL", (match_id, side)):
        owners.setdefault(item, []).append(pokemon)
    filled = 0
    for item, pokemons in owners.items():
        if len(pokemons) != 1 or pokemons[0] not in appeared:
            continue
        cur = conn.execute(
            "UPDATE actions SET pokemon = ? WHERE match_id = ? AND side = ? AND kind = 'item' "
            "AND pokemon IS NULL AND detail = ?", (pokemons[0], match_id, side, item))
        filled += cur.rowcount
    return filled


def load_team_sets(match_id: str, db_path: Path = DEFAULT_DB_PATH) -> list[dict]:
    """その試合の構築の型を読む（ランチャーの「試合の中身」用）。"""
    if not Path(db_path).exists():
        return []
    conn = _connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM match_team_sets WHERE match_id = ? ORDER BY id", (match_id,))]
    finally:
        conn.close()
