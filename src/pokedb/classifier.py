"""
PokeDB テキスト分類モジュール（Sprint 6）
------------------------------------------
OCR で読み取ったテキストを rapidfuzz で fuzzy マッチングし、
「ポケモン名 / 技名 / 特性名 / アイテム名 / 不明」に分類する。

主な用途:
  - pipeline.py での name_candidates フィルタリング・正規化
  - server.py での RAG（ポケモン情報のプロンプト付与）

使用例:
    clf = PokeClassifier()
    r = clf.classify("エルフー")
    # → ClassifyResult(category="pokemon", canonical_ja="エルフーン", score=90.9, confident=True)

    info = clf.get_pokemon_info("エルフーン")
    # → {"name_ja": "エルフーン", "type": "くさ / フェアリー", "abilities": [...], "moves": [...]}
"""

from __future__ import annotations

import logging
import re
import sqlite3
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from rapidfuzz import fuzz, process

log = logging.getLogger(__name__)

# OCR誤読: 大カナ→小カナ（ユ→ュ, ヨ→ョ等）と濁点混同（ブ→プ等）の正規化テーブル
# ア行は変換しない（独立した母音として正常に使われるため）
_OCR_LARGE_TO_SMALL = str.maketrans("ヤユヨワツ", "ャュョヮッ")
# 濁点除去（ブ→プ, ズ→ス等）- 短い名前でスコアが閾値を下回る場合の補助バリアント
_DAKUTEN_REMOVE = str.maketrans(
    "ガギグゲゴザジズゼゾダヂヅデドバビブベボヴ",
    "カキクケコサシスセソタチツテトパピプペポウ",
)

# 「ポリゴンZ」の誤読（2026-12-29実機）: 現行OCRは末尾の「Z」を「ス」、「ポ」を「ボ」と
# 安定して読む（「ボリゴンス」）。DB名は全角の「ポリゴンＺ」なので、半角「Z」と合わせて
# ここでそろえる。後ろにカタカナが続く「ス」は別の語の頭かもしれないので触らない。
_PORYGON_Z_RE = re.compile(r"[ポボホ]リゴン(?:[ZzＺ]|[スズ](?![ァ-ヴー]))")
# 「Z」は「2」とも読まれる。ポリゴン２が使えないルール（champions）のときだけＺとみなす。
_PORYGON_2_RE = re.compile(r"[ポボホ]リゴン[2２]")


# 「ＤＤラリアット」の誤読（2026-12-29実機）: 「ddラリアット」「dラリアット」「dロラリアット」。
# DB名が全角の大文字なので、半角・小文字のままでは技と判定できない。
_DD_LARIAT_RE = re.compile(r"[DdＤｄ][DdＤｄロ口0OoＯ]?(?=ラリア)")


def _fix_known_misread(text: str, two_is_z: bool = False) -> str:
    text = _DD_LARIAT_RE.sub("ＤＤ", _PORYGON_Z_RE.sub("ポリゴンＺ", text))
    return _PORYGON_2_RE.sub("ポリゴンＺ", text) if two_is_z else text


# ─── 閾値 ────────────────────────────────────────────────────────────────────

CONFIDENT_THRESHOLD = 90   # これ以上: 確定採用
CANDIDATE_THRESHOLD = 75   # これ以上: 低信頼度候補として採用
# 75 未満: 不明扱い（除外）

# 僅差候補判定用マージン（2026-08-14・紛らわしい技ペア対策）。上位候補との
# スコア差がこの値未満なら「僅差の複数候補あり」としてconfidentに格上げしない。
# OCR断片「パワー」が「パワージェム」「パワーシェア」どちらにもWRatio=90.0で
# 同点マッチする実測ケースを確認済み。
_AMBIGUITY_MARGIN = 3.0

# ポケモン名限定マッチ（match_pokemon_name・2026-12-09）の閾値。文脈から「ポケモン名で
# あること」が確定している箇所（「〜を繰り出した!」「〜はたおれた!」）専用のため、
# 全カテゴリ横断の classify() より低い点数でも採用する。その代わり2位との差を
# 大きく要求して、どのポケモンか言い切れない読み間違いは採用しない。
_POKEMON_ONLY_MIN_SCORE = 70.0
_POKEMON_ONLY_MARGIN = 10.0

# カテゴリ定数
CATEGORY_POKEMON = "pokemon"
CATEGORY_MOVE    = "move"
CATEGORY_ABILITY = "ability"
CATEGORY_ITEM    = "item"
CATEGORY_UNKNOWN = "unknown"

# RAG 用: ポケモンごとに取得する代表技の最大数
MAX_MOVES_FOR_RAG = 12


# ─── 結果型 ──────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ClassifyResult:
    """classify() の返り値。frozen: _UNKNOWN が全呼び出しで共有される
    シングルトンのため、呼び出し側での誤った属性書き換えを防ぐ。"""
    category:     str    # pokemon / move / ability / item / unknown
    canonical_ja: str    # DB に登録された正規の日本語名
    score:        float  # 類似スコア（0〜100）
    confident:    bool   # score >= CONFIDENT_THRESHOLD
    # 僅差の2位候補があったか・その名前（2026-12-10）。技ログの使い手判定で
    # 「そのポケモンが覚えるのはどちらか」で絞り込むのに使う
    ambiguous:    bool = False
    runner_up_ja: str  = ""


_UNKNOWN = ClassifyResult(
    category=CATEGORY_UNKNOWN,
    canonical_ja="",
    score=0.0,
    confident=False,
)


# ─── 分類器 ──────────────────────────────────────────────────────────────────

class PokeClassifier:
    """
    SQLite PokeDB を読み込み、OCR テキストをカテゴリ分類するクラス。

    起動時に全レコードをメモリに展開するため、初期化は一度だけ行うこと。
    """

    def __init__(self, db_path: str | Path = "data/pokedb.sqlite", game_mode: str = "sv"):
        """
        Args:
            game_mode: "sv"（既定）は全1025匹を fuzzy マッチ対象にする。
                "champions" 指定時は champions_pokemon テーブルに登録済みの
                ポケモンのみに絞り込む（使用可能ポケモンが大幅に少ないチャンピオンズ
                対応・`docs/champions-v1-plan.md`）。moves/abilities/items は
                絞り込まない（現時点でチャンピオンズ側の許可リストが無いため）。
        """
        self._db_path = Path(db_path)
        if not self._db_path.exists():
            raise FileNotFoundError(
                f"PokeDB が見つかりません: {self._db_path}\n"
                "先に scripts/build_pokedb.py を実行してください。"
            )
        if game_mode not in ("sv", "champions"):
            raise ValueError(f"未対応の game_mode: {game_mode!r}（'sv' または 'champions'）")
        self._game_mode = game_mode

        # カテゴリ別に日本語名のリストをメモリに展開
        self._pokemon:    list[str] = []
        self._moves:      list[str] = []
        self._abilities:  list[str] = []
        self._items:      list[str] = []

        # pokemon_name_ja → row のキャッシュ（RAG 用）
        self._pokemon_rows: dict[str, dict] = {}

        # 起動時に一度だけ開いて使い回す（_get_moves_for_pokemon 用）。
        # 読み取り専用の単発クエリのみなので check_same_thread=False で共有する。
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row

        self._load()
        log.info(
            "PokeClassifier 初期化完了: pokemon=%d, moves=%d, abilities=%d, items=%d",
            len(self._pokemon),
            len(self._moves), len(self._abilities), len(self._items),
        )

    # ── ロード ───────────────────────────────────────────────────────────────

    def _load(self) -> None:
        if self._game_mode == "champions":
            try:
                rows = self._conn.execute(
                    "SELECT p.id, p.name_ja, p.type1, p.type2, p.ability1, p.ability2, "
                    "p.ability_hidden FROM pokemon p "
                    "INNER JOIN champions_pokemon c ON c.pokemon_id = p.id"
                ).fetchall()
            except sqlite3.OperationalError as e:
                raise RuntimeError(
                    "game_mode='champions' には champions_pokemon テーブルが必要です。"
                    "scripts/build_pokedb.py でテーブルを作成し、"
                    "scripts/update_champions_roster.py でデータを投入してください。"
                ) from e
            if not rows:
                log.warning("champions_pokemon が空です。fuzzy マッチ対象のポケモンが0件になります。"
                           "scripts/update_champions_roster.py の実行を確認してください。")
        else:
            rows = self._conn.execute(
                "SELECT id, name_ja, type1, type2, ability1, ability2, ability_hidden FROM pokemon"
            ).fetchall()
        for row in rows:
            self._pokemon.append(row["name_ja"])
            self._pokemon_rows[row["name_ja"]] = dict(row)

        for row in self._conn.execute("SELECT name_ja FROM moves"):
            self._moves.append(row["name_ja"])

        for row in self._conn.execute("SELECT name_ja FROM abilities"):
            self._abilities.append(row["name_ja"])

        for row in self._conn.execute("SELECT name_ja FROM items"):
            self._items.append(row["name_ja"])

    def _fix_misread(self, text: str) -> str:
        two_is_z = "ポリゴンＺ" in self._pokemon_rows and "ポリゴン２" not in self._pokemon_rows
        return _fix_known_misread(text, two_is_z=two_is_z)

    # ── メイン分類 ───────────────────────────────────────────────────────────

    def classify(self, text: str) -> ClassifyResult:
        """
        テキストを最もスコアが高いカテゴリに分類して返す。
        スコアが CANDIDATE_THRESHOLD 未満の場合は UNKNOWN を返す。
        """
        if not text or len(text) < 2:
            return _UNKNOWN

        text = self._fix_misread(text)
        best = _UNKNOWN

        for category, entries in (
            (CATEGORY_POKEMON, self._pokemon),
            (CATEGORY_MOVE,    self._moves),
            (CATEGORY_ABILITY, self._abilities),
            (CATEGORY_ITEM,    self._items),
        ):
            result = self._best_match(text, entries)
            if result and result.score > best.score:
                best = ClassifyResult(
                    category=category,
                    canonical_ja=result.canonical_ja,
                    score=result.score,
                    # confident は _best_match が僅差候補判定込みで計算した値を
                    # そのまま使う（2026-08-14・紛らわしい技ペア対策）
                    confident=result.confident,
                    ambiguous=result.ambiguous,
                    runner_up_ja=result.runner_up_ja,
                )

        if best.score < CANDIDATE_THRESHOLD:
            return _UNKNOWN

        # 短断片ゲート: 3文字以下の入力はWRatioのpartial一致が実質無意味で、
        # OCRノイズ断片が実在名に化ける（実測: ラン→トランセル90・オニ→オニスズメ90・
        # スピ→スピアー90・ゲン→ケンタロス90）。正読・正規化バリアント一致なら
        # 100が出るため、95未満は棄却する（プデラ→プテラ100等は影響なし）。
        if len(text) <= 3 and best.score < 95:
            return _UNKNOWN

        return best

    def _best_match(
        self, text: str, entries: list[str]
    ) -> ClassifyResult | None:
        """rapidfuzz で最も近いエントリを返す（内部用）。"""
        if not entries:
            return None

        # OCR正規化バリアント: 大カナ→小カナ / 濁点除去 を試して最高スコアを採用
        variants = {text}
        normalized = text.translate(_OCR_LARGE_TO_SMALL)
        if normalized != text:
            variants.add(normalized)
        dakuten_removed = text.translate(_DAKUTEN_REMOVE)
        if dakuten_removed != text:
            variants.add(dakuten_removed)

        # WRatio: partial_ratio と token_sort_ratio を組み合わせた汎用スコアラー。
        # 各バリアントにつき上位2件を取得し、僅差の複数候補を検知できるようにする
        # （2026-08-14・紛らわしい技ペア対策）
        candidates: list[tuple[str, float, int]] = []
        for v in variants:
            candidates.extend(process.extract(v, entries, scorer=fuzz.WRatio, limit=2))
        if not candidates:
            return None
        candidates.sort(key=lambda m: -m[1])
        matched_ja, score, _ = candidates[0]

        # 僅差候補判定: 完全一致（100点付近）はOCR正読の可能性が高いため対象外にし、
        # それ以外で2位候補（matched_jaと異なる名前）とのスコア差がマージン未満なら
        # 「どちらとも言い切れない」としてconfidentに格上げしない
        # （パワージェム⇔パワーシェア混同の実例対策）。
        is_exact = score >= 99.5
        runner_up = next((c for c in candidates[1:] if c[0] != matched_ja), None)
        ambiguous = (
            not is_exact
            and runner_up is not None
            and (score - runner_up[1]) < _AMBIGUITY_MARGIN
        )
        if ambiguous:
            log.info(
                "[分類] 僅差候補あり（%s: %.1f / %s: %.1f）→ confident降格",
                matched_ja, score, runner_up[0], runner_up[1],
            )

        return ClassifyResult(
            category=CATEGORY_UNKNOWN,   # 呼び出し元で上書き
            canonical_ja=matched_ja,
            score=float(score),
            confident=score >= CONFIDENT_THRESHOLD and not ambiguous,
            ambiguous=ambiguous,
            runner_up_ja=runner_up[0] if ambiguous else "",
        )

    # ── バッチ分類 ───────────────────────────────────────────────────────────

    def classify_batch(self, texts: list[str]) -> list[ClassifyResult]:
        """複数テキストをまとめて分類する。"""
        return [self.classify(t) for t in texts]

    @staticmethod
    def _pokemon_match_key(text: str) -> str:
        """ポケモン名限定マッチ用の比較キー。入力とDB名の両方に同じ変換をかける。

        NFKC（全角英数→半角: ポリゴンＺ⇔ポリゴンZ）＋大カナ→小カナ＋濁点除去。
        classify() の正規化バリアントは入力側だけを変換するため、DB名側に濁点が
        ある場合（セグレイブ）に「ゼグレイプ」のような濁点の付け外し誤読が
        どの候補にも届かなかった（2026-12-09実機）。
        """
        return (unicodedata.normalize("NFKC", text)
                .translate(_OCR_LARGE_TO_SMALL).translate(_DAKUTEN_REMOVE))

    def match_pokemon_name(self, text: str) -> str | None:
        """ポケモン名だと文脈で分かっているテキストを、ポケモン一覧だけから補正する。

        「〜を繰り出した!」「〜はたおれた!」のように、メッセージの形からポケモン名と
        確定している箇所で使う（2026-12-09新設）。classify() は技・特性・道具も
        候補にするため、「ブブレイズ」（ソウブレイズの誤読）が道具「ブレイズカセット」に
        負けてポケモン扱いされず、存在しないポケモンが相手の場に登録されていた。
        champions モードでは使用可能ポケモンの一覧だけが対象になる。

        Returns: 正規のポケモン名。確信を持てない場合は None。
        """
        if not text or not self._pokemon:
            return None
        keys = getattr(self, "_pokemon_keys", None)
        if keys is None or len(keys) != len(self._pokemon):
            keys = [self._pokemon_match_key(n) for n in self._pokemon]
            self._pokemon_keys = keys
        query = self._pokemon_match_key(self._fix_misread(text))
        matches = process.extract(query, keys, scorer=fuzz.WRatio, limit=5)
        if not matches:
            return None
        _, score, idx = matches[0]
        best = self._pokemon[idx]
        # 2位は「別のポケモン」のうち最上位（同じキーになる別名は除外）
        runner_up = next((m for m in matches[1:] if self._pokemon[m[2]] != best), None)
        min_score = 95.0 if len(query) <= 3 else _POKEMON_ONLY_MIN_SCORE
        if score < min_score:
            return None
        if runner_up is not None and score < 99.5 and score - runner_up[1] < _POKEMON_ONLY_MARGIN:
            log.info("[分類] ポケモン名補正を見送り（%s: %.1f / %s: %.1f が僅差）← %s",
                     best, score, self._pokemon[runner_up[2]], runner_up[1], text)
            return None
        return best

    def filter_pokemon_names(self, texts: list[str]) -> list[str]:
        """
        テキストリストからポケモン名（確定 or 候補）だけを返す。
        canonical_ja（正規化済み名前）に変換して返す。
        """
        result = []
        for text in texts:
            r = self.classify(text)
            if r.category == CATEGORY_POKEMON:
                result.append(r.canonical_ja)
        return result

    # ── RAG 用: ポケモン詳細情報 ─────────────────────────────────────────────

    def get_pokemon_info(self, name_ja: str) -> dict | None:
        """
        ポケモン名（日本語）からタイプ・特性・代表技を取得して返す。
        server.py の Bedrock プロンプト構築に使用する。

        Returns:
            {
                "name_ja": "エルフーン",
                "type": "くさ / フェアリー",
                "abilities": ["いたずらごころ", "すりぬけ", "ようりょくそ（夢）"],
                "moves": ["ムーンフォース", "まもる", "おいかぜ", ...],
            }
            見つからない場合は None。
        """
        row = self._pokemon_rows.get(name_ja)
        if not row:
            # 完全一致しない場合は fuzzy で補正してから再試行
            r = self.classify(name_ja)
            if r.category == CATEGORY_POKEMON and r.confident:
                row = self._pokemon_rows.get(r.canonical_ja)
            if not row:
                return None

        # タイプ
        types = [t for t in (row["type1"], row["type2"]) if t]
        type_str = " / ".join(types) if types else "不明"

        # 特性
        abilities: list[str] = []
        for ab in (row["ability1"], row["ability2"]):
            if ab:
                abilities.append(ab)
        if row["ability_hidden"]:
            abilities.append(f"{row['ability_hidden']}（夢）")

        # 代表技（DB から取得）
        moves = self._get_moves_for_pokemon(row["id"])

        return {
            "name_ja":   row["name_ja"],
            "type":      type_str,
            "abilities": abilities,
            "moves":     moves,
        }

    def get_pokemon_types(self, name_ja: str) -> list[str] | None:
        """ポケモン名（日本語）からタイプのリストを取得する（相性計算用）。

        `get_pokemon_info`の`type`（"くさ / フェアリー"形式の表示用文字列）とは異なり、
        `src/pokedb/type_chart.py`にそのまま渡せる生のリストを返す。見つからない場合はNone。
        """
        row = self._pokemon_rows.get(name_ja)
        if not row:
            r = self.classify(name_ja)
            if r.category == CATEGORY_POKEMON and r.confident:
                row = self._pokemon_rows.get(r.canonical_ja)
            if not row:
                return None
        return [t for t in (row["type1"], row["type2"]) if t]

    def get_move_type(self, move_name_ja: str) -> str | None:
        """技名（日本語）からタイプを取得する（相性計算用）。見つからない場合はNone。"""
        row = self._conn.execute(
            "SELECT type FROM moves WHERE name_ja = ?", (move_name_ja,)
        ).fetchone()
        return row["type"] if row else None

    def get_move_category(self, move_name_ja: str) -> str | None:
        """技名（日本語）から分類（物理/特殊/変化）を取得する。見つからない場合はNone。

        `_latest_move_type_hint`（pipeline.py）が「変化」技（リフレクター等の
        ダメージを与えない技）にもタイプ相性（バツグン/いまひとつ等）を計算して
        しまい、Bedrockが「4分の1」等の意味不明な文言を誤解釈してハルシネーション
        を起こすバグの修正用（2026-08-07・renders/07-03-23-34-29_condition_check_fix
        の実機検証で発覚）。"""
        row = self._conn.execute(
            "SELECT category FROM moves WHERE name_ja = ?", (move_name_ja,)
        ).fetchone()
        return row["category"] if row else None

    def get_move_effect(self, move_name_ja: str) -> str | None:
        """技名（日本語）から効果テキストを取得する（RAG用・2026-08-14新設）。

        技の効果に関する事実誤認（おいかぜ等の変化技をダメージ技として説明する等）が
        パス1検証で最頻パターンと判明したための対策。データは PokeAPI の flavor_text
        由来（`scripts/build_pokedb.py`の`fetch_move_effects`でバックフィル）。
        見つからない/effect未設定の場合はNone。"""
        row = self._conn.execute(
            "SELECT effect FROM moves WHERE name_ja = ?", (move_name_ja,)
        ).fetchone()
        return row["effect"] if row and row["effect"] else None

    def get_move_target(self, move_name_ja: str) -> str | None:
        """技名（日本語）から対象範囲（自分自身/相手単体/相手全体等）を取得する
        （2026-08-16新設）。

        move_target_hint（技の対象誤認対策）は技の直後に画面で観測された結果からの
        事後推測のみで、変化技（自分対象）・範囲技（相手複数対象）の事前情報を
        一切持っていなかった。つるぎのまい等の自分対象技で対象を誤って断定したり、
        観測ゼロの単体対象技をLLMが憶測で決め打ちする事故への対策。データは
        PokeAPI の move.target 由来（`scripts/build_pokedb.py`の`fetch_move_targets`
        でバックフィル）。見つからない/target未設定の場合はNone。"""
        row = self._conn.execute(
            "SELECT target FROM moves WHERE name_ja = ?", (move_name_ja,)
        ).fetchone()
        return row["target"] if row and row["target"] else None

    def _get_moves_for_pokemon(self, pokemon_id: int) -> list[str]:
        """pokemon_moves テーブルから代表技リストを取得する。"""
        rows = self._conn.execute(
            """
            SELECT m.name_ja, m.category, m.power
            FROM pokemon_moves pm
            JOIN moves m ON pm.move_id = m.id
            WHERE pm.pokemon_id = ?
            ORDER BY
                CASE m.category WHEN '物理' THEN 1 WHEN '特殊' THEN 2 ELSE 3 END,
                COALESCE(m.power, 0) DESC
            LIMIT ?
            """,
            (pokemon_id, MAX_MOVES_FOR_RAG),
        ).fetchall()
        return [r[0] for r in rows]

    def is_move_learnable(self, pokemon_name_ja: str, move_name_ja: str) -> bool:
        """指定ポケモンが指定の技を pokemon_moves（学習可能技の全件データ）上で
        習得可能か判定する。`get_pokemon_info`の代表技（RAG用に上位技のみ）とは
        異なり、全件を対象にする。

        技ログの技帰属（`src/pipeline.py`の`_try_register`）で、OCR断片同士が
        偶然どちらも実在名として通ってしまう「幽霊技」（例: 「ドドゲザンのドゲザン」
        ——断片「ドゲザン」がポケモン名の見切れとしても技名としても実在するケース）
        を検出する追加シグナルとして使う。

        ポケモン名が解決できない場合、または該当ポケモンの学習可能技データが
        そもそも1件も無い（DBの取得漏れ等でデータ自体が欠けている）場合は True を
        返す（判定不能を「学習可能」寄りに倒し、誤って過剰にtentative化しない
        ための安全側）。
        """
        row = self._pokemon_rows.get(pokemon_name_ja)
        if not row:
            return True
        has_any_moves = self._conn.execute(
            "SELECT 1 FROM pokemon_moves WHERE pokemon_id = ? LIMIT 1", (row["id"],)
        ).fetchone()
        if not has_any_moves:
            return True
        result = self._conn.execute(
            "SELECT 1 FROM pokemon_moves pm JOIN moves m ON pm.move_id = m.id "
            "WHERE pm.pokemon_id = ? AND m.name_ja = ?",
            (row["id"], move_name_ja),
        ).fetchone()
        return result is not None or self._is_form_move(pokemon_name_ja, move_name_ja)

    def _is_form_move(self, base_name_ja: str, move_name_ja: str) -> bool:
        """すがた違い（イエッサンのメス等）のどれかが覚える技か（2026-12-30）。

        pokemon_moves は基本のすがたの技だけなので、イエッサンのメスだけが覚える
        「このゆびとまれ」等が、覚えない技として毎回推定扱いになっていた。
        """
        try:
            return self._conn.execute(
                "SELECT 1 FROM pokemon_forms f "
                "JOIN pokemon_form_moves fm ON fm.form_id = f.id "
                "JOIN moves m ON m.id = fm.move_id "
                "WHERE f.base_name_ja = ? AND m.name_ja = ? LIMIT 1",
                (base_name_ja, move_name_ja),
            ).fetchone() is not None
        except sqlite3.OperationalError:
            return False  # すがた違いの表が無い古いDB

    # ── ユーティリティ ────────────────────────────────────────────────────────

    def is_pokemon(self, text: str) -> bool:
        r = self.classify(text)
        return r.category == CATEGORY_POKEMON

    def is_move(self, text: str) -> bool:
        r = self.classify(text)
        return r.category == CATEGORY_MOVE

    def is_ability(self, text: str) -> bool:
        r = self.classify(text)
        return r.category == CATEGORY_ABILITY

    def can_have_ability(self, pokemon_name_ja: str, ability_name_ja: str) -> bool:
        """そのポケモン（種族）がその特性を持てるか（夢特性を含む・2026-12-10）。
        特性の発動表示から使い手を絞り込むのに使う。種族が見つからなければ False。"""
        row = self._pokemon_rows.get(pokemon_name_ja)
        if not row:
            return False
        return ability_name_ja in (row["ability1"], row["ability2"], row["ability_hidden"])
