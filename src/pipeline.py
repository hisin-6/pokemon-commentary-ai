"""
Sprint 5: パイプライン統合スクリプト
--------------------------------------------------
各コンポーネントをつなぎ、ポケモン対戦をリアルタイム実況する。

処理フロー（ADR-007 イベント駆動アーキテクチャ）:
  1. OBS仮想カメラからフレームキャプチャ（1秒ごと）
  2. YOLOv8 でアイコン検出（毎フレーム）
  3. OpenCV 差分検出でイベント判定
  4. イベント検知時: EasyOCR でテキスト取得
  5. Phi-3 mini (Ollama) で実況文生成
  6. Style-Bert-VITS2（既定）または VOICEVOX で音声合成 → 再生

オプションで EC2 API 経由の Bedrock Vision 分析も利用可能（ターン切替・交代・気絶時）。

実行例:
  venv\\Scripts\\python.exe src/pipeline.py --camera 3 --model runs/detect/train4/weights/best.pt

事前起動:
  - OBS仮想カメラ ON（カメラ番号 3）
  - Ollama 起動（ollama serve）
  - SBV2サーバー起動（scripts/sbv2_server.py・localhost:5100）。--tts voicevox なら VOICEVOX 起動（localhost:50021）
  - --tts gsv（動画モード専用）はパス1でTTSサーバー不要。音声はパス1.2（scripts/synthesize_tts.py）で合成する
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import random
import re
import shutil
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import requests

# プロジェクトルートを sys.path に追加
_ROOT = str(Path(__file__).parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.capture.hpbar_analyzer import HpBarAnalyzer, slot_bar_centers
from src.capture.screen_capture import DiffDetector, init_reader, run_ocr
from src.capture.yolo_detector import BattleState, YoloDetector
from src.analytics.situation_warehouse import (
    DEFAULT_DB_PATH as _SITUATION_DEFAULT_DB_PATH,
    backfill_outcome,
    clear_match,
    count_match_situations,
    record_match,
    record_situation,
)
from src.commentary.phi3_client import Phi3Client
from src.output.audio_player import AudioPlayer
from src.output.render_sink import RenderSink
from src.output.tts_factory import (
    DEFAULT_TTS_ENGINE,
    TTS_ENGINES,
    create_tts_client,
    is_deferred_engine,
)
from src.pokedb.classifier import CATEGORY_ABILITY, CATEGORY_ITEM, CATEGORY_POKEMON, PokeClassifier
from src.pokedb.forms import form_info
from src.pokedb.mega_forms import find_mega_form, megas_for_species
from src.pokedb.team_preview import (
    TEAM_PREVIEW_FILENAME, apply_team_sets_to_db, format_team_preview_hint, load_team_preview,
    match_info_for_db, opponent_sets_for_match, team_sets_for_match)
from src.analytics.match_info import find_match_info
from src.analytics.rating_reader import read_rating_from_video
from src.pokedb.type_chart import describe_matchup


def _setup_logging() -> Path:
    """コンソールとファイル両方にログを出力する。ログファイルのパスを返す。"""
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"pipeline_{time.strftime('%Y%m%d_%H%M%S')}.log"

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")

    console = logging.StreamHandler()
    console.setFormatter(fmt)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(fmt)

    root = logging.getLogger()
    root.handlers.clear()  # import 時に他モジュールが追加したハンドラーを除去
    root.setLevel(logging.INFO)
    root.addHandler(console)
    root.addHandler(file_handler)

    return log_path

log_file_path = _setup_logging()
log = logging.getLogger(__name__)
log.info(f"ログファイル: {log_file_path}")

# Bedrock を呼ぶイベント種別
# mega_evolution（2026-08-29新設）: メガシンカの専用変身アニメーション（数秒間）が
# 従来無実況だったための対策。Zワザ/ダイマックス/テラスタルも将来的に同様の
# 専用イベントとして追加予定（画面文言未確認のため今回は見送り）。
BEDROCK_EVENTS = {"battle_start", "move_used", "move_single", "switch", "faint", "battle_end",
                   "mega_evolution"}


# ─── OCR 結果からゲーム状態を構築 ─────────────────────────────────────────────

# バトル中画面を示すキーワード（これが OCR に含まれていない場合はスキップ）
_BATTLE_KEYWORDS = {
    "HP", "hp", "わざ", "技", "どうする", "たたかう", "もちもの",
    "にげる", "テラスタル", "交代", "こうたい",
}

# バトル外画面を示すキーワード（含まれている場合はスキップ）
# 注意: 「通信中」はバトル中のアニメーション画面でも出るため除外している
_NON_BATTLE_KEYWORDS = {
    "オフライン", "ユニオンサークル", "テラレイドバトル", "通信交換",
    "マジカル交換", "通信対戦", "バトルスタジアム", "ランクバトル選択",
    "レンタル", "てもち", "チーム", "マスターボール級", "RANK MAX",
    "せいせき", "はんえい", "ごほうび", "リーグペイ",
    "受けとりました", "おめでとう",
}

OCR_MAX_CHARS = 120  # Phi-3 に渡す OCR テキストの最大文字数

# 終了画面確認用 OCR キーワード（YOLO検出との AND 条件で誤発火を防ぐ）
# 勝ち: 「勝った」/ 負け: 「負けた」/ 降参: 「選ばれました」
_END_SCREEN_OCR_KEYWORDS = ("勝った", "負けた", "選ばれました")

# 画面上半分（y < この値）= 相手エリア、下半分 = 自分エリア（1080p 基準）
_PLAYER_Y_THRESHOLD = 500

# 自分ネームプレート帯（y > この値のみ自分側ポケモン名として採用・1080p 基準）。
# 診断JSONL実測（2026-07-08・2動画）: 自分ネームプレートは cy 950-999 に集中、
# cy 800-899 はメッセージボックス、cy 500-699 は選出画面/相手を見るパネル、
# cy 900-949 は0件（自然な境界）。メッセージ内の相手名（「ガブリアスを 繰り出した」
# 等が最大10秒表示）が自分側名前候補に毎サイクル蓄積され、新規登録ヒステリシス
# （2サイクル連続目撃）を貫通して相手ポケモンが自分側に混入する主因だった
_PLAYER_NAME_Y_MIN = 930

# コマンドメニュー（y > この値）= 技選択UI → ポケモン名候補から除外（1080p 基準）
_COMMAND_Y_MIN = 700

# UI ノイズ（ポケモン名・技名ではないテキスト）
_UI_WORDS = {
    "たたかう", "ポケモン", "にげる", "相手を見る", "様子を見る",
    "もちもの", "こうたい", "テラスタル", "どうする",
}

# バトル結果テキスト（name_candidates に混入しないようにフィルター）
_BATTLE_RESULT_WORDS = {
    "バツグンだ", "いまひとつ", "こうかは", "こうかなし", "こうかがない",
    "効果は", "今ひとつ", "のようだ", "こうか", "効果",
    "あまり", "ない", "技", "わざ", "もどる",
}

# 技の効果テキスト → 実況で使える効果タグ（改善ロードマップ・戦況推論強化 2026-08-04）。
# 「いまひとつ」「こうかなし」は技選択UIのタイプ相性プレビューにも表示されるため
# （_TECH_SELECT_KW 参照）、バトルメッセージと技選択UIを区別せずに拾うと誤タグ付けの
# リスクがある。「バツグンだ」は技選択UIに出ないと判明済み（_ANIM_KW のコメント参照）
# なので、まずはこれだけを対象にする（他の効果は別途UI状態との連携を検討してから追加）。
_EFFECTIVENESS_TAGS = {"バツグンだ": "バツグン"}

# 場のコンディション発動メッセージのキーワード（改善ロードマップ「戦況推論強化」続き・
# 2026-08-04）。
# ⚠️天候は当初「ひざしがつよく」等の演出フレーバー文の推測キーワードだったが、
# トリックルーム/おいかぜ/メガシンカと同種の「推測が実際のゲーム文言と食い違って
# 一度も検出できない」バグだった（2026-08-07発見・renders/2026-07-03-23-26-22の
# 実機ログで「コータスのひでり」発動時の実文言が「ひざ日差しがつよ強くなった」で
# 「ひざしが」に一致しないことを確認）。壁と同じ「技名/特性名そのもの」を直接マッチ
# する方式に統一。天候は技（あまごい/にほんばれ等）でも特性（あめふらし/ひでり等）
# でも発動メッセージが共通のため、技名・特性名を両方登録するだけで両対応できる。
_WEATHER_KEYWORDS = {
    "にほんばれ": "にほんばれ", "ひでり": "にほんばれ",       # 技: にほんばれ / 特性: ひでり
    "あまごい": "あまごい", "あめふらし": "あまごい",         # 技: あまごい / 特性: あめふらし
    "すなあらし": "すなあらし", "すなおこし": "すなあらし",   # 技: すなあらし / 特性: すなおこし
    "ゆきげしき": "ゆき", "ゆきふらし": "ゆき",               # 技: ゆきげしき / 特性: ゆきふらし
}
# 天候を発生させる特性のキーワード（2026-08-16新設）。技と特性で発動メッセージの
# 検出キーワードは共有するが、特性由来の天候は技と違って5ターンで切れず、
# そのポケモンが場を離れるまで（近似実装では明示的に上書きされるまで）継続する。
# 表示文言も「あまごい」等の技名ではなく状態名にするための判定に使う
# （あめふらし由来の雨を「あまごいが4ターン継続中」と実況していた誤りの対策）。
_WEATHER_ABILITY_KEYWORDS = {"ひでり", "あめふらし", "すなおこし", "ゆきふらし"}
# 天候の表示名（技名ではなく状態名に統一・2026-08-16）。にほんばれ/あまごいは
# 技名でもあるため、特性由来の場合にLLMが「あまごいを使った」と誤読しないよう
# 状態名に正規化する。すなあらし/ゆきは元々状態名と技名がほぼ同一のためそのまま。
_WEATHER_DISPLAY_NAME = {"にほんばれ": "はれ", "あまごい": "あめ"}
_SCREEN_KEYWORDS = {"リフレクター": "リフレクター", "ひかりのかべ": "ひかりのかべ",
                    "オーロラベール": "オーロラベール"}
# ウェザーボールは天候下で技タイプが変わる（無天候時はノーマル・DB値のまま）。
# 2026-08-08発見: 天候「にほんばれ」中にペリッパーのウェザーボールが実際は炎技になる
# ことをLLMが自力で結びつけられず「水技」と誤って実況していた（renders/2026-06-07_12-48-22
# 実機検証）。タイプ相性ヒントと同じCicero型アーキテクチャ（Python側で確定計算）に倣い、
# ここで確定させてから_latest_move_type_hintに渡す。
_WEATHER_BALL_TYPE_BY_WEATHER = {
    "にほんばれ": "ほのお", "あまごい": "みず", "すなあらし": "いわ", "ゆき": "こおり",
}
# 溜め技（2ターン技）の効果ヒント・DB欠落時のフォールバック（2026-08-20新設）。
# DBのeffectテキストはPokeAPIキャッシュに日本語flavor_textが無い技（新世代の技に
# 多い。全919技中94件が該当）でNULLになり`_latest_move_effect_hint`が空を返すため、
# 実機renders/2026-08-18_22-24-52で「エレクトロビーム炸裂！」と1ターン目（溜め）を
# 攻撃済みであるかのように誤実況していた（雨→晴れに変わった後で溜め省略の特例も
# 発動しない状態だった）。DBに既に効果テキストがある溜め技（ソーラービーム等）は
# そちらで足りているため、ここにはDBがNULLの技のみを収録する（ダブり・記述の
# 食い違いを避けるため、DBに情報がある技はこの辞書で上書きしない）。
_CHARGE_MOVE_NOTES = {
    "エレクトロビーム": "1ターン目は特攻を上げるだけで攻撃せず、2ターン目に攻撃が発動する"
                       "溜め技。あめ状態の間は例外的に溜めなしで即座に攻撃できる。",
}
# トリックルーム/おいかぜは演出フレーバー文の推測キーワードだと実際のゲーム文言と
# 食い違い一度も検出できないバグがあった（2026-08-06発見）。壁（_SCREEN_KEYWORDS）と
# 同じ「技名そのもの」を直接マッチする方式に統一（2026-08-07・ユーザー判断）。
# おいかぜは現状特性発動がないため技名検出のみで足りる。
_TRICK_ROOM_KEYWORD = "トリックルーム"
# フィールドの開始メッセージ（2026-12-10）。OCRは「あしもと足下にくさ草がおいしげった!」の
# ようにふりがなが混ざるので、崩れにくい後半の語で判定する
_FIELD_START_KEYWORDS = {
    "おいしげ": "グラスフィールド",       # 足下に 草が おいしげった!
    "かけめぐ": "エレキフィールド",       # 足下に 電気が かけめぐる!
    "不思議な感じに": "サイコフィールド",  # 足下が 不思議な 感じに なった!
    "ふしぎな感じに": "サイコフィールド",
    "たちこめ": "ミストフィールド",       # 足下に 霧が たちこめた!
    "立ち込め": "ミストフィールド",
}
# 終了メッセージ「足下の 草が 消え去った!」（OCR実例: 「足あしもとえ去ったー」）
_FIELD_END_RE = re.compile(r"(?:足下|あしもと|足).{0,12}(?:消え去|え去っ)")
_TAILWIND_KEYWORD = "おいかぜ"

# 素早さのランクを下げる技 → 段階数（マイナス）。全て相手対象の技のみ収録
# （2026-08-04ユーザー提供リストより。まひ状態にする技/でんじは等はFieldPokemon.status
# 側で既に追跡済みのためここには含めない）。
# ⚠️みずあめボムは本来「命中時ではなく3ターンの間ターン終了時に毎回-1（合計最大-3）」だが、
# 検出時点で-1を即時適用する近似実装にしている（他の技と同じ即時1段階ダウン扱い）。
_SPEED_STAGE_MOVES = {
    "ローキック": -1, "じならし": -1, "がんせきふうじ": -1, "エレキネット": -1,
    "こごえるかぜ": -1, "マッドショット": -1, "とびつく": -1, "みずあめボム": -1,
    "いとをはく": -2, "わたほうし": -2, "どくのいと": -2,
}

# 技名・特性名（バトルメッセージ/コマンドエリアに出やすくポケモン名と混同される）
_MOVE_ABILITY_WORDS = {
    "みがわり", "まもる", "めいそう", "こわいかお", "いかく", "きんちょうかん",
    "ひかりのかべ", "リフレクター", "おいかぜ", "トリックルーム",
    "アンコール", "かなしばり", "テラバースト", "こうごうせい", "ちょすい",
    "ふゆう", "はやあし", "すてみ", "じしん", "ほのおのうず",
}

# 「相手を見る」UI オーバーレイ・システムテキスト（ポケモン名でないもの）
_UI_OVERLAY_WORDS = {
    "状態", "戦闘中", "タイプ", "テラスタイプ", "オンライン", "通信中",
    "ロノマル", "待機中", "ヒシン", "日", "ガラル", "アローラ",
    "通信待機中",  # Champions: 対戦相手との接続状態テキスト
}
# 部分一致で弾くシステムテキストのキーワード（ポケモン名に含まれないもの）
_UI_OVERLAY_SUBSTRINGS = {"通信待機", "待機中", "通信中"}

# 漢字のみのUIラベル（中国語ポケモン名フォールバックの除外リスト）
# 相手エリアに出る「かなを含まない漢字テキスト」は中国語名として素通しされるため、
# 日本語UIの漢字ラベルを明示的に除外する（実機で「能力」が幽霊登録された）
_CJK_UI_WORDS = {
    "能力", "特性", "持ち物", "状態", "急所", "選出", "交代", "通信", "待機",
    "説明", "戻", "勝負", "降参", "接続", "対戦", "観戦", "設定", "確認",
    "決定", "中止", "終了", "順番", "変更", "相手", "自分", "味方", "技",
}


def _ocr_results_to_text(
    ocr_results: list[dict],
    classifier: PokeClassifier | None = None,
) -> str:
    """OCR 結果を読みやすいテキスト文字列にまとめる（最大 OCR_MAX_CHARS 文字）。

    classifier が渡された場合は技名・特性名・アイテム名（単語として独立したもの）を除外する。
    助詞・助動詞を含む文脈付きテキスト（バトルメッセージ）は除外しない。
    これにより技選択画面の技一覧が ocr_text に混入するのを防ぐ。
    """
    lines = []
    for r in ocr_results:
        if r["confidence"] < 0.4:
            continue
        text = r["text"]
        # 技名・特性名・アイテム名（単語として独立したもの）を除外
        # 助詞・助動詞・感嘆符を含む場合はバトルメッセージなので残す
        # 「の」で終わるテキストはバトルメッセージの一部（「トルネロスの」等）なので残す
        # 「の」で終わらない場合は「キノコのほうし」等の技名・アイテム名も除外対象にする
        if (classifier is not None
                and len(text) >= 2
                and not any(c in text for c in "はがをにからでと！？")
                and not text.endswith("の")):
            cat = classifier.classify(text).category
            if cat in ("move", "ability", "item"):
                continue
        lines.append(text)
    text = " / ".join(lines) if lines else "（テキスト未検出）"
    return text[:OCR_MAX_CHARS]


def _proximity_pair(
    names: list[tuple[str, float, float]],
    hp_values: list[tuple[str, float, float]],
) -> list[tuple[str, str]]:
    """名前とHP値を近傍マッチング（Euclidean距離）でペアリングする。
    zip による y 座標順マッチングの代替。
    ダブルバトルで横並びの2匹はy座標が近くx座標が大きく異なるため、
    Euclidean距離でペアリングすると正しく対応付けられる。
    """
    if not names or not hp_values:
        return []
    pairs: list[tuple[str, str]] = []
    used: set[int] = set()
    for name, nx, ny in names:
        best_idx = -1
        best_dist = float("inf")
        for i, (hp, hx, hy) in enumerate(hp_values):
            if i in used:
                continue
            dist = ((nx - hx) ** 2 + (ny - hy) ** 2) ** 0.5
            if dist < best_dist:
                best_dist = dist
                best_idx = i
        if best_idx >= 0:
            pairs.append((name, hp_values[best_idx][0]))
            used.add(best_idx)
    return pairs


def _extract_structured_info(
    ocr_results: list[dict],
    classifier: PokeClassifier | None = None,
) -> dict:
    """
    OCR 結果から HP 値・ポケモン名候補を抽出して構造化する。

    classifier（PokeClassifier）が渡された場合は DB 照合でポケモン名のみを抽出し、
    技名・特性名・アイテム名・UIノイズを自動除外する。
    渡されない場合は従来の手動フィルターで動作する（フォールバック）。
    """
    # HP 抽出用（分母と分子を別グループで取得）
    hp_pattern = re.compile(r'\b(\d{1,3})/(\d{1,3})\b')
    # PP 最大値は 40 以下なので分母 >= 50 のみ HP として採用（PP 値との混同を防ぐ）
    _HP_MIN_DENOM = 50
    # チャンピオンズ: 相手HP%パターン（XX%形式）
    hp_pct_pattern = re.compile(r'(\d{1,3})%')
    # "/" を "1" または "7" と誤読するケース補正: "1551155"→"155/155", "1557155"→"155/155"
    _hp_slash_re = re.compile(r'^(\d{1,3})[17](\d{2,3})$')

    def _normalize_hp_text(t: str) -> str:
        """HP文字列のOCR誤読を補正する。O→0、{→8、スラッシュ誤読(1/7)→/"""
        t = t.replace('O', '0').replace('o', '0').replace('{', '8')
        m = _hp_slash_re.match(t)
        if m:
            cur, mx = int(m.group(1)), int(m.group(2))
            if cur <= mx:  # 分子 > 分母は誤補正として弾く
                t = f"{cur}/{mx}"
        return t

    hp_values: list[str] = []
    hp_player_with_xy: list[tuple[str, float, float]] = []   # (hp_str, center_x, center_y) 自分側
    hp_opponent_with_xy: list[tuple[str, float, float]] = []  # (hp_str, center_x, center_y) 相手側
    name_player_with_xy: list[tuple[str, float, float]] = []   # (name, center_x, center_y) 自分側
    name_opponent_with_xy: list[tuple[str, float, float]] = [] # (name, center_x, center_y) 相手側

    # 「相手を見る」状態確認パネル検出
    # "戦闘中" はこのパネル専用テキスト。ここではポケモンが画面上に並ぶため
    # y 座標ベースの自分/相手分類が信頼できない → 名前候補の収集をスキップする
    all_texts = {r["text"] for r in ocr_results if r["confidence"] >= 0.4}
    is_status_panel = any(
        "戦闘中" in t or "たたかえない" in t or "たたかえる" in t
        for t in all_texts
    )
    if is_status_panel:
        log.debug("「相手を見る」パネル検出 → ポケモン名候補収集をスキップ")

    # 技の詳細（つよさの表示・「能力」「ステータス」タブ）パネル検出
    # 自分の全ポケモン（場・控え問わず）が画面左側に縦一列で表示され、
    # 上位2匹（場のポケモン）が y<_PLAYER_Y_THRESHOLD の「相手」帯に入り込む。
    # 実機（07-03-23-34-29）でガオガエン・メタグロスが相手ポケモンとして誤登録され、
    # 本物の相手ポケモンが「新顔が登場した」と誤判定されて即時evictされた
    # （フシギバナ・リザードン誤消失）ため、状態確認パネルと同様に名前候補収集をスキップする。
    is_move_detail_panel = (
        any("能力" in t for t in all_texts) and any("ステータス" in t for t in all_texts)
    )
    if is_move_detail_panel:
        log.info("技の詳細（つよさの表示）パネル検出 → ポケモン名候補収集をスキップ")

    for r in ocr_results:
        if r["confidence"] < 0.4:
            continue
        text = r["text"].strip()
        text_norm = _normalize_hp_text(text)

        # HP 値を抽出（分母 < 50 は PP 値のため除外し continue で名前候補にも入れない）
        m = hp_pattern.search(text_norm)
        if m:
            cur_val = int(m.group(1))
            denom = int(m.group(2))
            if denom >= _HP_MIN_DENOM and cur_val <= denom:  # 現在値 > 最大値は誤読として弾く
                hp_str = f"{m.group(1)}/{m.group(2)}"
                hp_values.append(hp_str)
                # y座標で自分/相手側に分類（HP値を場のポケモンに紐付けるため）
                bbox_hp = r.get("bbox", [])
                if bbox_hp:
                    cx = (bbox_hp[0][0] + bbox_hp[2][0]) / 2
                    cy = (bbox_hp[0][1] + bbox_hp[2][1]) / 2
                    if cy < _PLAYER_Y_THRESHOLD:
                        hp_opponent_with_xy.append((hp_str, cx, cy))
                    else:
                        hp_player_with_xy.append((hp_str, cx, cy))
                else:
                    hp_player_with_xy.append((hp_str, 960.0, 999.0))  # bbox なし → 自分側に追加
            continue

        # チャンピオンズ: 相手HP%パターン（XX%形式）
        # 状態確認パネル・技の詳細パネル中は複数ポケモンのHP%が混在するためスキップ
        if not is_status_panel and not is_move_detail_panel:
            m_pct = hp_pct_pattern.search(text_norm)
            if m_pct:
                pct_val = int(m_pct.group(1))
                if pct_val <= 100:
                    hp_str = f"{pct_val}%"
                    bbox_hp = r.get("bbox", [])
                    if bbox_hp:
                        cx = (bbox_hp[0][0] + bbox_hp[2][0]) / 2
                        cy = (bbox_hp[0][1] + bbox_hp[2][1]) / 2
                        if cy < _PLAYER_Y_THRESHOLD:
                            hp_opponent_with_xy.append((hp_str, cx, cy))
                    continue

        # 状態確認パネル・技の詳細パネル中は名前候補収集しない（HP値は上で収集済み）
        if is_status_panel or is_move_detail_panel:
            continue

        # 「ポケモン名」形式（ゆけ！アニメ中）の山括弧を除去してポケモン名として取り出す
        # 例: 「ガブリアス」→ ガブリアス / 「ガブリアス！」→ ガブリアス！
        if text.startswith("「") or text.endswith("」"):
            text = text.strip("「」").strip()
            if not text:
                continue

        # 共通の軽量フィルター（DB 照合前に除外）
        # _UI_OVERLAY_WORDS は PokeClassifier 使用時も必ず適用（通信中・待機中等のシステムテキスト除外）
        if (text.startswith("Lv") or re.match(r'^[\d\s/]+$', text)
                or text in _UI_WORDS or text in _UI_OVERLAY_WORDS
                or any(kw in text for kw in _UI_OVERLAY_SUBSTRINGS)
                or text in _BATTLE_RESULT_WORDS
                or any(kw in text for kw in _BATTLE_RESULT_WORDS)
                or (re.match(r'^[A-Za-z0-9\s]+$', text) and len(text) < 4)
                or text.endswith("の") or text.endswith("「") or text.endswith("!")):
            continue

        # タイプ表示テキスト除外（「タイプ」→「タイプ：ヌル」への誤 fuzzy マッチ防止）
        if "タイプ" in text or "テラスタイプ" in text:
            continue

        # bbox の中心 x/y 座標で自分/相手エリアを判定
        # PokeClassifier がある場合はコマンドエリアフィルターをスキップ:
        #   技名・特性名は classifier が "move"/"ability" として除外できるため、
        #   フィルターで自分ポケモン名（画面下部 y>700）まで除外してしまう問題を回避する
        bbox = r.get("bbox", [])
        if bbox:
            center_x = (bbox[0][0] + bbox[2][0]) / 2
            center_y = (bbox[0][1] + bbox[2][1]) / 2
            if classifier is None and center_y > _COMMAND_Y_MIN:
                continue  # PokeClassifier なし時のみコマンドメニュー内を除外
        else:
            center_x = 960  # bbox なし → 中央扱い
            center_y = 999  # bbox なし → 自分側扱い

        # ── PokeClassifier で分類 ─────────────────────────────────────────
        if classifier is not None:
            result = classifier.classify(text)
            if result.category != CATEGORY_POKEMON:
                # 相手エリアで認識不能かつ「中国語ポケモン名」らしいテキストはそのまま登録
                # （相手プレイヤーのゲームが中国語設定の場合の対応）
                if (center_y < _PLAYER_Y_THRESHOLD
                        and result.category == "unknown"
                        and 2 <= len(text) <= 8):
                    has_cjk  = any('\u4e00' <= c <= '\u9fff' for c in text)
                    has_kana = any('\u3040' <= c <= '\u30ff' for c in text)
                    # 日本語UIの漢字ラベルがこのフォールバックを通過して幽霊登録される
                    # （実機で「能力」が相手ポケモンとして登録され場スロットまで占有した）ため除外
                    if has_cjk and not has_kana and text not in _CJK_UI_WORDS:
                        log.debug("中国語ポケモン名候補: %s", text)
                        name_opponent_with_xy.append((text, center_x, center_y))
                # ポケモン名でなければ除外（技・特性・アイテム・不明）
                continue
            # 正規化された名前（OCR 誤読を補正）を使う
            canonical = result.canonical_ja
            log.debug("PokeDB分類: %s → %s (score=%.1f)", text, canonical, result.score)
        else:
            # フォールバック: 手動フィルター（DB 未使用時）
            if text in _MOVE_ABILITY_WORDS or text in _UI_OVERLAY_WORDS:
                continue
            canonical = text

        # 自分/相手エリアに振り分け（x/y座標も記録）
        if center_y < _PLAYER_Y_THRESHOLD:
            name_opponent_with_xy.append((canonical, center_x, center_y))
        elif center_y > _PLAYER_NAME_Y_MIN:
            name_player_with_xy.append((canonical, center_x, center_y))
        # 500 <= cy <= 930 の中間帯（メッセージ/選出/パネル）はどちらの候補にもしない

    # y座標（同y時はx座標）でソート（画面の上から下の順）
    hp_player_with_xy.sort(key=lambda t: (t[2], t[1]))
    hp_opponent_with_xy.sort(key=lambda t: (t[2], t[1]))
    name_player_with_xy.sort(key=lambda t: (t[2], t[1]))
    name_opponent_with_xy.sort(key=lambda t: (t[2], t[1]))

    hp_values_player   = [hp for hp, _, _ in hp_player_with_xy[:2]]
    hp_values_opponent = [hp for hp, _, _ in hp_opponent_with_xy[:2]]
    name_candidates_player   = [n for n, _, _ in name_player_with_xy[:5]]
    name_candidates_opponent = [n for n, _, _ in name_opponent_with_xy[:5]]

    # 名前+HPペア: 近傍マッチング（Euclidean距離）で対応付け
    # ダブルバトルでは横並びの2匹のyが近く zip だと順序が逆転するケースがあるため
    player_pokemon_hp   = _proximity_pair(name_player_with_xy[:5],   hp_player_with_xy[:2])
    opponent_pokemon_hp = _proximity_pair(name_opponent_with_xy[:5], hp_opponent_with_xy[:2])

    # x座標でソートしてスロット別HP（0=左スロット, 1=右スロット）を作成
    # 近傍マッチングに依存せず画面左右の固定位置でHPを割り当てるため
    hp_player_by_slot   = [hp for hp, _, _ in sorted(hp_player_with_xy,   key=lambda t: t[1])[:2]]
    hp_opponent_by_slot = [hp for hp, _, _ in sorted(hp_opponent_with_xy, key=lambda t: t[1])[:2]]

    # COMMAND テキストの cy を検出（画面種別の判定に使用）
    # cy ≈ 377: 行動選択・技選択画面（HP表示あり） → HP セット対象
    # cy ≈ 129: 対象選択・交換選択画面（HP混在）   → HP セット除外
    _command_re = re.compile(r'[Cc][O0oQ][Mm][Mm][Aa@][Nn][Dd]')
    command_cy: float | None = None
    for r in ocr_results:
        if r["confidence"] >= 0.4 and _command_re.search(r["text"]):
            bbox = r.get("bbox", [])
            if bbox:
                command_cy = (bbox[0][1] + bbox[2][1]) / 2
                break

    return {
        "hp_values":              hp_values,
        "hp_values_player":       hp_values_player,
        "hp_values_opponent":     hp_values_opponent,
        "name_candidates_player":   name_candidates_player,
        "name_candidates_opponent": name_candidates_opponent,
        "player_pokemon_hp":    player_pokemon_hp,    # [(name, hp), ...] y座標ソート済み
        "opponent_pokemon_hp":  opponent_pokemon_hp,
        "hp_player_by_slot":    hp_player_by_slot,    # [左HP, 右HP] x座標ソート
        "hp_opponent_by_slot":  hp_opponent_by_slot,
        "hp_player_with_xy":    hp_player_with_xy[:4],    # (hp, cx, cy) 位置ゲート用
        "hp_opponent_with_xy":  hp_opponent_with_xy[:4],
        "name_player_with_cx":   [(n, cx) for n, cx, _ in name_player_with_xy[:5]],
        "name_opponent_with_cx": [(n, cx) for n, cx, _ in name_opponent_with_xy[:5]],
        "command_cy":           command_cy,           # COMMAND テキストの y 座標（None=未検出）
    }


def _is_battle_screen(ocr_results: list[dict]) -> bool:
    """
    OCR テキストからバトル中の画面かどうかを簡易判定する。
    バトル外キーワードが含まれていたら False、
    OCR が 0 件の場合は判定できないので True（通過させる）。
    """
    if not ocr_results:
        return True
    texts = {r["text"] for r in ocr_results}
    for kw in _NON_BATTLE_KEYWORDS:
        if any(kw in t for t in texts):
            return False
    return True


def _build_game_state(
    ocr_results: list[dict],
    yolo_state: BattleState,
    event_type: str,
    prev_yolo: BattleState | None,
    classifier: PokeClassifier | None = None,
    ability_msg: dict[str, str] | None = None,
) -> dict:
    """
    OCR + YOLO 結果から Phi-3 に渡す game_state を組み立てる。
    HP・ポケモン名の精密なパースは難しいため、OCR 生テキストを
    実況文生成の追加コンテキストとして渡す。
    """
    # YOLO から状態異常・ボール数を取得
    # 状態異常は現在フレームから、ボール数はボールが見えていた最新フレーム（prev_yolo）から補完
    p_s = [s for s in [yolo_state.player_status_0, yolo_state.player_status_1] if s]
    o_s = [s for s in [yolo_state.opponent_status_0, yolo_state.opponent_status_1] if s]
    status_text = "/".join(p_s) if p_s else "なし"
    if o_s:
        status_text += f" / 相手: {'/'.join(o_s)}"

    ball_src = prev_yolo if prev_yolo else yolo_state
    p_balls = ball_src.player_balls.alive
    o_balls = ball_src.opponent_balls.alive

    structured = _extract_structured_info(ocr_results, classifier)

    return {
        "pokemon_player":   "（OCR参照）",
        "hp_player":        "?",
        "pokemon_opponent": "（OCR参照）",
        "hp_opponent":      "?",
        "last_move":        "（OCR参照）",
        "status":           status_text,
        "balls_remaining":  [p_balls, o_balls] if (p_balls or o_balls) else [],
        "event_type":       event_type,
        "ocr_text":         _ocr_results_to_text(ocr_results, classifier),
        "hp_values":          structured["hp_values"],
        "hp_values_player":   structured["hp_values_player"],
        "hp_values_opponent": structured["hp_values_opponent"],
        "name_candidates_player":   structured["name_candidates_player"],
        "name_candidates_opponent": structured["name_candidates_opponent"],
        "player_pokemon_hp":        structured["player_pokemon_hp"],
        "opponent_pokemon_hp":      structured["opponent_pokemon_hp"],
        "hp_player_by_slot":        structured["hp_player_by_slot"],
        "hp_opponent_by_slot":      structured["hp_opponent_by_slot"],
        "name_player_with_cx":      structured["name_player_with_cx"],
        "name_opponent_with_cx":    structured["name_opponent_with_cx"],
        "ability_msg_player":       (ability_msg or {}).get("player", ""),
        "ability_msg_opp":          (ability_msg or {}).get("opp", ""),
        "command_cy":               structured["command_cy"],
    }


# ─── バトルフェーズ分類 + イベント検知 ───────────────────────────────────────

class BattlePhaseClassifier:
    """
    OCR テキストから現在のバトルフェーズを分類し、
    フェーズ遷移からイベントを検知する。

    フェーズ:
      command_select  ─ コマンド選択中（たたかう表示）
      switch_select   ─ 交代選択中
      animation       ─ 技アニメーション中（ダメージテキスト出現）
      faint           ─ HP=0 検知
      battle_end      ─ 勝敗決定
      unknown         ─ 判定不能（演出中など）

    イベント（フェーズ遷移）:
      battle_start  ─ 初回 command_select 出現
      move_used     ─ command_select → それ以外
      switch        ─ switch_select 出現
      faint         ─ faint フェーズ出現
      battle_end    ─ battle_end フェーズ出現
    """

    # コマンド選択画面の判定キーワード
    # 「ゆけつ」「いけつ」（ゆけっ！繰り出し演出）は除外する:
    # これらがあると繰り出しアニメーション中にも command_select と誤判定され、
    # 余分な move_used → turn_start サイクルが発生してターン数が多重カウントされる。
    # battle_start は「たたかう」初回出現で確実に検知できるため早期検知は不要。
    # 「様子を見る」「ログを見る」（2026-12-11追加）: チャンピオンズのコマンド画面の下に
    # 並ぶボタンで、技を選ぶ画面・相手を見るパネル・交代の画面を開いている間も出たままに
    # なる。「たたかう」は「ただかう」とよく読み違え、技を選ぶ画面では消えるため、
    # コマンドをすぐ選ぶとターン開始を取りこぼしていた（実機16-31-25の1回目でT8が欠落）。
    # 通信待機中の画面にも「様子を見る」は出るが、通信の判定を先に行うので影響しない。
    # 診断JSONL 19本のリプレイで、増えたターン開始はすべて実際のコマンド画面だった
    _COMMAND_KW    = {"たたかう", "どうする", "様子を見る", "ログを見る"}
    # 上のうち、コマンド画面以外（「様子を見る」で開くパネル）にも出たままになるもの（2026-12-12）。
    # ひんしのポケモンの代わりを選ぶ途中でもパネルは開けるため、気絶のあとはこれだけでは
    # コマンド画面とみなさない（_faint_guard 参照）
    _WEAK_COMMAND_KW = {"様子を見る", "ログを見る"}
    # 「こうたい」「ポケモンをえらんで」はSV版UIのラベル。Championsでは「交代する」
    # （conf0.99〜1.00で安定検出・診断ログ実測）を使うため追加。
    _SWITCH_KW     = {"こうたい", "ポケモンをえらんで", "交代する"}
    # 通信待機中: Champions特有の「全コマンド確定待ち」画面
    # ダブルバトルで双方の全コマンドが揃うまで表示される。
    # この画面の終了が「実際の行動開始（move_used）」の信頼できる唯一のシグナル。
    # 完全一致だと「通信待様中」（機→様）等のOCR誤読と低confで95%以上のフレームを
    # 取りこぼす（診断ログ6本で実測: 完全一致6〜52fに対し誤読・低confが数百〜数千f）。
    # ファジー正規表現＋専用conf閾値で判定する。「マッチング待機中」は対象外。
    _COMM_RE       = re.compile(r'通.?[待侍].中|^待機中$|通信中')
    # conf0.2でも実際は8割超のフレームを取りこぼす（診断ログ6本実測: conf中央値0.117）。
    # conf<0.05帯を確認しても中身はほぼ全て「通信待ば中」「通ル待機中」等の同一テキストの
    # 誤読バリエーションでノイズ混入はごく僅か。_COMM_RE自体が十分specificなため
    # conf閾値はほぼ無効化し、正規表現の一致自体を信頼する。
    _COMM_CONF_MIN = 0.0
    # 通信フェーズ入場に必要な連続検出秒数（単発誤検出・0.1〜0.3秒の微小ブリップの排除）。
    # フレーム数ベース（旧_COMM_ENTRY_FRAMES=2）だとサンプリングレート依存になり、
    # 30fpsリプレイでは0.07秒相当・本番1Hzでは2秒相当と挙動が変わってしまうため秒ベースに統一。
    # 本番1Hzでは連続2フレーム目（1.0秒）で確定し、旧実装と同じ入場遅延になる。
    _COMM_ENTRY_SEC      = 0.7
    _COMM_EXIT_GRACE_SEC = 3.0  # 通信フェーズ退出の猶予秒数（単発の取りこぼしを吸収）
    # 技選択画面の型相性ラベル（これが見えている = 技選択UI が開いている = command_select 継続）
    # 「こうかあり」はバトルメッセージには出ず技選択UIにのみ出現するため安全な指標
    # 「いまひとつ」「こうかなし」は技選択UIにも出るため _ANIM_KW から除外済み
    _TECH_SELECT_KW = {"こうかあり"}
    # バツグンだ・きゅうしょ・ひんし は技選択UIに出ないためアニメーション指標として残す
    _ANIM_KW       = {"バツグンだ", "きゅうしょ", "急所", "ひんし"}
    _END_KW        = {"勝負に勝", "勝負に負", "降参が選ばれ", "通信エラー", "切断されました",
                     "更新されるまで"}  # 成績更新待ち画面（正常決着後のフォールバック）
    # 選出画面キーワード（この画面中はバトルイベントを発火させない）
    _SELECTION_KW  = {"ポケモンを選んで", "選出", "きめる", "リーダー", "選出順"}
    # L50競技ポケモンの最低HPは約50以上なので、分母が50未満は除外
    _HP_ZERO_RE    = re.compile(r'(?:\b0/(?:[5-9]\d|\d{3})\b|\b0%\b)')

    # イベント別デバウンス秒数（_debounce はデフォルト値）
    _DEBOUNCE_OVERRIDES: dict[str, float] = {
        "turn_start": 15.0,  # ダブルバトル2匹目コマンド選択での余分な turn_start 発火を防ぐ
        "move_used":  10.0,  # 相手を見るパネル等で通信待機中バッジが十数秒隠れて再出現する
                              # ケースの再発火を抑える。faint後の繰り出し選択で再び通信待機中に
                              # なる正当なケース（20秒以上先）は許容される。
        "faint":      25.0,  # 相手を見るパネルが0/211を表示し続けることで多重発火する問題の防止
    }

    # turn_start脱出弁: move_usedを取りこぼすと_allow_turn_start=Falseのまま固着し、
    # turn_startが恒久的にブロックされてターン番号がズレ続ける（診断ログで実測）。
    # 閾値は動画内時間（=本番実時間）で実測して決定（診断JSONL 7本・30fps全数OCR）:
    #   セッション内のコマンド表示途切れ最大 5.7秒 < 10 < ターン間ギャップ最小 18.1秒
    #   turn_start間隔の最小 19.5秒 > 15
    # （旧値120/45秒はOCR処理時間で約11倍間延びした軸での実測に基づいており、
    #   真の時間軸ではターン間ギャップより大きく、脱出弁がほぼ開かなかった）
    _CMD_SESSION_GAP_SEC   = 10.0  # コマンド画面がこの秒数以上消えていたら新セッション
    _TURN_START_ESCAPE_SEC = 15.0  # 前回turn_start確定からこの秒数経過で脱出弁が開く
    # faint再アーム: 「0/211」等は相手を見るパネルで最大210秒表示され続ける（実測）。
    # 表示がこの秒数以上途切れてから再出現した場合のみ新しいfaintイベントとして扱う。
    _FAINT_REARM_SEC = 20.0

    def __init__(self, debounce_seconds: float = 10.0, clock=None):
        self._debounce = debounce_seconds
        # 時計注入: 動画検証では clock=（動画内時間を返す関数）を渡すことで、
        # デバウンス・脱出弁45s・セッション区切り120s等の全時間閾値が
        # 動画内時間で動き、本番（実時間=カメラ入力）と挙動が一致する。
        # デフォルトは実時間（ライブカメラ運用）。
        self._clock = clock if clock is not None else time.time
        self._last_event_time: dict[str, float] = {}
        self._prev_phase = "unknown"
        self._battle_started = False
        self._is_processing = False
        # move_usedまたはbattle_startの後にのみturn_startを許可するフラグ。
        # ダブルバトルで1匹目→2匹目コマンド選択中の余分なturn_startを
        # debounceに依存せず完全にブロックする。
        self._allow_turn_start = False
        # 通信フェーズ平滑化（入場確認・退出猶予）
        # 時刻の初期値は -inf: 動画内時間は0付近から始まるため、初期値0.0だと
        # 「最後に見てから十分経過した」系の判定が動画冒頭で誤って偽になる。
        self._comm_streak_start: float | None = None  # communication 連続検出の開始時刻
        self._comm_active = False                     # 確定済み通信フェーズ中か
        self._last_comm_seen = float("-inf")          # 最後に communication を検出した時刻
        # 通信待機中の表示が消えて退出猶予（_COMM_EXIT_GRACE_SEC）に入っているフレームか。
        # パイプラインはこれを見て密集OCRを move_used 確定より前に始める（2026-12-12）
        self.comm_exit_pending = False
        # turn_start脱出弁・faint再アーム用の追跡
        self._last_cmd_seen = float("-inf")           # 最後に command_select を見た時刻
        self._cmd_session_start: float | None = None  # 現在のコマンドセッションの開始時刻
        self._last_turn_start_fired = float("-inf")   # 最後に turn_start / battle_start が確定した時刻
        self._last_faint_seen = float("-inf")         # 最後に faint フェーズを見た時刻
        # 気絶のあと、代わりを選ぶ途中で開いた「様子を見る」パネルをコマンド画面と取り違えない
        # ためのガード（2026-12-12・実機17-24-15のT4）。faint を見たら立て、交代の画面・
        # 確定した通信待機中・「たたかう」等のはっきりしたコマンド画面を見たら下ろす
        self._faint_guard = False

    def set_processing(self, v: bool) -> None:
        self._is_processing = v

    def reset_after_processing(self, event_type: str | None = None) -> None:
        """処理完了後にフェーズ履歴をリセットし、直後の誤発火を防ぐ。
        処理中に _prev_phase が command_select で止まっていると、
        処理完了直後のフレームで command_select → unknown 遷移として
        move_used が即再発火する問題を防ぐ。
        """
        self._prev_phase = "unknown"
        now = self._clock()
        # move_used デバウンスを現在時刻に更新（処理完了直後の再発火を抑止）
        self._last_event_time["move_used"] = now
        # 注: 以前はfaint/move_used後にturn_startデバウンスも押し込んでいたが、
        # 真の時間軸ではfaint直後の本物のコマンド画面（最短6秒後・実測）を握りつぶして
        # ターン欠落の原因になっていたため撤去。turn_startの多重発火は
        # _allow_turn_start フラグと15秒デバウンスで引き続き防がれる
        # （診断JSONL 7本のリプレイで過剰カウントなしを確認済み）。

    def _is_communication(self, ocr_results: list[dict]) -> bool:
        """通信待機中/通信中の表示があるかをファジー判定する。"""
        for r in ocr_results:
            if r["confidence"] < self._COMM_CONF_MIN:
                continue
            txt = r["text"].replace(" ", "")
            if "マッチング" in txt:  # マッチメイキング画面の「マッチング待機中」は対象外
                continue
            if self._COMM_RE.search(txt):
                return True
        return False

    def _smooth_communication(self, raw: str) -> str:
        """communication フェーズの入退場を平滑化する。
        入場は連続 _COMM_ENTRY_SEC 秒の検出で確定（単発誤検出・微小ブリップの排除）、
        退場は _COMM_EXIT_GRACE_SEC の猶予付き（取りこぼしによる move_used 多重発火の防止）。
        退場確定フレームでは実際の画面種別に関わらず "unknown" を返す:
        communication→command_select と直接遷移すると turn_start の prev 条件に
        引っかかって move_used 後の turn_start が永久に発火できなくなるため、
        必ず communication→unknown→(次フレームで実フェーズ) の順に遷移させる。
        """
        self.comm_exit_pending = False
        if raw == "battle_end":
            self._comm_streak_start = None
            self._comm_active = False
            return raw
        now = self._clock()
        if raw == "communication":
            if self._comm_streak_start is None:
                self._comm_streak_start = now
            self._last_comm_seen = now
            if not self._comm_active and now - self._comm_streak_start >= self._COMM_ENTRY_SEC:
                self._comm_active = True
            return "communication" if self._comm_active else "unknown"
        self._comm_streak_start = None
        if self._comm_active:
            if now - self._last_comm_seen < self._COMM_EXIT_GRACE_SEC:
                self.comm_exit_pending = True
                return "communication"
            self._comm_active = False
            return "unknown"  # 退場確定の合成フレーム（communication→unknown 遷移で move_used 発火）
        return raw

    def classify(self, ocr_results: list[dict]) -> str:
        """OCR 結果から現在のフェーズを判定する（優先度順）。"""
        texts = {r["text"] for r in ocr_results if r["confidence"] >= 0.4}
        # OCR が1テキストを複数に分割するケースに対応（例:「勝負に」+「勝った！」）
        # ocr_results の順序（上→下・左→右）を維持して結合し、キーワードの分断を吸収する
        joined = "".join(r["text"].replace(" ", "") for r in ocr_results if r["confidence"] >= 0.4)

        if any(kw in t for kw in self._END_KW for t in texts) or any(kw in joined for kw in self._END_KW):
            return "battle_end"
        # 通信待機中: Champions特有の「全コマンド確定待ち」画面
        # この画面の終了を move_used のトリガーとして使う。
        # faint/switch_select より先にチェックして誤分類を防ぐ。
        # OCR誤読（通信待様中等）・低conf対策のためファジー判定（_COMM_RE参照）
        if self._is_communication(ocr_results):
            return "communication"
        # 選出画面: バトル前のポケモン選択画面（ここでのイベント発火を防ぐ）
        if any(kw in t for kw in self._SELECTION_KW for t in texts):
            return "selection_screen"
        if any(self._HP_ZERO_RE.search(r["text"]) for r in ocr_results if r["confidence"] >= 0.4):
            return "faint"
        if any(kw in t for kw in self._SWITCH_KW for t in texts):
            return "switch_select"
        if any(kw in t for kw in self._COMMAND_KW for t in texts):
            return "command_select"
        # 技選択画面中（「こうかあり」が表示）は command_select 継続とみなす
        # → 技選択UIの「いまひとつ」「こうかなし」が animation と誤判定されるのを防ぐ
        if any(kw in t for kw in self._TECH_SELECT_KW for t in texts):
            return "command_select"
        if any(kw in t for kw in self._ANIM_KW for t in texts):
            return "animation"
        return "unknown"

    @staticmethod
    def _is_info_panel(texts: set[str]) -> bool:
        """「様子を見る」で開くパネル（「能力」「ステータス」タブ、または相手を見るパネル）か。"""
        if any("能力" in t for t in texts) and any("ステータス" in t for t in texts):
            return True
        return any("戦闘中" in t or "たたかえない" in t or "たたかえる" in t for t in texts)

    def expect_replacement(self) -> None:
        """自分のポケモンが交代技で戻った＝次に代わりを選ぶ画面が来る、と知らせる（2026-12-30）。

        気絶のあとと同じで、代わりを選ぶ途中に「様子を見る」パネルを開くと、新しいターンの
        コマンド画面と取り違える（実機2026-12-29 21-29-27: ボルトチェンジのあとT2が早く始まり、
        以降のターンが1つずつずれた）。
        """
        self._faint_guard = True

    def _apply_faint_guard(self, raw: str, ocr_results: list[dict]) -> str:
        """気絶のあとの「様子を見る」パネルを command_select から外す（2026-12-12）。

        実機17-24-15: ライチュウがひんしになり、代わりを選ぶ途中でプレイヤーが「様子を見る」
        パネルを開いた。パネル下の「様子を見る」ボタンで command_select と判定され、さらに
        そのフレームではパネル内の「0/135」の確からしさが0.12で faint にならなかったため、
        faint→command_select の遷移でT4のturn_startが交代より前に出た。
        パネル自体はふつうのコマンド画面の途中でも開くので（診断JSONL 081225・140359）、
        パネルだけでは外さず、気絶を見てからはっきりしたコマンド画面を見るまでに限る。
        ガードは交代の画面・確定した通信待機中（detect 側）・「たたかう」等で下ろす。
        """
        if raw == "faint":
            self._faint_guard = True
            return raw
        # 通信待機中は raw では下ろさず、平滑化で確定してから detect 側で下ろす。実機17-24-15の
        # 回し直しで、ひんしのあとパネルが開く直前に「通ル待機中」(conf0.12)が0.1秒だけ映り、
        # 1フレームでガードが外れてT4のturn_startが早まった
        if raw in ("switch_select", "battle_end", "selection_screen"):
            self._faint_guard = False
            return raw
        if raw != "command_select":
            return raw
        texts = {r["text"] for r in ocr_results if r["confidence"] >= 0.4}
        strong_kw = (self._COMMAND_KW - self._WEAK_COMMAND_KW) | self._TECH_SELECT_KW
        if any(kw in t for kw in strong_kw for t in texts):
            self._faint_guard = False
            return raw
        if self._faint_guard and self._is_info_panel(texts):
            log.debug("[フェーズ] 気絶後の「様子を見る」パネル → command_select とみなさない")
            return "unknown"
        return raw

    def detect(self, ocr_results: list[dict]) -> str | None:
        """フェーズ遷移からイベントを返す。イベントなし or 処理中 は None。
        ただし battle_end は処理中でも割り込み検知する（実況中の試合終了を見逃さないため）。
        """
        raw = self._apply_faint_guard(self.classify(ocr_results), ocr_results)
        curr = self._smooth_communication(raw)
        if curr == "communication":
            self._faint_guard = False  # 確定した通信待機中＝代わりの選択は終わっている
        prev = self._prev_phase
        self._prev_phase = curr
        now = self._clock()

        # コマンド画面の出現を追跡（脱出弁用: 長い空白の後の出現 = 新しいコマンドセッション）
        if curr == "command_select":
            if now - self._last_cmd_seen >= self._CMD_SESSION_GAP_SEC:
                self._cmd_session_start = now
            self._last_cmd_seen = now
        # faint表示の継続を追跡（_FAINT_REARM_SEC 以上途切れてからの再出現のみ新イベント扱い）
        faint_rearmed = False
        if curr == "faint":
            faint_rearmed = now - self._last_faint_seen >= self._FAINT_REARM_SEC
            self._last_faint_seen = now

        # 処理中でも battle_end だけは割り込み検知
        if self._is_processing:
            if curr == "battle_end" and prev != "battle_end":
                self._battle_started = False
                # battle_end後の結果画面が command_select と誤分類されて
                # turn_start が発火するのを抑制する
                self._last_event_time["turn_start"] = now
                log.info(f"[フェーズ] {prev} → {curr} | イベント: battle_end (実況中割り込み)")
                return "battle_end"
            return None

        event: str | None = None

        # 選出画面中は battle_started / allow_turn_start をリセット（誤発火対策）
        if curr == "selection_screen":
            self._battle_started = False
            self._allow_turn_start = False

        if curr == "command_select" and not self._battle_started:
            self._battle_started = True
            # battle_start（最初のコマンド画面）＝T1の開始として扱い、T1中のturn_startは
            # 出さない（2026-12-10）。以前はTrueにして「2匹目のコマンド画面へ切り替わる
            # 一瞬の途切れ」でT1のturn_startを出していたが、途切れをOCRが拾わない試合では
            # T1が始まらず、1ターン目が丸ごとturn=0扱いになっていた（実機2本）
            self._allow_turn_start = False
            event = "battle_start"
        elif (curr == "command_select" and self._battle_started
              and prev not in ("command_select", "selection_screen", "communication")
              and self._allow_turn_start):
            # move_usedまたはbattle_start後の command_select = ターン開始。
            # _allow_turn_start=False（1匹目→2匹目コマンド選択中）はここでスキップされる。
            # debounceに依存しないため、操作が何秒かかっても余分なturn_startは発火しない。
            event = "turn_start"
        elif (prev == "communication" and curr not in ("communication", "battle_end")
              and self._battle_started):
            # 通信待機中終了 = 全コマンド確定後にアニメーション開始
            # Champions特有: ダブルバトルで双方の全コマンドが揃ったことを示す唯一の信頼できるシグナル。
            #
            # self._battle_started ガード（2026-08-12追加・パス1検証で発見）:
            # バトル開始前の「対戦準備中」画面には各プレイヤーの準備完了ステータスとして
            # 「待機中」が単独で表示される。_COMM_RE の `^待機中$` 枝（「通信待機中」の
            # OCR誤読対策）がこれにも一致してしまい、この画面を communication フェーズと
            # 誤判定→直後のポケモン入場演出への遷移で「通信フェーズ終了」と誤認識され、
            # ロスター未確定（情報収集中）のままmove_usedが発火していた（実機フレーム＋
            # 実OCRで確認: renders/2026-04-13_06-34-11・2026-04-13_21-46-08で実証）。
            # battle_start（初回command_select）は必ずこの準備画面より後に来るため、
            # battle_started済みであることを要求すれば試合前の誤発火だけを弾ける。
            event = "move_used"
        elif curr == "faint" and prev != "faint" and faint_rearmed:
            # エッジトリガ: 相手を見るパネル等で「0/211」が長時間残り、OCRのチラつきで
            # faint⇄他フェーズを往復するたびにデバウンス(25s)を貫通して再発火する問題の防止
            event = "faint"
        elif curr == "switch_select" and prev not in ("switch_select", "communication"):
            event = "switch"
        elif curr == "battle_end" and prev != "battle_end":
            event = "battle_end"
            self._battle_started = False
            self._allow_turn_start = False
            # battle_end後の結果画面が command_select と誤分類されて
            # turn_start が発火するのを抑制する
            self._last_event_time["turn_start"] = now

        # 脱出弁: move_used取りこぼしで_allow_turn_start=Falseのまま固着した場合の回復措置。
        # 新しいコマンドセッションの2フレーム目以降（開始10秒以内）かつ前回turn_start確定から
        # _TURN_START_ESCAPE_SEC 以上経過していれば、遷移条件・デバウンスを無視して発火する。
        # （通常経路がデバウンスで握りつぶされた場合も次フレームでここが拾う）
        escape = False
        if (event is None and curr == "command_select" and self._battle_started
                and self._cmd_session_start is not None
                and 0 < now - self._cmd_session_start <= 10.0
                and now - self._last_turn_start_fired >= self._TURN_START_ESCAPE_SEC):
            event = "turn_start"
            escape = True
            log.info("[脱出弁] turn_start を強制発火（前回確定から %.0f 秒・move_used 取りこぼしの疑い）",
                     now - self._last_turn_start_fired)

        if curr != prev:
            if event:
                log.info(f"[フェーズ] {prev} → {curr} | イベント: {event}")
            else:
                log.debug(f"[フェーズ] {prev} → {curr}")

        if event:
            no_debounce = {"battle_start", "battle_end"}
            debounce = self._DEBOUNCE_OVERRIDES.get(event, self._debounce)
            # デフォルト -inf: 時計の原点が0付近（動画内時間）でも初回イベントが誤デバウンスされない
            last = self._last_event_time.get(event, float("-inf"))
            if event not in no_debounce and not escape and now - last < debounce:
                log.debug(f"デバウンス中のためスキップ: {event} (残り {debounce-(now-last):.1f}s)")
                return None
            self._last_event_time[event] = now
            if event == "move_used":
                # move_used確定 → 次のコマンド選択でturn_startを許可。
                # 注: 以前はここでturn_startデバウンスも押し込んでいたが、本物のコマンド画面は
                # 通信フェーズ終了の数秒後（最短0.1秒・実測）に来るため、15秒デバウンスが
                # 直後の正当なturn_startを握りつぶしてターン欠落の主因になっていた（撤去済み）。
                self._allow_turn_start = True
            elif event == "turn_start":
                # turn_start確定 → 次のmove_usedまでturn_startを禁止
                # （1匹目→2匹目コマンド選択中の余分なturn_startをdebounce非依存でブロック）
                self._allow_turn_start = False
                self._last_turn_start_fired = now
            elif event == "battle_start":
                # T1のturn_start相当として記録（直後に脱出弁が誤発火するのを防ぐ）
                self._last_turn_start_fired = now

        return event


# ─── バトルメッセージ解析 ──────────────────────────────────────────────────────

# メッセージボックスROIから「[ポケモン名]の[技名]」を抜き出す正規表現
# 例: "バドレックスのブリザードランス！" → group(1)=バドレックス, group(2)=ブリザードランス
_MOVE_IN_MSG_RE = re.compile(r'(.{2,12})の(.{3,15}?)(?:[！!」]|$)')

# 技を「受けた側」「封じられた側」のメッセージ（2026-12-10）。
# 「ゴリランダーは アンコールを受けた!」「ボーマンダは かなしばりで ハイパーボイスが
# だせない!」は「Xは＋技名」の形をしているが、Xは技の使い手ではない。
# 実機で受けた側に推定の技（アンコール/かなしばり）が付いていた（3本）
_PASSIVE_MOVE_MSG_RE = re.compile(r'を受けた|受けている|(?:だせ|出せ|つかえ|使え)ない')


def _has_opponent_prefix(tokens_before: list[str]) -> bool:
    """技メッセージの使い手名の直前2トークンに「相手の」の手がかりがあるか（2026-12-10）。

    チャンピオンズの相手の技は「あいて／相手の ○○の ×× !」で、ふりがな「あいて」と
    「相手の」が別トークンになる。「相その」のような崩れ読みも拾うため「相」で始まる
    トークンも手がかりとみなす（ポケモン名に漢字は無い）。
    """
    return any("相手" in t or "あいて" in t or t.startswith("相") for t in tokens_before[-2:])

# OCR変形表記 → 正規技名 のマッピング
# PokeClassifier が技として認識できない OCR 誤読・変形表記を事前に正規化する。
# 例: ゲーム内テキスト「手助けする」は技名「てだすけ」に対応する表現で、
#     OCR がそのまま読んだ場合 PokeClassifier では「move」判定されない。
# 新しい変形表記が見つかったらここに追加するだけで対応できる。
_MOVE_ALIAS_MAP: dict[str, str] = {
    "手助けする":          "てだすけ",
    "手助けした":          "てだすけ",
    "手助け":              "てだすけ",
    "攻撃から身を守った":  "まもる",
}

# OCR 大文字かな→小文字かな正規化テーブル
# 例: 「サイドチエンジ」→「サイドチェンジ」、「きよじゆうだん」→「きょじゅうだん」
_OCR_KANA_NORM_RE = re.compile(
    r'(?<=[きしちにひみりぎじびぴ])[よゆ]|'  # ひらがな: きよ→きょ, じゆ→じゅ 等
    r'(?<=[チシジ])[エユ]|'                   # カタカナ: チエ→チェ, シユ→シュ 等
    r'(?<=[ファフヴウ])[オアイエ]|'            # フォ/ファ/ヴォ/ウィ 等
    r'デイ|テイ'                              # ディ/ティ
)
_OCR_KANA_NORM_MAP = {
    'よ': 'ょ', 'ゆ': 'ゅ',
    'エ': 'ェ', 'ユ': 'ュ',
    'オ': 'ォ', 'ア': 'ァ', 'イ': 'ィ', 'エ': 'ェ',
    'デイ': 'ディ', 'テイ': 'ティ',
}


def _normalize_ocr_kana(text: str) -> str:
    """OCR が大文字かなを小文字かなとして誤読する頻出パターンを補正する。

    例: サイドチエンジ → サイドチェンジ
        きよじゆうだん → きょじゅうだん
        ボデイプレス   → ボディプレス
        ワイドフオース → ワイドフォース
        ダブルウイング → ダブルウィング
    """
    def _replace(m: re.Match) -> str:
        s = m.group(0)
        return _OCR_KANA_NORM_MAP.get(s, _OCR_KANA_NORM_MAP.get(s[-1], s))

    return _OCR_KANA_NORM_RE.sub(_replace, text)


# メッセージボックスROI特有の既知OCR誤読（促音ッ/清音ツの混同など、_normalize_ocr_kana の
# 大文字→小文字かな正規化とは別種のため単純な文字列置換テーブルで対応する）
_MSG_OCR_FIX_MAP: dict[str, str] = {
    "バッグンだ": "バツグンだ",
}


def _normalize_ocr_message(text: str) -> str:
    """メッセージボックスROIのテキストに対する既知OCR誤読の補正。"""
    for wrong, correct in _MSG_OCR_FIX_MAP.items():
        text = text.replace(wrong, correct)
    return text


# 濁点・半濁点の除去（ひらがな/カタカナ両対応）。比較用の正規化にのみ使い、
# 表示・登録される名前自体は書き換えない。
# ポケモン名の同一性判定（BattleStateTracker._get_or_create の重複吸収）で、
# OCRの濁点誤読による表記ゆれ（例:「きねんびをすごした」/「きねんびをすこした」）が
# 中間の1文字違いのため既存の前方一致吸収では拾えず、同一個体が別スロットに
# 二重登録される事例が実機2026-09-06_21-31-02で発覚（2026-09-07対策）。
_DAKUTEN_NORM_MAP = str.maketrans(
    "がぎぐげご" "ざじずぜぞ" "だぢづでど" "ばびぶべぼ" "ぱぴぷぺぽ"
    "ガギグゲゴ" "ザジズゼゾ" "ダヂヅデド" "バビブベボ" "パピプペポ",
    "かきくけこ" "さしすせそ" "たちつてと" "はひふへほ" "はひふへほ"
    "カキクケコ" "サシスセソ" "タチツテト" "ハヒフヘホ" "ハヒフヘホ",
)


def _normalize_dakuten(text: str) -> str:
    """濁点・半濁点を除去した比較用の正規形を返す（表示や登録には使わない）。"""
    return text.translate(_DAKUTEN_NORM_MAP)


class BattleMessageParser:
    """
    バトル中に左下のメッセージボックスに表示されるテキストを解析し、
    フェーズ分類に頼らない詳細なバトルイベントを検出する。

    SVのメッセージボックスROI: x < 520, 740 < center_y < 930 (1920x1080)

    検出イベント:
      faint      ─ ○○は/が たおれた
      switch_in  ─ ○○、ゆけ / ○○が とびだした
      switch_out ─ もどれ、○○ / ○○と こうたいした
    """

    MSG_X_MIN  = 120   # メッセージボックス左端マージン
    # チャンピオンズ対応: メッセージが画面中央まで広がるため 520→900 に拡張（2026-04-18）。
    # 900→1150（2026-07-30）: 「(トレーナー名)は (称号) (ポケモン名)を 繰り出した!」形式
    # （称号はゲーム内の正規表示・OCR誤読ではない）で称号の分だけ末尾が右へ伸び、
    # 「繰り出した!」がROI外（cx>900）に切り捨てられて交代検出が丸ごと失敗していた
    # （実機: 07-00-19のガブリアス消失バグの真因）。診断JSONL6本の実データで
    # 「繰り出した!」の最大出現cxは1129だったため、余裕を見て1150に拡張。
    # 6本全数リプレイで新規イベント9件（すべて称号付き交代の正しい検出）・
    # 誤検出0件・既存イベントの欠落0件を確認済み（コマンド選択画面の技名・
    # 効果テキストは同y帯に存在するが、メッセージ表示中のフレームとは
    # 排他的なため実害なし）。
    MSG_X_MAX  = 1150
    MSG_Y_MIN  = 740
    MSG_Y_MAX  = 930
    DEDUP_TTL  = 8.0   # 同一イベントの重複発火を防ぐ秒数

    # 「あいて」「あい」= 「相手の」のOCR誤読プレフィックス
    # 「たおれたり/ゆ」= 「たおれた」のOCR誤読サフィックス
    _FAINT_RE      = re.compile(
        r'((?:あい(?:て)?\s*)?(?:相手の?\s*)?)'  # group1: 相手プレフィックス（空なら自分側）
        r'([^\s]{2,12})'                          # group2: ポケモン名（スペースなし 2〜12文字）
        r'(?:は|が)\s*たおれた[りゆ]?'           # 「たおれた」（OCR誤読サフィックスも許容）
    )
    # 自分がポケモンを繰り出すメッセージのパターン:
    #   旧: 「〇〇、ゆけ！」（名前が前）
    #   新: 「ゆけつ！ (げんきいっぱいの/二つ名) 〇〇！」（名前が後ろ・SVの実際の表示形式）
    # 2026-09-07修正: group2は従来「(?:\S+の\s+)?」で前置句が必ず「の」で終わる
    # （「げんきいっぱいの」等の体力フレーバー文）前提だったが、ポケモンの「二つ名」
    # （称号。付かないこともあり、付く場合「二つ名＋種族名」の形で自分・相手どちらの
    # 個体にも付きうる）は「の」で終わるとは限らない（実機: 「きねんびをすごした」）。
    # 「の」で終わらない二つ名が来ると前置句の省略可能グループが不成立になり、直後の
    # 単一トークン捕捉が二つ名自体を種族名と誤認し、後続の本来の種族名まで一度も
    # 到達しないまま切り捨てられていた（実機2026-09-06_21-31-02: states.jsonl/
    # manifest.jsonlのnameが「きねんびをすごした」のまま一度もリザードンに解決されず、
    # Biimパネル・音声にも生の二つ名が漏れた）。「ゆけ」〜文末記号までを丸ごと捕捉し、
    # 呼び出し側でスペース区切りの最終トークン（＝二つ名の有無によらず必ず種族名）
    # だけを採用する方式に変更（二つ名が無い場合も最終トークン＝唯一のトークンなので
    # 従来と同じ結果になる）。
    _SWITCH_IN_RE  = re.compile(
        r'(.{2,12})、?\s*ゆけ'                      # 「〇〇、ゆけ！」（名前が前・旧パターン保持）
        r'|ゆけ\S*\s+([^!！]{2,40})'                # 「ゆけつ！ (げんきいっぱいの/二つ名) 〇〇！」
        r'|(.{2,12})が\s*とびだした'                 # 「〇〇が とびだした」
    )
    # 「ゆけっ! (二つ名) 〇〇!」形式（名前が後ろ・文末の！まで読めているもの）。
    # _SWITCH_IN_RE は左から最初に当たった位置を採るため、メッセージ枠の手前に
    # ノイズ（実機2026-12-09: 「ダル ゆけっ! ひとになれてる ライチュウ!」）があると
    # 旧パターン「〇〇、ゆけ」が先に当たってノイズを名前として拾っていた。
    # この形が読めている時はこちらを優先する
    _SWITCH_IN_AFTER_RE = re.compile(r'ゆけ\S*\s+([^!！]{2,40})[!！]')
    # 相手がポケモンを繰り出すメッセージ: 「〇〇をくりだした！」
    # OCR誤読バリアント: くりだした → くゆだした（り→ゆ誤読）等に対応
    # トークン間スペース対応: 「ウルガモスを くゆだした」のようにスペース区切りでも捕捉
    # プレイヤー名の「は」を読み飛ばし: 「たかひとはウルガモスを」→ ウルガモスのみ捕捉
    # Champions対応: 漢字形式「繰り出した」/「繰ゆ出した」（り→ゆ誤読）も捕捉
    # 末尾見切れ対応: メッセージROIの下端で「〜を 繰」までしか読めないフレームが
    # 継続するケースがある（実機: 「rixohは ランクマスター ガブリアスを 繰」が
    # 10秒間一度も完全形にならず相手ガブリアスが未登録のままfaintも帰属失敗）。
    # 「繰」+末尾ノイズ最大3文字で文末なら繰り出しとみなす
    _KURIDASHITA_SFX = r'(?:く[りゆ]だした|繰[りゆ]出した|繰[\s\S]{0,3}$)'
    _OPPONENT_SWITCH_IN_RE = re.compile(
        r'(?:[^\s]{2,12}と\s*)?(?:[^\s]*は\s*)?([^\s]{2,12}?)を\s*' + _KURIDASHITA_SFX
    )
    # ダブルバトル「AとBをくりだした」形式でAとBを両方捕捉する専用RE
    _DUAL_OPPONENT_SWITCH_IN_RE = re.compile(
        r'([^\s]{2,12}?)と\s*([^\s]{2,12}?)を\s*' + _KURIDASHITA_SFX
    )
    _SWITCH_OUT_RE = re.compile(
        r'もどれ[、,]\s*(.{2,12})'          # SV: もどれ、〇〇（ひらがな）
        r'|(.{2,12})と\s*こうたいした'       # 交代技: 〇〇とこうたいした
        r'|(\S{2,12})\s*戻れ'               # Champions: 〇〇\n戻れ！（漢字）
        r'|([^\s]{2,12})を\s*引っ?[こ込]めた'  # 相手: 「(名前)は 〇〇を 引っこめた！」
        # 相手の引っ込めを取りこぼすと、そのポケモンが on_field のまま古い
        # slot_index を保持し続け、交代で入った別ポケモンと互いのHPバーを
        # 読み合う完全反転が起きる（実機で確認: リザードン⇔ガブリアス）
    )
    # 状態異常メッセージ: 「〇〇は まひじょうたいになった」等。
    # Champions は漢字形式（「眠ってしまった」「凍りついた」等）でも表示される。
    # 漢字状態語の前の [ぁ-んー\s]{0,4}? は OCR 断片ノイズの挟まり対策
    # （実機: 「ペリッパーは ねむ 眠ってしまった!」の「ねむ」で不成立だった）。
    # ⚠️ひらがな状態語側にはノイズスキップを入れないこと:
    # 「効果は いまひとつだ」の「(い)まひ」を拾う大量誤爆になる（実ログ53本で確認）
    _STATUS_RE = re.compile(
        r'(.{2,12})(?:は|が)\s*'
        r'(?:(まひ|やけど|もうどく|どく|こおり|ねむり)'
        r'|[ぁ-んー\s]{0,4}?(眠って|眠り|凍りつ|凍って|麻痺|猛毒|毒))'
        r'\s*(?:じょうたい|状態)?'
    )
    # 漢字形式 → トラッカー正規形（ひらがな）への変換
    _STATUS_KANJI_MAP = {
        "眠って": "ねむり", "眠り": "ねむり",
        "凍りつ": "こおり", "凍って": "こおり",
        "麻痺": "まひ", "猛毒": "もうどく", "毒": "どく",
    }

    def __init__(self, clock=None) -> None:
        self._seen: dict[tuple[str, str], float] = {}
        # 動画モードでは time.time() が実処理時間(OCR時間)を返し、動画内時間から
        # 大きく乖離するため（BattlePhaseClassifierと同じ問題）、clock注入に対応する。
        self._clock = clock or time.time

    def _extract_msg_text(self, ocr_results: list[dict]) -> str:
        """メッセージボックスROI内のテキストをy→x順に結合して返す。"""
        items: list[tuple[float, float, str]] = []
        for r in ocr_results:
            if r["confidence"] < 0.35:
                continue
            bbox = r.get("bbox", [])
            if not bbox:
                continue
            cx = (bbox[0][0] + bbox[2][0]) / 2
            cy = (bbox[0][1] + bbox[2][1]) / 2
            if self.MSG_X_MIN <= cx < self.MSG_X_MAX and self.MSG_Y_MIN < cy < self.MSG_Y_MAX:
                items.append((cy, cx, r["text"]))
        items.sort(key=lambda t: (round(t[0] / 40), t[1]))
        return _normalize_ocr_message(" ".join(t[2] for t in items))

    def parse(self, ocr_results: list[dict]) -> list[dict]:
        """OCR結果からメッセージイベントのリストを返す（重複はデバウンスでスキップ）。"""
        text = self._extract_msg_text(ocr_results)
        now = self._clock()
        events: list[dict] = []

        def _emit(event_type: str, pokemon: str, raw: str = "") -> None:
            # 末尾の感嘆符・括弧・読点はOCRノイズなので除去
            pokemon = pokemon.strip().rstrip('！!」、')
            if not pokemon:
                return
            key = (event_type, pokemon)
            if now - self._seen.get(key, 0.0) < self.DEDUP_TTL:
                return
            self._seen[key] = now
            events.append({"type": event_type, "pokemon": pokemon, "raw": raw or text})

        if text:
            m = self._FAINT_RE.search(text)
            if m:
                prefix, name = m.group(1), m.group(2)
                # 「相手の」プレフィックスがあれば相手側、なければ自分側
                is_opponent = bool(prefix.strip())
                if not is_opponent:
                    # 「相手の」の崩れ読み対策: 「あい 手の イトウは たおれたー」のように
                    # プレフィックスが分断されると自分側と誤判定され、同名ミラー戦で
                    # 生存中の自分ポケモンを誤ひんし化する（実機: 自分イダイトウ139/201）。
                    # 名前の直前に相手プレフィックスの痕跡があれば相手側として扱う
                    head = text[:m.start(2)][-10:]
                    if re.search(r'(?:あい\s*て?|相?手\s*の?)\s*$', head):
                        is_opponent = True
                if is_opponent:
                    _emit("opponent_faint", name)
                else:
                    # 同名ミラー対策: 直近で相手側として発火済みの名前（OCR欠けの
                    # 部分一致含む）はプレフィックス取りこぼしの再読とみなしスキップ
                    stripped = name.strip().rstrip('！!」、')
                    dup = any(et == "opponent_faint"
                              and now - t < self.DEDUP_TTL
                              and (nm in stripped or stripped in nm)
                              for (et, nm), t in self._seen.items())
                    if not dup:
                        _emit("faint", name)

            m_after = self._SWITCH_IN_AFTER_RE.search(text)
            m = self._SWITCH_IN_RE.search(text)
            if m_after:
                tokens = m_after.group(1).split()
                if tokens:
                    name = tokens[-1]
                    # OCRが名前を途中で区切った「オオニュー ラ!」「リザ ドン!」は、
                    # 2文字以下の切れ端を直前のトークンとつなげる（2026-12-09）
                    if len(name.rstrip('！!」、')) <= 2 and len(tokens) >= 2:
                        name = tokens[-2] + name
                    _emit("switch_in", name)
            elif m:
                switch_in_name = m.group(1) or m.group(2) or m.group(3) or ""
                if m.group(2):
                    # group2は「(二つ名) 種族名」の複数トークンをまとめて捕捉している
                    # ことがある（2026-09-07修正）。スペース区切りの最終トークンだけを
                    # 種族名として採用する（二つ名が無い場合は元々1トークンのみなので
                    # 挙動は変わらない）
                    tokens = switch_in_name.split()
                    if tokens:
                        switch_in_name = tokens[-1]
                _emit("switch_in", switch_in_name)

            # 「AとBをくりだした」: 先にDual REで1匹目・2匹目の両方を emit
            m2 = self._DUAL_OPPONENT_SWITCH_IN_RE.search(text)
            if m2:
                _emit("opponent_switch_in", m2.group(1))
                _emit("opponent_switch_in", m2.group(2))
            else:
                m = self._OPPONENT_SWITCH_IN_RE.search(text)
                if m:
                    _emit("opponent_switch_in", m.group(1))

            m = self._SWITCH_OUT_RE.search(text)
            if m:
                if m.group(4):
                    # 「(トレーナー名)は 〇〇を 引っこめた」は相手の交代のみ。
                    # 同名ミラー戦で自分側を誤ベンチ化しないようサイドを分けて発行する
                    # （実機: 「rixohは オオニューラを 引っこめた」で自分のオオニューラが
                    #   ベンチ化し、相手のオオニューラは場に残留した）
                    _emit("opponent_switch_out", m.group(4))
                else:
                    # もどれ、〇〇 / 〇〇 戻れ！ / 〇〇と こうたいした = 自分側の交代
                    _emit("switch_out",
                          (m.group(1) or m.group(2) or m.group(3) or ""))

        # 状態異常はROI外も含めた全OCRから検索（メッセージ表示フレームを取りこぼす場合に備える）
        full_text = " ".join(r["text"] for r in ocr_results if r["confidence"] >= 0.35)
        status_text = f"{text} {full_text}" if text else full_text
        m = self._STATUS_RE.search(status_text)
        if m:
            pokemon_name = m.group(1).strip().rstrip('！!」、')
            status = m.group(2) or self._STATUS_KANJI_MAP.get(m.group(3), m.group(3))
            if pokemon_name:
                key = ("status", pokemon_name)
                if now - self._seen.get(key, 0.0) >= self.DEDUP_TTL:
                    self._seen[key] = now
                    events.append({"type": "status", "pokemon": pokemon_name,
                                   "status": status, "raw": status_text})

        return events


# ─── 戦況トラッカー ────────────────────────────────────────────────────────────

@dataclass
class FieldPokemon:
    """1匹のポケモンの戦況スロット（ダブルバトル対応）。"""
    name: str
    hp: str | None = None                        # "176/176" 形式（最新HP）
    hp_turn: int = -1                             # hp を最後に更新した内部ターン（鮮度比較用）
    hp_pct_pixel: float | None = None            # ピクセル解析によるHP% (0.0-1.0)
    hp_px_turn: int = -1                          # hp_pct_pixel を最後に更新した内部ターン
    status: str | None = None                    # まひ / やけど / どく / ひんし
    moves_used: list[str] = field(default_factory=list)  # このポケモンが使った技リスト
    on_field: bool = False                        # 現在場にいるか
    fainted: bool = False                         # 気絶済みフラグ
    confidence: int = 0                           # 検出回数（信頼度）
    last_seen_turn: int = 0                       # 最後に検出されたターン番号
    slot_index: int | None = None                 # 画面スロット番号: 0=左(x<960), 1=右(x>=960)
    mega_evolved: bool = False                    # メガシンカ済みか（戦況推論強化・2026-08-04）
    mega_form: str = ""                           # メガシンカ後の姿の名前（メガリザードンX 等・決められなければ空・2026-12-10）
    max_hp_votes: dict[int, int] = field(default_factory=dict)  # 「X/Y」の分母Yの観測回数（最大HPの多数決・2026-12-13）
    max_hp_sure: bool = False                     # 満タンの表示で最大HPを確かめられたか（2026-12-29）
    full_bar_count: int = 0                       # HPバー満タンを続けて観測した回数


class BattleStateTracker:
    """
    試合全体の戦況を蓄積するクラス（ダブルバトル対応）。

    自分・相手それぞれ最大 4 スロットでポケモンを管理する。
    場のポケモン（on_field=True）は最大 2 匹まで（ダブルバトル制約）。
    HP はy座標分類で側ごとに紐付け、技はポケモンごとに記録する。
    """

    MAX_SLOTS       = 4    # 試合全体での最大登録数（4匹パーティ）
    MAX_ON_FIELD    = 2    # ダブルバトル: 同時に場に出せる最大数
    MAX_EVENTS      = 8
    MAX_TURN_HISTORY = 8   # ターン毎スナップショットの保持数（turn_history送信用）
    # on_field=True でこの「ゲームターン数」以上不検出なら場にいないと判断。
    # ⚠️ last_seen_turn は self.game_turn（実ターン数）で管理すること。
    # 内部イベントカウンター self.turn を使うと、メガシンカ・道具発動・毒ダメージ等
    # メッセージが立て込む区間で同一ターン内に update() が何度も呼ばれ、実際は
    # 1ターンも経っていないのに閾値を超えて誤って場から降ろしてしまう（実機:
    # 07-00-19でオオニューラ・イダイトウが同時に誤って場から降ろされ、片方は
    # 試合終了まで復帰しなかった）。
    _ON_FIELD_MISS_THRESHOLD = 3
    _HP_RE = re.compile(r'(\d{1,3})/(\d{1,3})')
    # 画面中央x座標: これより左がスロット0（左）、右がスロット1（右）
    _SLOT_X_CENTER = 960
    # HPバー中心x座標。hpbar_analyzer.slot_bar_centers() で _DEFAULT_SLOTS から算出する
    # （ハードコードだとROI再キャリブレーション時に手計算し忘れて静かにズレるため）。
    # ネームプレートは各バーの直上に表示され、cx はバー中心から±140px以内に収まる
    # （診断JSONL実測: 自分側 cx 200-299/600-699・相手側 cx 1200-1299/1600-1699 の
    #   2クラスタがバー中心 292/688・1336/1732 に対応）
    _SLOT_BAR_CENTERS = slot_bar_centers()
    # 最寄りバー中心からこの距離を超える cx はネームプレート由来ではない
    # （選出リスト cx≈250 が相手側スロットを誤取得するのを防ぐ）
    _SLOT_CX_TOLERANCE = 200

    # 場のコンディション持続ターン数（改善ロードマップ「戦況推論強化」続き・2026-08-04）。
    # 天候/壁は道具（天候石・ひかりのねんど）で8ターンに伸びる場合があるが、画面から
    # 道具の有無を判別できないため既定値（無強化）を使う近似実装。
    _WEATHER_DURATION = 5
    _SCREEN_DURATION = 5
    _TRICK_ROOM_DURATION = 5
    _TAILWIND_DURATION = 4
    _FIELD_MAX_DURATION = 8

    @staticmethod
    def _fuzzy_name_match(a: str, b: str) -> bool:
        """OCR揺らぎ（前方一致・末尾見切れ）を許容したポケモン名の同一性判定。
        完全一致 or どちらかがもう一方の部分文字列なら同一個体とみなす。
        """
        return a == b or a in b or b in a

    def __init__(self):
        self.turn = 0       # 内部イベントカウンター（_ON_FIELD_MISS_THRESHOLD 用）
        self.game_turn = 0  # 実際のゲームターン数（command_select 出現ごとに +1）
        self._player:   list[FieldPokemon] = []  # 自分の最大4匹
        self._opponent: list[FieldPokemon] = []  # 相手の最大4匹
        self._event_log: list[str] = []
        self._turn_history: list[str] = []  # ターン毎の場の状態スナップショット（turn_history送信用）
        # 低信頼経路（定期OCR）の新規登録ヒステリシス: (側, 名前) → (目撃数, 最終目撃turn)
        self._pending_new: dict[tuple[str, str], tuple[int, int]] = {}
        # スロット占有者の追跡（key例: "player_0"）と交代時コールバック
        # （HpBarAnalyzerの安定化状態リセット用。PipelineRunnerが接続する）
        self._slot_occupant: dict[str, str] = {}
        self.slot_reset_cb = None  # Callable[[str], None] | None
        # ボール数トラッキング（気絶推定・控え不明表示用）
        self._prev_opponent_alive: int | None = None  # 前ターンの相手生存数
        self._player_alive_count:  int | None = None  # 最新の自分生存数
        self._opponent_alive_count: int | None = None # 最新の相手生存数
        # 定期OCR数値HPの確定ヒステリシス: (側, スロット番号) → (読み値, 連続観測数)
        self._pending_ocr_hp: dict[tuple[str, int], tuple[str, int]] = {}

        # 場のコンディション（改善ロードマップ「戦況推論強化」続き・2026-08-04）。
        # 「開始ターン」だけ記録し、参照時に game_turn との差分から残りターン数を
        # 逆算する（毎ターンのデクリメント処理が不要・ターン検出の既存ロジックに
        # 一切手を加えずに済む設計）。
        self._weather: str | None = None
        self._weather_start_turn: int | None = None
        # 天候の発生源（技/特性）。技（あまごい等）は5ターンで切れるが、特性
        # （あめふらし等）は本来そのポケモンが場を離れるまで永続する（2026-08-16・
        # あめふらし由来の雨を「あまごいが4ターン継続中」と技扱いで実況していた
        # 誤りの対策）。to_context()で残りターン数の扱いを分岐するのに使う。
        self._weather_is_ability: bool = False
        self._screens: dict[str, tuple[str, int]] = {}       # side -> (名前, 開始turn)
        self._trick_room_start_turn: int | None = None
        self._tailwind_start_turn: dict[str, int] = {}       # side -> 開始turn
        # フィールド（2026-12-10）。終了メッセージで消す。取りこぼしに備えて
        # 最大ターン数（グランドコート込みの8ターン）でも切る
        self._field: str | None = None
        self._field_start_turn: int | None = None

    def _turns_left(self, start_turn: int | None, duration: int) -> int:
        """開始ターンと持続ターン数から、現在の残りターン数を逆算する（0以下なら終了扱い）。"""
        if start_turn is None:
            return 0
        return max(0, duration - (self.game_turn - start_turn))

    # ── 内部ヘルパー ─────────────────────────────────────────────────────────

    # 前方一致吸収の最小文字数: 2文字名（ピィ等）同士の偶発一致を避ける
    _ABSORB_MIN_LEN = 3
    # 低信頼経路（定期OCR）の新規登録ヒステリシス:
    # 1フレームのOCRノイズがPokeClassifierで実在名に化けて登録される幽霊
    # （ラン→トランセル等・実機で頻発）を防ぐため、複数サイクルの連続目撃を要求する
    _NEW_NAME_CONFIRM_COUNT = 2   # 新規登録に必要な目撃サイクル数
    _NEW_NAME_PENDING_TTL   = 8   # この内部ターン数以上空いたら目撃カウントを失効

    def _confirm_new_name(self, side: str, name: str) -> bool:
        """低信頼経路の新規名を _NEW_NAME_CONFIRM_COUNT 回目撃するまで保留する。"""
        cnt, last = self._pending_new.get((side, name), (0, -999))
        if self.turn - last > self._NEW_NAME_PENDING_TTL:
            cnt = 0
        cnt += 1
        self._pending_new[(side, name)] = (cnt, self.turn)
        if cnt < self._NEW_NAME_CONFIRM_COUNT:
            log.info(f"[戦況] 新規名 {name}（{side}）を保留（目撃{cnt}回・{self._NEW_NAME_CONFIRM_COUNT}回で登録）")
            return False
        return True

    def _get_or_create(self, slots: list[FieldPokemon], name: str,
                       low_trust: bool = False) -> FieldPokemon | None:
        """名前でスロットを検索。なければ新規作成（MAX_SLOTS を超えたら None）。

        low_trust=True は定期OCR由来の経路（update の名前蓄積・accumulate_player_name）。
        メッセージ確認済みの高信頼経路（繰り出し/ゆけっ！検出）は False（デフォルト）。

        幽霊ポケモン対策:
        ①前方一致吸収: OCRの末尾欠け誤読（リザードン→リザード）で同一ポケモンが
          別スロットに二重登録されるのを防ぐ。短い方が長い方の前方部分文字列なら
          同一個体とみなし、スロット名は長い方に揃える。
          注: ゴース/ゴーストのような実在の前方一致ペアは誤吸収するが、
          同一チームに揃う確率よりOCR末尾欠け誤読の頻度の方が圧倒的に高い。
        ②新規登録ヒステリシス（low_trust時のみ）: 新規名は複数サイクルの連続目撃で
          確定するまでスロットを作らない（1フレームのノイズ由来の幽霊登録防止）。
        ①-2濁点ゆらぎ吸収（2026-09-07追加）: OCRの濁点誤読（例:「きねんびをすごした」/
          「きねんびをすこした」）で中間の1文字だけ違う表記が同一個体として登録される。
          前方一致（①）は先頭からの一致しか見ないため中間の1文字違いを拾えず、
          実機2026-09-06_21-31-02で同一個体が別スロットに二重登録される事例が発覚した。
        ③満杯時eviction（高信頼経路のみ）: 満杯で新規登録できない場合、場におらず
          未気絶で目撃回数（confidence）最少のスロットを幽霊とみなして削除する。
          低信頼経路に許すと相手繰り出しメッセージの誤分類などで本物のスロットが
          道連れ削除される（実機で確認）。
        """
        for s in slots:
            if s.name == name:
                return s
        # ①前方一致吸収
        for s in slots:
            if min(len(s.name), len(name)) < self._ABSORB_MIN_LEN:
                continue
            if s.name.startswith(name):
                log.info(f"[戦況] {name} は既存 {s.name} の前方一致 → 同一個体として吸収")
                return s
            if name.startswith(s.name):
                log.info(f"[戦況] ロスターの {s.name} を {name} に更新（前方一致吸収）")
                s.name = name
                return s
        # ①-2 濁点ゆらぎ吸収: 前方一致では拾えない中間の1文字違い（清音/濁音・半濁音の
        # OCR誤読）を正規化して比較する。どちらの表記を残すかは判断材料が無いため
        # 既存スロットの表記をそのまま維持する（新規スロットは作らない）
        for s in slots:
            if min(len(s.name), len(name)) < self._ABSORB_MIN_LEN:
                continue
            if _normalize_dakuten(s.name) == _normalize_dakuten(name):
                log.info(f"[戦況] {name} は既存 {s.name} と濁点ゆらぎのみの一致 → 同一個体として吸収")
                return s
        # ②新規登録ヒステリシス（低信頼経路のみ）
        side = "自分側" if slots is self._player else "相手側"
        if low_trust and not self._confirm_new_name(side, name):
            return None
        if len(slots) < self.MAX_SLOTS:
            slot = FieldPokemon(name=name)
            slots.append(slot)
            return slot
        # ③満杯時eviction（場にいる・気絶済みスロットは本物確定なので対象外）
        candidates = [s for s in slots if not s.on_field and not s.fainted] if not low_trust else []
        if candidates:
            victim = min(candidates, key=lambda s: s.confidence)
            slots.remove(victim)
            log.info(f"[戦況] ロスター満杯 → 幽霊疑い {victim.name}（目撃{victim.confidence}回）を削除して {name} を登録")
            slot = FieldPokemon(name=name)
            slots.append(slot)
            return slot
        return None  # 全スロットが場or気絶済み: 登録不可

    def _cap_on_field(self, slots: list[FieldPokemon]) -> None:
        """ダブルバトル制約: 場に出せるのは最大 MAX_ON_FIELD 匹。超えた分は confidence が低い方を除外。"""
        on_field = [s for s in slots if s.on_field]
        if len(on_field) > self.MAX_ON_FIELD:
            sorted_on = sorted(on_field, key=lambda s: -s.confidence)
            for s in sorted_on[self.MAX_ON_FIELD:]:
                s.on_field = False

    # 最大HP（「X/Y」のY）を決めるのに必要な最少の観測回数
    _MAX_HP_MIN_VOTES = 2
    # 「162/162」のように分子と分母が一致した読みは、2か所が同じ値に読めているので
    # 1回で数票分とみなす（2026-12-29）
    _MAX_HP_FULL_VOTES = 3
    _FULL_BAR_PCT = 0.98     # HPバーがこれ以上なら満タン
    _FULL_BAR_MIN_COUNT = 3  # バーの古い値が残っている場合に備えて、続けて見えた回数で確かめる

    def _fix_max_hp_from_full_bar(self, slot: FieldPokemon, pct: float) -> None:
        """HPバーが満タンなのに「162/182」と読めている場合、分母の読み違いとみなして
        分子を最大HPにする。

        実機 2026-12-29: 試合の最初にポリゴンＺの「162/162」を「162/182」「162/184」と
        読んだ動画が3本中3本あり、その分母が多数決で先に決まって、後の正しい読み
        「63/162」まで「63/182」に書き換えていた。
        ダメージを受けた直後はバーの値が遅れて更新されるので、最大HPを一度でも
        満タンの表示で確かめたポケモンには使わない。
        """
        slot.full_bar_count = slot.full_bar_count + 1 if pct >= self._FULL_BAR_PCT else 0
        if slot.max_hp_sure or slot.full_bar_count < self._FULL_BAR_MIN_COUNT:
            return
        m = re.fullmatch(r'(\d+)/(\d+)', slot.hp or "")
        if not m:
            return
        cur, denom = int(m.group(1)), int(m.group(2))
        if not (0.8 * denom <= cur < denom):
            return
        log.info("[数値HP] %s の読み %s → %d/%d（HPバーが満タン）", slot.name, slot.hp, cur, cur)
        slot.max_hp_votes[cur] = max(slot.max_hp_votes.values(), default=0) + self._MAX_HP_FULL_VOTES
        slot.max_hp_sure = True
        slot.hp = f"{cur}/{cur}"

    def _fix_hp_denominator(self, slot: FieldPokemon, hp: str) -> str | None:
        """「現在HP/最大HP」形式の読みの分母（最大HP）を、そのポケモンでこれまで
        いちばん多く読めた分母にそろえる。書き込むべきHP文字列を返し、
        捨てるべき読みならNoneを返す（%形式などX/Y以外はそのまま返す）。

        最大HPは試合中に変わらないのに、分母は分子よりOCRで読み違えやすい
        （実機 2026-12-09 16-56-13: ボーマンダの「137/172」を「137/472」と
        2回続けて読み、約75秒間HP29%と扱われて「ほぼ瀕死」と誤実況した）。
        多数決なので、もし最初に読み違えた分母が先に票を集めても、
        正しい分母の票が上回れば自動で切り替わる。
        - 分母が多数決の値と違い、分子が多数決の値以下 → 分母を直して使う
        - 分子が多数決の値を超える → 分子か分母のどちらかが読み違いなので捨てる
        """
        m = re.fullmatch(r'(\d+)/(\d+)', hp)
        if not m:
            return hp
        cur, denom = int(m.group(1)), int(m.group(2))
        votes = slot.max_hp_votes
        votes[denom] = votes.get(denom, 0) + (self._MAX_HP_FULL_VOTES if cur == denom else 1)
        if cur == denom:
            slot.max_hp_sure = True
        best, best_cnt = max(votes.items(), key=lambda kv: kv[1])
        if best_cnt < self._MAX_HP_MIN_VOTES or denom == best:
            return hp
        if cur > best:
            log.info("[数値HP] %s の読み %s を捨てた（最大HP%dを超える）", slot.name, hp, best)
            return None
        fixed = f"{cur}/{best}"
        log.info("[数値HP] %s の読み %s → %s（最大HPを%dにそろえた）", slot.name, hp, fixed, best)
        return fixed

    def _assign_hp_to_on_field(self, slots: list[FieldPokemon], hp_list: list[str]) -> None:
        """on_field のポケモンに HP 値をインデックス順に割り当てる。
        HP=0での即気絶はしない（誤分類で無実のポケモンが気絶扱いになるのを防ぐ）。
        気絶判定は faint イベント時のみ行う。
        """
        on_field = [s for s in slots if s.on_field]
        for i, hp in enumerate(hp_list):
            if i < len(on_field):
                fixed = self._fix_hp_denominator(on_field[i], hp)
                if fixed:
                    on_field[i].hp = fixed

    def _assign_hp_to_on_field_smart(
        self,
        slots: list[FieldPokemon],
        hp_list: list[str],
        pokemon_hp_pairs: list[tuple[str, str]],
        allow_zero_hp: bool = False,
        has_name_candidates: bool = True,
    ) -> None:
        """HPを割り当てる。ペア情報があれば名前マッチ、なければインデックスベース（y座標ソート済み）。
        allow_zero_hp=False（デフォルト）の場合、HP=0/X は割り当てない（faintイベント以外での誤気絶防止）。
        has_name_candidates=False の場合、faintイベントで0/Xのインデックスベース割り当てをスキップ
        （is_status_panel時に名前なしで0/Xが誤ったポケモンに割り当てられる問題を防ぐ）。
        """
        # faintイベント以外では HP=0/X を除外（バドレックスのHP=0がミライドンに誤割り当てされる問題を防ぐ）
        if not allow_zero_hp:
            hp_list = [hp for hp in hp_list if not hp.startswith("0/")]
            pokemon_hp_pairs = [(n, hp) for n, hp in pokemon_hp_pairs if not hp.startswith("0/")]

        on_field = [s for s in slots if s.on_field]
        if pokemon_hp_pairs:
            # 名前ベースで割り当て（y座標ソート済みのペアを使用）
            matched: set[int] = set()
            for name, hp in pokemon_hp_pairs:
                for slot in on_field:
                    if id(slot) not in matched:
                        if self._fuzzy_name_match(slot.name, name):
                            fixed = self._fix_hp_denominator(slot, hp)
                            if fixed:
                                slot.hp = fixed
                            matched.add(id(slot))
                            break
        else:
            # フォールバック: インデックスベース（hp_list は y座標ソート済み）
            # has_name_candidates=False（is_status_panel等で名前未検出）かつfaintイベント中に
            # 0/X HP が含まれる場合はスキップ:
            #   相手を見るパネル表示中にHP値が誤った位置に分類され、
            #   インデックスベースで0/Xが別のポケモンに割り当てられる問題を防ぐ
            if not has_name_candidates and allow_zero_hp and any(hp.startswith("0/") for hp in hp_list):
                log.debug("[戦況] faintイベントで名前未検出・HP=0/X → インデックスベース割り当てをスキップ")
                return
            for i, hp in enumerate(hp_list):
                if i < len(on_field):
                    fixed = self._fix_hp_denominator(on_field[i], hp)
                    if fixed:
                        on_field[i].hp = fixed

    def assign_slots_from_ocr(
        self,
        player_name_cx: list[tuple[str, float]],
        opponent_name_cx: list[tuple[str, float]],
        command_cy: float | None = None,
    ) -> None:
        """定期OCRの名前+x座標からスロット番号を割り当てる（イベント外の補完）。
        イベント発火時のフレームはメッセージ画面等で相手ネームプレートが読めない
        ことが多く、update() 内の割当だけでは相手側の slot_index がほぼ付かない
        （実機で確認: 相手側のHPpxが1件も取れなかった）。

        command_cy が行動選択画面の範囲（300〜450）にある時のみ割り当てる:
        「相手を見る」パネル等では名前が本来と違う位置に表示され、そのcxで
        割り当てると別スロットのバーを読む誤割当が起きる（実機で確認:
        リザードン再登場後にガブリアスのバー位置へ誤割当）。
        """
        if command_cy is None or not (300 <= command_cy <= 450):
            return
        self._release_stale_slot_indices()
        self._assign_slot_indices(self._player,   player_name_cx,   "player")
        self._assign_slot_indices(self._opponent, opponent_name_cx, "opponent")

    # 数値HP表示の実在帯（1080p実測・診断JSONL 07-00-19全数OCRより）:
    # 自分側 X/Y 数値は cy 1000-1049 のみ（交換選択パネル等の危険帯は cy 750-799）
    # 相手側 HP% は cy 100-151 のみ（状態パネル等の危険帯は cy 350-399）
    _NUM_HP_PLAYER_Y_MIN = 950
    _NUM_HP_OPP_Y_MAX = 200

    def assign_hp_from_ocr(
        self,
        hp_player_with_xy: list[tuple[str, float, float]],
        hp_opponent_with_xy: list[tuple[str, float, float]],
    ) -> None:
        """定期OCRの数値HPを位置ゲートで検証してスロットへ割り当てる（イベント外の補完）。
        数値HPの割当は従来 update()（イベント経路）でしか行われなかったが、
        イベント発火時のフレームはメッセージ/アニメ画面でHP数値が映らないことが
        多く、画面に出ている正読値が毎回捨てられていた（実機で確認: 07-00-19 終盤の
        イダイトウ 7/201 が何度も正読されていたのに、HPpx の物理限界（バー15px未満=
        HP<6.6%は読めない）で残った古い 47%(px) が鮮度比較で勝ち続けた）。

        ゲートは command_cy（トークンOCRがフレーム単位で欠落し不安定）ではなく
        表示位置で行う: HP数値の実在帯（y）＋バー中心とのcx近接でスロットを直接
        決定する。数値がバー位置とセットで表示される以上、画面種別に依存しない。

        定期OCRはイベント経路よりサンプル数が多く、単発の数値誤読
        （例: 「0/205」→「1/205」）が刺さるリスクが上がるため、
        2回同じ読み値が観測された場合のみ割り当てる（幽霊登録と同じ考え方）。
        """
        for side, with_xy, slots in (
                ("player",   hp_player_with_xy,   self._player),
                ("opponent", hp_opponent_with_xy, self._opponent)):
            centers = self._SLOT_BAR_CENTERS[side]
            by_slot = ["", ""]
            for hp, cx, cy in with_xy:
                if side == "player" and cy < self._NUM_HP_PLAYER_Y_MIN:
                    continue
                if side == "opponent" and cy > self._NUM_HP_OPP_Y_MAX:
                    continue
                idx = 0 if abs(cx - centers[0]) <= abs(cx - centers[1]) else 1
                if abs(cx - centers[idx]) > self._SLOT_CX_TOLERANCE:
                    continue
                if not by_slot[idx]:
                    by_slot[idx] = hp
            confirmed = self._confirm_ocr_hp(side, by_slot)
            for s in slots:
                i = s.slot_index
                if not (s.on_field and i is not None
                        and i < len(confirmed) and confirmed[i]):
                    continue
                # 1桁%（1-9%）はターゲット選択カーソル等のUI遮蔽で先頭桁が
                # 隠れた誤読（72%→「2%」・conf1.0で14秒継続を実測）と区別が
                # つかないため、既知HPがすでに低い場合のみ受け付ける
                # （誤情報より欠落マシ。本物の低HP進行 13%→2% 等は通る）
                m_pct = re.fullmatch(r'([1-9])%', confirmed[i])
                if m_pct and not self._known_hp_is_low(s):
                    log.info("[数値HP] %s の1桁%%読み %s を保留（既知HPが高く先頭桁欠け疑い）",
                             s.name, confirmed[i])
                    confirmed[i] = ""
                    continue
                # 0/X・0% は _assign_hp_by_slot が誤気絶防止のため
                # 割り当てない → 実際に代入される値のみログする
                if (confirmed[i] != s.hp
                        and not confirmed[i].startswith("0/")
                        and confirmed[i] != "0%"):
                    log.info("[数値HP] %s → %s（定期OCR確定）",
                             s.name, confirmed[i])
            self._assign_hp_by_slot(slots, confirmed)

    @staticmethod
    def _known_hp_is_low(s: FieldPokemon, threshold: float = 0.25) -> bool:
        """既知のHP（数値・pxのいずれか）が threshold 以下なら True。
        どちらも不明なら False（=1桁%は棄却される側に倒す）。"""
        if s.hp_pct_pixel is not None and s.hp_pct_pixel <= threshold:
            return True
        if s.hp:
            m = re.match(r'^(\d+)/(\d+)$', s.hp)
            if m and int(m.group(2)) > 0:
                return int(m.group(1)) / int(m.group(2)) <= threshold
            if s.hp.endswith("%"):
                try:
                    return int(s.hp[:-1]) / 100 <= threshold
                except ValueError:
                    return False
        return False

    # %形式は1トークン内の桁欠け誤読（72%→2%）が同一画面で連続しやすく、
    # 2回一致では貫通した実例があるため3回一致を要求する。
    # X/Y形式はスラッシュ＋分母の構造で頑健なため2回のまま
    _OCR_HP_CONFIRM_XY = 2
    _OCR_HP_CONFIRM_PCT = 3

    def _confirm_ocr_hp(self, side: str, hp_by_slot: list[str]) -> list[str]:
        """同じ読み値が規定回数連続で観測されたスロットのみ通す（誤読の除去）。
        未読（空）のサイクルでは保留値を消さない: コマンド画面中は
        HP数値が読めないフレーム（技の説明パネル等）が頻繁に挟まり、
        消してしまうと連続一致が実機で事実上成立しない
        （実機 07-00-19 で確認: 7/201→空→7/201 の交互列で一度も確定しなかった）。"""
        confirmed: list[str] = []
        for i, hp in enumerate(hp_by_slot):
            key = (side, i)
            if not hp:
                confirmed.append("")
                continue  # 未読は矛盾情報ではない → 保留を保持
            prev_val, prev_cnt = self._pending_ocr_hp.get(key, (None, 0))
            cnt = prev_cnt + 1 if prev_val == hp else 1
            self._pending_ocr_hp[key] = (hp, cnt)
            need = (self._OCR_HP_CONFIRM_PCT if hp.endswith("%")
                    else self._OCR_HP_CONFIRM_XY)
            confirmed.append(hp if cnt >= need else "")
        return confirmed

    def _release_stale_slot_indices(self) -> None:
        """場を離れたポケモン（交代・気絶・不検出降ろし）の slot_index を解放する。
        物理スロット位置は交代のたびに入れ替わるため、古い slot_index を持ったまま
        再登場すると別のポケモンのHPバーを読み続ける（実機で確認: リザードンが
        T1の位置のままガブリアスのバー42%を「リザードン43%」として表示し続けた）。
        """
        for s in self._player + self._opponent:
            if not s.on_field and s.slot_index is not None:
                s.slot_index = None

    def _assign_slot_indices(
        self,
        slots: list[FieldPokemon],
        name_with_cx: list[tuple[str, float]],
        side: str,
    ) -> None:
        """初登場時に OCR x座標からスロット番号（0=左, 1=右）を割り当てる。
        固定閾値ではなく、同フレームで見えた未割り当てポケモン同士の相対x順で決定する。
        （SV のプレイヤー側2匹のHPバーは両方とも画面左半分に表示されるため
        cx=960 の固定閾値は使えない）
        候補が1匹しか見えず両スロット空きの場合は相対順が使えないため、
        _SLOT_BAR_CENTERS（side="player"/"opponent"）との近接で決定する。
        既に slot_index が設定済みのポケモンはスキップする。
        """
        # 名前マッチングで未割り当て on_field スロットと cx を収集
        candidates: list[tuple[FieldPokemon, float]] = []
        for name, cx in name_with_cx:
            for slot in slots:
                if self._fuzzy_name_match(slot.name, name):
                    if slot.on_field and slot.slot_index is None:
                        candidates.append((slot, cx))
                    break

        if not candidates:
            return

        # cx 昇順（画面左→右）でソートし、小さい方をスロット0、大きい方をスロット1
        candidates.sort(key=lambda t: t[1])

        # 既に割り当て済みのスロット番号を把握し、残り候補に空きスロットを割り当てる
        # （例: slot_0 が早期割済みで candidates に1匹だけ残った場合、slot_1 を割り当てる）
        used = {s.slot_index for s in slots if s.on_field and s.slot_index is not None}
        available = [i for i in range(2) if i not in used]

        if len(candidates) == 1 and len(available) == 1:
            candidates[0][0].slot_index = available[0]
            log.info(f"[スロット] {candidates[0][0].name} → スロット{available[0]} (cx={candidates[0][1]:.0f}, 空きスロット割当)")
        elif len(candidates) < len(available):
            # 両スロット空きで候補1匹: 相対x順では左右を決められない。
            # zip で機械的にスロット0を振ると画面右の候補が先取りして完全反転する
            # （実機で確認: フシギバナ cx=1672 がスロット0を先取り→後続リザードンが
            #   空きスロット割当で1に入り、HP表示が2匹丸ごと入れ替わった）。
            # 最寄りバー中心とのx近接で決定し、どのバーにも近くない候補
            # （選出リスト・パネル等の座標）は次フレーム以降に保留する。
            centers = self._SLOT_BAR_CENTERS[side]
            for slot, cx in candidates:
                if not available:
                    break
                idx = min(available, key=lambda i: abs(cx - centers[i]))
                if abs(cx - centers[idx]) > self._SLOT_CX_TOLERANCE:
                    log.info(f"[スロット] {slot.name} 保留 (cx={cx:.0f} がバー位置と不一致)")
                    continue
                slot.slot_index = idx
                available.remove(idx)
                log.info(f"[スロット] {slot.name} → スロット{idx} (cx={cx:.0f}, バー近接判定)")
        else:
            # 空きスロット番号のみを cx 昇順の候補に割り当てる
            # （固定で0,1を振ると使用中スロットと重複し、同じバーを2匹が読む）
            for (slot, cx), idx in zip(candidates, available):
                slot.slot_index = idx
                log.info(f"[スロット] {slot.name} → スロット{idx} (cx={cx:.0f})")

    def _assign_hp_by_slot(
        self,
        slots: list[FieldPokemon],
        hp_by_slot: list[str],
        allow_zero_hp: bool = False,
    ) -> None:
        """スロット番号（0=左, 1=右）でHPをポケモンに割り当てる。
        slot_index が設定済みのポケモンはスロット番号で割り当て。
        slot_index 未設定のポケモンはインデックス順フォールバックで割り当てる
        （テスト環境・初登場フレームで座標が未取得の場合の互換性維持）。
        allow_zero_hp=False の場合、HP=0/X は割り当てない（faintイベント以外での誤気絶防止）。
        """
        if not hp_by_slot:
            return
        effective = [
            hp if (allow_zero_hp or (not hp.startswith("0/") and hp != "0%")) else None
            for hp in hp_by_slot
        ]
        on_field = [s for s in slots if s.on_field]
        assigned_slots: set[int] = set()  # スロット番号ベースで割り当て済みのスロット

        # パス1: slot_index 設定済みのポケモンはスロット番号で割り当て
        for slot in on_field:
            if slot.slot_index is not None:
                i = slot.slot_index
                if i < len(effective) and effective[i]:
                    fixed = self._fix_hp_denominator(slot, effective[i])
                    if fixed:
                        slot.hp = fixed
                        slot.hp_turn = self.turn
                    assigned_slots.add(i)

        # パス2: slot_index 未設定のポケモンは「1対1で曖昧さがない場合のみ」割り当てる。
        # 2匹以上を登録順×x座標順で機械的にzipすると左右スワップが起きる
        # （実機で確認: T1でプテラのHP157がオオニューラに付いた）
        remaining_hp = [hp for i, hp in enumerate(effective) if i not in assigned_slots and hp]
        unassigned = [s for s in on_field if s.slot_index is None]
        if len(unassigned) == 1 and len(remaining_hp) == 1:
            fixed = self._fix_hp_denominator(unassigned[0], remaining_hp[0])
            if fixed:
                unassigned[0].hp = fixed
                unassigned[0].hp_turn = self.turn

    # ── メイン更新 ───────────────────────────────────────────────────────────

    def update(self, game_state: dict, event_type: str) -> None:
        """1 イベントごとに呼び出して戦況を更新する。"""
        self.turn += 1

        current_player_names   = set(game_state.get("name_candidates_player", []))
        current_opponent_names = set(game_state.get("name_candidates_opponent", []))

        # ── ポケモン名の蓄積・on_field 更新（自分側） ──────────────────────
        for name in current_player_names:
            # 相手側に登録済みかつ今フレームの相手エリアにも見えている場合 → 同名ポケモンの可能性あり → 両側に登録
            # 相手側に登録済みだが今フレームで自分エリアにしか見えない場合 → y座標誤分類の可能性 → スキップ
            # ただし自分側にも既に登録済みなら同名ポケモン確定 → スキップしない
            already_in_opponent = any(s.name == name for s in self._opponent)
            already_in_player_slots = any(s.name == name for s in self._player)
            if already_in_opponent and not already_in_player_slots and name not in current_opponent_names:
                continue  # 相手側にのみ登録済みで相手エリアにも見えていない → 誤分類として除外
            slot = self._get_or_create(self._player, name, low_trust=True)
            if slot:
                slot.confidence += 1
                slot.last_seen_turn = self.game_turn
                if not slot.fainted:
                    slot.on_field = True  # 現フレームで見えた → 場にいる

        # 長期間不検出のポケモンを場から降ろす（OCRノイズで一時的に消える場合は維持）
        for slot in self._player:
            if slot.on_field and not slot.fainted:
                if self.game_turn - slot.last_seen_turn > self._ON_FIELD_MISS_THRESHOLD:
                    slot.on_field = False
                    log.info(f"[戦況] {slot.name} が{self._ON_FIELD_MISS_THRESHOLD}ターン不検出 → 場から降ろす")

        # ── ポケモン名の蓄積・on_field 更新（相手側） ──────────────────────
        for name in current_opponent_names:
            already_in_player = any(s.name == name for s in self._player)
            if already_in_player and name not in current_player_names:
                continue  # 自分側に登録済みで自分エリアにも見えていない → 誤分類として除外
            slot = self._get_or_create(self._opponent, name, low_trust=True)
            if slot:
                slot.confidence += 1
                slot.last_seen_turn = self.game_turn
                if slot.fainted:
                    # OCR で再検出されたにもかかわらず fainted=True → 誤ひんし判定を解除
                    # （ボール数ロジックの誤判定でひんし扱いされたポケモンが復帰できるようにする）
                    slot.fainted = False
                    slot.on_field = True
                    log.warning("[戦況] %s が fainted=True だが OCR 再検出 → 誤ひんし解除", slot.name)
                else:
                    slot.on_field = True

        newly_removed_opponent: list[FieldPokemon] = []
        _on_field_opponent_names = {s.name for s in self._opponent if s.on_field and not s.fainted}
        for slot in self._opponent:
            if slot.on_field and not slot.fainted:
                # OCR で相手名が検出されている場合: そのフレームで見えないなら即座に降ろす
                # （交代直後に旧ポケモンが残り続けるのを防ぐ）
                missing_this_frame = bool(current_opponent_names) and slot.name not in current_opponent_names
                has_replacement_evidence = False
                if missing_this_frame:
                    # ダブルバトル対策（オーロンゲ消失バグ・実機07-03-23-34-29で確認）:
                    # このフレームに見えている名前が既知のパートナー1匹だけ（＝新顔が
                    # 登場していない）場合、これは「交代」の直接証拠ではなく単に2匹目の
                    # ネームプレートがそのフレームだけ読めなかっただけの可能性が高い。
                    # quick evictionは「未知の新しい名前が登場した」時のみ発火させ、
                    # それ以外はすぐ下のelif（game_turnベースの猶予）に委ねる。
                    other_known_names = _on_field_opponent_names - {slot.name}
                    has_replacement_evidence = any(
                        n not in other_known_names for n in current_opponent_names
                    )
                if missing_this_frame and has_replacement_evidence:
                    # こちらは「新しい名前の登場」という直接証拠に基づく即時判定のため、
                    # 意図的に self.turn（イベント単位）のままにする。self.game_turn化
                    # すると次のターン境界まで除去が遅延し、交代直後に旧ポケモンが
                    # 残り続けてしまう。
                    quick_threshold = 1
                    if self.turn - slot.last_seen_turn >= quick_threshold:
                        slot.on_field = False
                        newly_removed_opponent.append(slot)
                        log.info(f"[戦況] {slot.name} がOCR不検出（{slot.name} not in {current_opponent_names}）→ 場から降ろす")
                elif self.game_turn - slot.last_seen_turn > self._ON_FIELD_MISS_THRESHOLD:
                    slot.on_field = False
                    newly_removed_opponent.append(slot)
                    log.info(f"[戦況] {slot.name} が{self._ON_FIELD_MISS_THRESHOLD}ターン不検出 → 場から降ろす")

        # ダブルバトル制約: 場のポケモンは最大 2 匹
        self._cap_on_field(self._player)
        self._cap_on_field(self._opponent)

        # ── スロット番号の割り当て（初登場時・x座標ベース） ─────────────────
        # battle_start はゆけ！アニメーション中のフレームで、両ポケモン名が
        # 画面左側に集まって表示されるためスロット判定が不正確になる。
        # turn_start/move_used 以降の安定したフレームでのみスロットを確定する。
        if event_type != "battle_start":
            # 場を離れたポケモンの古い slot_index を解放してから割り当てる
            self._release_stale_slot_indices()
            player_name_cx   = game_state.get("name_player_with_cx", [])
            opponent_name_cx = game_state.get("name_opponent_with_cx", [])
            self._assign_slot_indices(self._player,   player_name_cx,   "player")
            self._assign_slot_indices(self._opponent, opponent_name_cx, "opponent")

        # ── OCR HP値をスロット番号（x座標）で割り当て ──────────────────────
        # COMMAND が行動選択・技選択画面（cy 300〜450）にある時のみセット。
        # 対象選択・交換選択画面（cy ≈ 129）やアニメーション中（COMMAND なし）は
        # OCR HP をセットせず HPpx（ピクセル解析）に任せる。
        _CMD_CY_MIN, _CMD_CY_MAX = 300, 450
        command_cy = game_state.get("command_cy")
        ocr_hp_valid = (command_cy is not None and _CMD_CY_MIN <= command_cy <= _CMD_CY_MAX)
        if ocr_hp_valid:
            hp_player_by_slot   = game_state.get("hp_player_by_slot", [])
            hp_opponent_by_slot = game_state.get("hp_opponent_by_slot", [])
            # フォールバック: y座標分類が完全に失敗して両方空の場合、hp_values を均等分配
            if not hp_player_by_slot and not hp_opponent_by_slot:
                all_hp = game_state.get("hp_values", [])
                hp_player_by_slot   = all_hp[:2]
                hp_opponent_by_slot = all_hp[2:4]
            allow_zero = (event_type == "faint")
            self._assign_hp_by_slot(self._player,   hp_player_by_slot,   allow_zero)
            self._assign_hp_by_slot(self._opponent, hp_opponent_by_slot, allow_zero)

        # ── ボール数トラッキング＆相手気絶推定 ──────────────────────────────
        balls = game_state.get("balls_remaining", [])
        cur_p_alive = balls[0] if len(balls) > 0 else None
        cur_o_alive = balls[1] if len(balls) > 1 else None
        # 相手のボール生存数が減少 + 今ターン降ろしたポケモンがいる → 気絶確定
        if (cur_o_alive is not None and self._prev_opponent_alive is not None
                and cur_o_alive < self._prev_opponent_alive
                and newly_removed_opponent):
            diff = self._prev_opponent_alive - cur_o_alive
            for slot in newly_removed_opponent[:diff]:
                if not slot.fainted:
                    slot.fainted = True
                    log.info(f"[戦況] {slot.name} が気絶（ボール数減少で確定: {self._prev_opponent_alive}→{cur_o_alive}）")
        # ボール数を更新（非None・非ゼロのみ採用してノイズを無視）
        if cur_p_alive:
            self._player_alive_count = cur_p_alive
        if cur_o_alive:
            self._opponent_alive_count = cur_o_alive
            self._prev_opponent_alive = cur_o_alive

        # 把握済み相手生存数 > ボール数 → 超過分を気絶確定
        # ボール数変化なし（ex. 2匹同時倒れでボールが一段階しか減らない）でも
        # 場から外れたまま再登場しないポケモンを気絶扱いにして控えを正確にする
        # newly_removed_opponent が存在する場合は check #1 で処理済み or
        # 交代アニメーション中のボール数一時ズレの可能性があるためスキップ。
        # current_opponent_names が空の場合（faintイベント・アニメーション中等）は
        # 相手の場の状態が不明なためボール数比較を信頼せずスキップ。
        if (not newly_removed_opponent
                and current_opponent_names
                and cur_o_alive is not None
                and cur_o_alive > 0):
            known_opponent_alive = len([s for s in self._opponent if not s.fainted])
            if known_opponent_alive > cur_o_alive:
                suspects = [s for s in self._opponent if not s.fainted and not s.on_field]
                excess = known_opponent_alive - cur_o_alive
                for s in suspects[:excess]:
                    s.fainted = True
                    log.info(
                        f"[戦況] {s.name} が気絶（把握数{known_opponent_alive}＞ボール数{cur_o_alive}で確定）"
                    )

        # ── 状態異常の更新（YOLO 由来） ─────────────────────────────────────
        status_raw = game_state.get("status", "")
        if status_raw and status_raw != "なし":
            parts = status_raw.split(" / 相手: ")
            p_status = parts[0] if parts[0] != "なし" else None
            o_status = parts[1] if len(parts) > 1 else None
            on_field_p = [s for s in self._player   if s.on_field]
            on_field_o = [s for s in self._opponent if s.on_field]
            if p_status and on_field_p:
                on_field_p[0].status = p_status
            if o_status and on_field_o:
                on_field_o[0].status = o_status

        # ── 気絶検知（faintイベント時: HP=0 に加えて明示的なマーク） ────────
        if event_type == "faint":
            newly_fainted_player = 0
            newly_fainted_opponent = 0
            for side in (self._player, self._opponent):
                for slot in side:
                    if slot.hp and (slot.hp.startswith("0/") or slot.hp == "0%") and not slot.fainted:
                        slot.fainted = True
                        slot.on_field = False
                        log.info(f"[戦況] {slot.name} が気絶（faintイベント）")
                        if side is self._player:
                            newly_fainted_player += 1
                        else:
                            newly_fainted_opponent += 1
            # ボール数が遅延している場合（アニメーション中）は fainted 数分デクリメント
            if newly_fainted_player and self._player_alive_count:
                self._player_alive_count = max(0, self._player_alive_count - newly_fainted_player)
            if newly_fainted_opponent and self._opponent_alive_count:
                self._opponent_alive_count = max(0, self._opponent_alive_count - newly_fainted_opponent)
                self._prev_opponent_alive = self._opponent_alive_count

        # ── イベントログ追記 ─────────────────────────────────────────────────
        ocr_snip = game_state.get("ocr_text", "")[:25]
        self._event_log.append(f"T{self.turn}:{event_type}[{ocr_snip}]")
        if len(self._event_log) > self.MAX_EVENTS:
            self._event_log.pop(0)

    def update_status_by_name(self, name: str, status: str) -> bool:
        """メッセージ由来の状態異常を名前で検索して記録する。"""
        slot = self._find_slot(name)
        if slot:
            slot.status = status
            log.info(f"[戦況] {slot.name} 状態異常: {status}（メッセージ由来）")
            return True
        return False

    def update_status_from_yolo(self, side: str, status: str, slot_idx: int | None) -> None:
        """YOLOアイコン/OCR bbox 検出による状態異常を場のポケモンに反映する。
        slot_idx が指定されている場合はそのスロットのポケモンにのみ付与する。
        slot_idx が None の場合、状態異常なしのポケモンが1匹だけなら付与する。
        いずれの場合も、対象ポケモンが既に同じ状態異常を持っていればスキップ。
        """
        target_side = self._opponent if side == "opponent" else self._player
        candidates = [p for p in target_side if p.on_field and not p.fainted]

        if slot_idx is not None:
            # スロット指定あり: そのスロットのポケモンにのみ付与（他スロットの状態は無関係）
            for p in candidates:
                if p.slot_index == slot_idx:
                    if not p.status:
                        p.status = status
                        log.info(f"[戦況] {p.name} 状態異常: {status}（OCRアイコン slot{slot_idx}）")
                    return  # 既設定済みでもスキップして終了
            # slot_indexが一致しない場合: status未設定の候補が1匹のみなら付与
            # （slot_index競合や未割り当ての両方を吸収する）
            no_status = [p for p in candidates if not p.status]
            if len(no_status) == 1:
                no_status[0].status = status
                log.info(f"[戦況] {no_status[0].name} 状態異常: {status}（OCRアイコン slot{slot_idx}）")
        else:
            no_status = [p for p in candidates if not p.status]
            if len(no_status) == 1:
                no_status[0].status = status
                log.info(f"[戦況] {no_status[0].name} 状態異常: {status}（OCRアイコン スロット不明）")

    # 確定状態異常技テーブル (技名 → 状態異常)
    # 技名はpokedb.sqlite の moves.name_ja と一致させること
    # ※ でんじは（単体技）はYOLOアイコン検出で正確なターゲットを特定するため除外
    # ※ 全体技/単体技を問わず、場に複数いる場合は全員に付与する（下記docstring参照）ため
    #   技ごとの範囲情報は持たない
    _STATUS_MOVE_TABLE: dict[str, str] = {
        "おにび":         "やけど",   # 全体技
        "どくどく":       "もうどく",
        "どくのこな":     "どく",
        "キノコのほうし": "ねむり",
        "さいみんじゅつ": "ねむり",
        "うたう":         "ねむり",
    }

    def apply_status_from_move(self, user_name: str, move_name: str) -> None:
        """確定状態異常技の効果から相手チームへ状態異常を推定付与する。
        OCRでメッセージが取れなかった場合の補完用。
        既に状態異常があるポケモン・気絶済みポケモンはスキップ。
        単体技でも場に複数いる場合は全員に付与する（ダブルバトルでターゲット特定不能のため）。
        """
        status = self._STATUS_MOVE_TABLE.get(move_name)
        if not status:
            return

        # 使用者がどちらのチームか判定（部分一致で対応）
        in_player = any(
            self._fuzzy_name_match(s.name, user_name)
            for s in self._player
        )
        target_side = self._opponent if in_player else self._player
        targets = [s for s in target_side if s.on_field and not s.fainted and not s.status]

        for target in targets:
            target.status = status
            log.info(f"[戦況] {target.name} 状態異常: {status}（{user_name}の{move_name}効果推定）")

    def update_pixel_hp(self, pixel_hp: dict[str, float | None]) -> None:
        """ピクセル解析HP%でFieldPokemonのhp_pct_pixelを更新する。
        slot_index 設定済みポケモンに優先割り当て。未設定が1匹だけなら
        物理スロット位置から早期割り当てを行う（T2等のOCR取得前フレームに対応）。
        """
        # 場を離れたポケモンの古い slot_index を解放（再登場時の別バー誤読防止）
        self._release_stale_slot_indices()
        side_map: dict[str, tuple[list[FieldPokemon], int]] = {
            "player_0":   (self._player,   0),
            "player_1":   (self._player,   1),
            "opponent_0": (self._opponent, 0),
            "opponent_1": (self._opponent, 1),
        }
        for key, pct in pixel_hp.items():
            if pct is None:
                continue
            slots, slot_idx = side_map[key]

            # パス1: slot_index 設定済みのポケモンに割り当て
            matched = False
            for p in slots:
                if p.on_field and p.slot_index == slot_idx:
                    if self._claim_slot(key, p.name):
                        break  # 占有者交代を検知 → 今サイクルの値は前任者のものなのでスキップ
                    old = p.hp_pct_pixel
                    p.hp_pct_pixel = pct
                    # 鮮度スタンプは値が変わった時のみ更新する。
                    # アナライザーは読めないフレームで最後の確定値を返し続けるため
                    # （_apply_stabilizer の raw=None 分岐）、無条件に再スタンプすると
                    # 古い保持値が「常に最新」となり、HPpx物理限界（バー15px未満）で
                    # px が止まった後の数値OCR正読（イダイトウ 7/201）を鮮度比較で
                    # 覆い隠し続ける（実機 07-00-19 で確認）。
                    if old is None or pct != old:
                        p.hp_px_turn = self.turn
                    # HPバーが物理スロットで読めている＝そのポケモンが確実に場にいる証拠。
                    # 名前OCRでの独立再検出頻度が低い個体（実機: 07-00-19のオオニューラ）が
                    # _ON_FIELD_MISS_THRESHOLD で誤って場から降ろされるのを防ぐ。
                    p.last_seen_turn = self.game_turn
                    self._fix_max_hp_from_full_bar(p, pct)
                    if old is None or abs(pct - old) >= 0.05:
                        log.info("[HPpx] %s %s → %.1f%%", key, p.name, pct * 100)
                    matched = True
                    break

            # パス2: 未割り当てが1匹だけなら位置ベース早期割り当て。
            # ただし同サイドの両スロットに読み値があり、もう一方のスロットの主が
            # 不明な場合はどちらのバーか判別できないため保留する
            # （実機で確認: 相手2匹中1匹しか把握していない時に左バーへ誤割当され、
            #   リザードンがガブリアスのバー42%を読み続けた）
            if not matched:
                unassigned = [p for p in slots if p.on_field and p.slot_index is None]
                other_idx = 1 - slot_idx
                other_key = key.rsplit("_", 1)[0] + f"_{other_idx}"
                other_held = any(q.on_field and q.slot_index == other_idx for q in slots)
                unambiguous = other_held or pixel_hp.get(other_key) is None
                if len(unassigned) == 1 and unambiguous:
                    p = unassigned[0]
                    p.slot_index = slot_idx
                    log.info("[スロット早期割] %s → スロット%d (HPpxフォールバック)", p.name, slot_idx)
                    if self._claim_slot(key, p.name):
                        continue  # 占有者交代 → 前任者の値はスキップ（次サイクル以降の新確定値を待つ）
                    old = p.hp_pct_pixel
                    p.hp_pct_pixel = pct
                    if old is None or pct != old:  # 保持値の再読では鮮度を偽装しない（パス1と同様）
                        p.hp_px_turn = self.turn
                    p.last_seen_turn = self.game_turn  # HPバー実測＝場にいる証拠（上のパス1と同様）
                    log.info("[HPpx] %s %s → %.1f%%", key, p.name, pct * 100)

    def _claim_slot(self, key: str, name: str) -> bool:
        """物理スロットの占有者を更新する。占有者が交代した場合 True を返し、
        コールバック（HpBarAnalyzerの安定化状態リセット）を呼ぶ。
        アナライザーの確定値はスロット（画面位置）に紐づくため、交代直後は
        前任ポケモンの値が返り続ける。リセットして新しい確定値を待つ。"""
        prev = self._slot_occupant.get(key)
        if prev == name:
            return False
        self._slot_occupant[key] = name
        if prev is not None and self.slot_reset_cb is not None:
            log.info("[HPpx] %s 占有者交代 %s → %s（安定化リセット）", key, prev, name)
            self.slot_reset_cb(key)
            return True
        return False

    def update_move(self, pokemon_name: str, move_name: str, is_opponent: bool = False) -> None:
        """ポケモンが技を使ったことを記録する（per-pokemon 技リスト更新）。
        is_opponent=True の場合は相手チームのみを検索する（同名ポケモンの誤登録防止）。
        """
        sides = [self._opponent] if is_opponent else [self._player, self._opponent]
        for side in sides:
            for slot in side:
                if slot.name == pokemon_name:
                    if move_name not in slot.moves_used:
                        slot.moves_used.append(move_name)
                        if len(slot.moves_used) > 4:
                            slot.moves_used.pop(0)
                    return

    def move_user_side(self, pokemon_name: str, is_opponent: bool = False,
                       is_player: bool = False) -> str | None:
        """技の使い手がどちらの陣営かを返す（"自分"/"相手"・判定不能はNone）。

        瞬間ログ（timeline.jsonl）の陣営タグ用。同名ミラー（両陣営に同名がいる）
        の場合は、メッセージが使い手名から始まる（is_player＝「相手の」が無い）なら
        自分側とする（2026-12-10・実機で自分の技7件が判定不能になっていた）。
        その手がかりも無ければ場に出ている側を優先し、両方場に出ている・どちらも
        出ていない場合は判定不能として None を返す（誤タグよりタグ無しの方が安全）。
        """
        if is_opponent:
            return "相手"
        p_slots = [s for s in self._player if s.name == pokemon_name]
        o_slots = [s for s in self._opponent if s.name == pokemon_name]
        if p_slots and not o_slots:
            return "自分"
        if o_slots and not p_slots:
            return "相手"
        if p_slots and o_slots:
            if is_player:
                return "自分"
            p_on = any(s.on_field for s in p_slots)
            o_on = any(s.on_field for s in o_slots)
            if p_on != o_on:
                return "自分" if p_on else "相手"
        return None

    def set_not_on_field(self, pokemon_name: str) -> bool:
        """指定ポケモンを場から降ろす（交代・とんぼがえり検出時に呼ぶ）。
        見つかった場合は True を返す。

        「〜は戻っていく」メッセージには陣営を示すプレフィックスが無く（faintの
        「相手の」やswitch_outの「引っこめた」形式のような手がかりが無い）、
        同名ミラー戦では両陣営に一致する場に出ているスロットが存在しうる。
        従来は自分側→相手側の走査順で先に見つかった方を無条件に降ろしていたため、
        実際は相手の交代なのに自分側を誤ベンチ化する（逆も同様）曖昧さがあった。
        一致する「場に出ている」スロットが2つ以上ある場合は判定不能とみなし、
        誤ベンチ化を避けるため何もしない（move_user_side と同じ「誤タグより
        タグ無しの方が安全」の方針）。
        """
        # fuzzy マッチ（OCR誤読でポケモン名が少し違う場合も対応）
        def _match(slot: FieldPokemon) -> bool:
            return slot.name == pokemon_name or slot.name in pokemon_name or pokemon_name in slot.name

        on_field_matches = [slot for side in (self._player, self._opponent)
                            for slot in side if _match(slot) and slot.on_field]
        if len(on_field_matches) == 1:
            on_field_matches[0].on_field = False
            return True
        return False

    # ── メッセージ由来イベント ────────────────────────────────────────────────

    def _find_slot(self, name: str) -> FieldPokemon | None:
        """名前で両チームを検索してスロットを返す（部分一致OK）。"""
        for slot in self._player + self._opponent:
            if self._fuzzy_name_match(slot.name, name):
                return slot
        return None

    def _confirm_faint_on_side(self, slots: list, name: str) -> bool:
        """指定した側のスロットのみを検索してfaintedフラグを立てる。"""
        for slot in slots:
            if self._fuzzy_name_match(slot.name, name):
                if not slot.fainted:
                    slot.fainted = True
                    slot.on_field = False
                    if slot.hp and "/" in slot.hp:
                        slot.hp = f"0/{slot.hp.split('/')[1]}"
                    elif slot.hp and slot.hp.endswith("%"):
                        slot.hp = "0%"
                    log.info(f"[戦況] {slot.name} 気絶確認（メッセージ由来）")
                return True
        return False

    def confirm_player_faint_by_name(self, name: str) -> bool:
        """自分側のポケモン気絶確認（「たおれた」メッセージに「相手の」なし）。"""
        return self._confirm_faint_on_side(self._player, name)

    def confirm_opponent_faint_by_name(self, name: str) -> bool:
        """相手側のポケモン気絶確認（「相手の〇〇はたおれた」メッセージ）。"""
        return self._confirm_faint_on_side(self._opponent, name)

    def accumulate_player_name(self, name: str,
                               opponent_candidates: list[str] | None = None) -> None:
        """定期OCRで検出されたプレイヤーポケモン名を蓄積する（イベント以外の補完用）。
        相手側に同名ポケモンがいる場合はスキップ（y座標誤分類対策）。
        opponent_candidates: 同一フレームで相手エリアに見えている名前（渡されると
        その名前は相手側の誤分類とみなしてスキップする）。
        未登録なら新規スロットを作成して on_field=True にする。
        ダブルバトル上限（場2匹）を超える場合は新規追加しない。
        """
        # 相手を見るパネル等では相手ポケモン名が画面中央（y>500=自分エリア扱い）に
        # 表示され、自分側に誤蓄積される（実機でユキメノコ・ロトムが自分側に混入）。
        # 相手ロスターとの照合は前方一致（OCR末尾欠け）も含めて行う
        already_in_opponent = any(
            s.name == name
            or (min(len(s.name), len(name)) >= self._ABSORB_MIN_LEN
                and (s.name.startswith(name) or name.startswith(s.name)))
            for s in self._opponent)
        if already_in_opponent:
            return
        if opponent_candidates and name in opponent_candidates:
            return  # 同一フレームで相手エリアにも見えている → 相手側の誤分類
        on_field_count = sum(1 for s in self._player if s.on_field and not s.fainted)
        already_in_player = any(s.name == name for s in self._player)
        if already_in_player:
            for s in self._player:
                if s.name == name:
                    # 目撃カウント: eviction判定（目撃最少=幽霊疑い）が本物を誤爆しないよう、
                    # 定期OCRで見えている本物のスロットには目撃回数を積む
                    s.confidence += 1
                    if not s.fainted and not s.on_field and on_field_count < 2:
                        s.on_field = True
                        s.last_seen_turn = self.game_turn
                        log.info(f"[戦況] {s.name} 定期OCR検出 → 場に追加")
            return
        if on_field_count >= 2:
            return  # ダブルバトル上限: 新規追加しない
        # 定期OCRは相手繰り出しメッセージ等の誤分類が混入しうる低信頼経路
        # （eviction禁止＋新規登録ヒステリシス）
        slot = self._get_or_create(self._player, name, low_trust=True)
        if slot and not slot.fainted:
            slot.on_field = True
            slot.last_seen_turn = self.game_turn
            log.info(f"[戦況] {slot.name} 定期OCR検出 → 新規登録して場に追加")

    def mark_on_field_by_name(self, name: str) -> bool:
        """メッセージ由来の繰り出し確認: プレイヤースロットを検索してon_field=Trueにする。
        相手に同名ポケモンがいる場合でも正しく自分側に登録するため、プレイヤー側のみ検索する。
        スロット未登録なら新規作成する。
        """
        slot = None
        for s in self._player:
            if self._fuzzy_name_match(s.name, name):
                slot = s
                break
        if slot is None:
            slot = self._get_or_create(self._player, name)
        if slot and not slot.fainted:
            slot.on_field = True
            slot.last_seen_turn = self.game_turn
            log.info(f"[戦況] {slot.name} 繰り出し確認（メッセージ由来）")
            return True
        if slot is None:
            # 実機でフラエッテがこの経路で無言のまま登録失敗していた（幽霊が場を占有）
            log.warning(f"[戦況] 自分スロットが満杯のため {name} を登録できません")
        return False

    def register_opponent_on_field(self, name: str) -> bool:
        """相手の繰り出し確認: スロット未登録なら新規登録してon_fieldにする。"""
        slot = self._get_or_create(self._opponent, name)
        if slot is None:
            log.warning(f"[戦況] 相手スロットが満杯のため {name} を登録できません")
            return False
        if not slot.fainted:
            slot.on_field = True
            slot.confidence += 1
            slot.last_seen_turn = self.game_turn
            log.info(f"[戦況] 相手 {slot.name} 繰り出し確認（メッセージ由来）")
        return True

    def register_opponent_fainted(self, name: str) -> bool:
        """気絶メッセージ由来の遅延登録: 未登録の相手が「たおれた」場合に登録して気絶確定する。
        繰り出しメッセージの取りこぼし（battle_startリセットで消滅・OCR末尾見切れ等）で
        ロスターにいないまま倒れた相手の救済（実機: ロトム・ガブリアスの気絶が無言消滅）。
        """
        slot = self._get_or_create(self._opponent, name)
        if slot is None:
            log.warning(f"[戦況] 相手スロットが満杯のため {name} の気絶登録に失敗")
            return False
        slot.fainted = True
        slot.on_field = False
        log.info(f"[戦況] 相手 {slot.name} 気絶確認（メッセージ由来・遅延登録）")
        return True

    def mark_bench_by_name(self, name: str, side: str = "both") -> bool:
        """メッセージ由来の引っ込め確認: 名前でスロットを検索してon_field=Falseにする。
        side="player"/"opponent" で検索範囲を限定する。同名ミラー戦では両側検索だと
        相手の引っ込めメッセージが自分側スロットを誤ベンチ化する（実機で確認）。
        """
        pools = {"player": self._player, "opponent": self._opponent}
        slots = pools.get(side) if side in pools else (self._player + self._opponent)
        for slot in slots:
            if self._fuzzy_name_match(slot.name, name):
                slot.on_field = False
                log.info(f"[戦況] {slot.name} 引っ込め確認（メッセージ由来）")
                return True
        return False

    # ── コンテキスト生成 ─────────────────────────────────────────────────────

    def _format_pokemon(self, p: FieldPokemon) -> str:
        """場にいるポケモンの詳細フォーマット（HP・状態異常・使用技を含む）。

        HP表示は「より新しく更新された方」を採用する:
        OCR数値HP（62/135等・正確）が同ターン以降に取れていればそれを優先し、
        古い場合のみHPpx（ピクセル解析・近似値）を表示する。
        従来のHPpx無条件優先は、アニメーション中に更新が止まった古いpx値が
        正確な数値HPを隠す問題があった（実機で確認）。
        """
        s = p.name
        if p.status:
            s += f"({p.status})"
        px_is_fresher = (p.hp_pct_pixel is not None
                         and (p.hp is None or p.hp_px_turn > p.hp_turn))
        if px_is_fresher:
            pct_px = p.hp_pct_pixel * 100
            s += f" HP:{pct_px:.0f}%(px)"
            if pct_px <= 25:
                s += "★ピンチ"
        elif p.hp:
            # HPpx未取得時はOCRで補強
            s += f" HP:{p.hp}"
            m = self._HP_RE.match(p.hp)
            if m and int(m.group(2)) > 0:
                pct = int(m.group(1)) / int(m.group(2)) * 100
                # 2026-12-13: 実数（77/172）のままだとLLMが割合を読み違え、HP45%を
                # 「瀕死」と誇張した（16-56-13の4分19秒）。割合を添えて渡す
                s += f"({pct:.0f}%)"
                if pct <= 25:
                    s += "★ピンチ"
            elif p.hp.endswith("%"):
                try:
                    if int(p.hp[:-1]) <= 25:
                        s += "★ピンチ"
                except ValueError:
                    pass
        if p.moves_used:
            s += f" 技=[{', '.join(p.moves_used[-4:])}]"
        return s

    def _format_bench(self, p: FieldPokemon) -> str:
        """控えポケモンの簡略フォーマット。"""
        if p.fainted:
            return f"{p.name}(ひんし)"
        s = p.name
        if p.status:
            s += f"({p.status})"
        return s

    def _display_hp_pct(self, p: FieldPokemon) -> tuple[int | None, str | None]:
        """パネル表示用のHP（％整数と表示テキスト）を返す。

        鮮度比較（数値HPとHPpxの新しい方を採用）は ``_format_pokemon`` と同一。
        """
        px_is_fresher = (p.hp_pct_pixel is not None
                         and (p.hp is None or p.hp_px_turn > p.hp_turn))
        if px_is_fresher:
            pct = round(p.hp_pct_pixel * 100)
            return pct, f"{pct}%"
        if p.hp:
            m = self._HP_RE.match(p.hp)
            if m and int(m.group(2)) > 0:
                return round(int(m.group(1)) / int(m.group(2)) * 100), p.hp
            if p.hp.endswith("%"):
                try:
                    return int(p.hp[:-1]), p.hp
                except ValueError:
                    pass
        return None, None

    def record_turn_snapshot(self) -> None:
        """ターン開始時点の場の状態を turn_history に記録する（Bedrockへの
        turn_history送信用）。MAX_TURN_HISTORY 件を超えたら古い方から捨てる。
        """
        def side(slots: list[FieldPokemon]) -> str:
            on_field = [q for q in slots if q.on_field and not q.fainted]
            parts = []
            for p in on_field:
                pct, _ = self._display_hp_pct(p)
                parts.append(f"{p.name}{pct}%" if pct is not None else p.name)
            return "/".join(parts) if parts else "不明"

        snapshot = f"T{self.game_turn}: 自分={side(self._player)} / 相手={side(self._opponent)}"
        self._turn_history.append(snapshot)
        if len(self._turn_history) > self.MAX_TURN_HISTORY:
            self._turn_history.pop(0)

    def to_panel_state(self) -> dict:
        """実況動画の戦況パネル（v2b）用スナップショットを返す。

        場のポケモン（スロット順・最大2匹/側）の名前・HP・状態異常と、
        ターン数・残り頭数。レンダーモードで states.jsonl に記録され、
        パス2がASS描画で右サイドパネルに時刻同期表示する。
        """
        def side(slots: list[FieldPokemon]) -> list[dict]:
            on_field = [q for q in slots if q.on_field and not q.fainted]
            on_field.sort(key=lambda q: q.slot_index if q.slot_index is not None else 9)
            out = []
            for p in on_field[:self.MAX_ON_FIELD]:
                pct, text = self._display_hp_pct(p)
                out.append({"name": p.name, "hp_pct": pct,
                            "hp_text": text, "status": p.status})
            return out

        known_p = len([p for p in self._player if not p.fainted])
        known_o = len([p for p in self._opponent if not p.fainted])
        return {
            "turn": self.game_turn,
            "player": side(self._player),
            "opponent": side(self._opponent),
            "alive_player": self._player_alive_count or known_p,
            "alive_opponent": self._opponent_alive_count or known_o,
        }

    def fainted_names(self) -> tuple[set[str], set[str]]:
        """現在気絶しているポケモン名の集合を (自分側, 相手側) で返す。
        `update()` 呼び出し前後で比較して新規気絶の陣営を判定する用途
        （改善ロードマップ③・表情連動: 自分が倒れたら哀しい／相手を倒したら
        嬉しい、の判定に使う）。
        """
        return (
            {s.name for s in self._player if s.fainted},
            {s.name for s in self._opponent if s.fainted},
        )

    @staticmethod
    def diff_fainted_side(
        prev: tuple[set[str], set[str]], curr: tuple[set[str], set[str]]
    ) -> str | None:
        """fainted_names() の前後スナップショットから新規に気絶した陣営を返す。
        「自分」/「相手」どちらかのみに新規気絶があれば "player"/"opponent"。
        両陣営同時（同時ダウン等）や新規気絶が無い場合は判定不能として None
        （誤タグよりタグ無しの方が安全という方針）。
        """
        new_player = curr[0] - prev[0]
        new_opponent = curr[1] - prev[1]
        if new_player and not new_opponent:
            return "player"
        if new_opponent and not new_player:
            return "opponent"
        return None

    def to_context(self) -> dict:
        """Bedrock に渡す戦況サマリーを返す。"""
        on_field_p = [p for p in self._player   if p.on_field and not p.fainted]
        on_field_o = [p for p in self._opponent if p.on_field and not p.fainted]
        bench_p    = [p for p in self._player   if not p.on_field]
        bench_o    = [p for p in self._opponent if not p.on_field]

        player_field_str  = " / ".join(self._format_pokemon(p) for p in on_field_p)  or "情報収集中"
        opponent_field_str = " / ".join(self._format_pokemon(p) for p in on_field_o) or "情報収集中"
        player_bench_str  = " / ".join(self._format_bench(p) for p in bench_p)       or "なし"
        opponent_bench_str = " / ".join(self._format_bench(p) for p in bench_o)      or "なし"

        # ボール数から未把握の控えポケモンを「不明×N」で補完
        # 把握済み生存数 = fainted でないポケモン数
        known_p_alive = len([p for p in self._player   if not p.fainted])
        known_o_alive = len([p for p in self._opponent if not p.fainted])
        if self._player_alive_count and self._player_alive_count > known_p_alive:
            unk = self._player_alive_count - known_p_alive
            suffix = f"不明×{unk}"
            player_bench_str = suffix if player_bench_str == "なし" else f"{player_bench_str} / {suffix}"
        if self._opponent_alive_count and self._opponent_alive_count > known_o_alive:
            unk = self._opponent_alive_count - known_o_alive
            suffix = f"不明×{unk}"
            opponent_bench_str = suffix if opponent_bench_str == "なし" else f"{opponent_bench_str} / {suffix}"

        # RAG 用: 蓄積済み全ポケモン名リスト（信頼度順）
        player_names   = [p.name for p in sorted(self._player,   key=lambda p: -p.confidence)]
        opponent_names = [p.name for p in sorted(self._opponent, key=lambda p: -p.confidence)]

        # 特性由来の天候（あめふらし等）は技（あまごい等）と違って5ターンで切れず、
        # そのポケモンが場を離れるまで継続する（2026-08-16）。近似実装として
        # 固定ターン切れは適用せず、発生が記録されている限り継続扱いにする
        # （weather_turns_leftはcondition_hintで技由来の場合のみ表示するため
        # ここでは使わない）。
        if self._weather_is_ability:
            weather_left = 1 if self._weather_start_turn is not None else 0
        else:
            weather_left = self._turns_left(self._weather_start_turn, self._WEATHER_DURATION)
        # 残りターン数はフィルタ判定にしか使わず辞書に残していなかった実装漏れを修正
        # （2026-08-07・トリックルーム/おいかぜ/天候と違って壁だけ「あと○ターン」が
        # 表示されないバグ。renders/07-03-23-34-29_condition_checkの実機ログで確認）。
        screens = {
            side: (name, left) for side, (name, start) in self._screens.items()
            if (left := self._turns_left(start, self._SCREEN_DURATION)) > 0
        }
        trick_room_left = self._turns_left(self._trick_room_start_turn, self._TRICK_ROOM_DURATION)
        tailwind = {
            side: left for side, start in self._tailwind_start_turn.items()
            if (left := self._turns_left(start, self._TAILWIND_DURATION)) > 0
        }

        ctx = {
            "turn":             self.game_turn,
            "player_field":     player_field_str,
            "player_bench":     player_bench_str,
            "opponent_field":   opponent_field_str,
            "opponent_bench":   opponent_bench_str,
            "event_log":        " | ".join(self._event_log[-5:]),
            "turn_history":     " | ".join(self._turn_history) or "なし",
            # server.py 互換フィールド（player_pokemon / opponent_pokemon）
            "player_pokemon":   f"場: {player_field_str} / 控え: {player_bench_str}",
            "opponent_pokemon": f"場: {opponent_field_str} / 控え: {opponent_bench_str}",
            "player_names":     player_names,    # RAG 用
            "opponent_names":   opponent_names,  # RAG 用
        }
        if weather_left > 0:
            ctx["weather"] = self._weather
            if self._weather_is_ability:
                ctx["weather_is_ability"] = True
            else:
                ctx["weather_turns_left"] = weather_left
        if screens:
            ctx["screens"] = screens
        if trick_room_left > 0:
            ctx["trick_room_turns_left"] = trick_room_left
        if tailwind:
            ctx["tailwind"] = tailwind
        if self._field and self._turns_left(self._field_start_turn, self._FIELD_MAX_DURATION) > 0:
            ctx["field"] = self._field
        return ctx


# ─── OCR デバッグ画像保存 ────────────────────────────────────────────────────

_HP_RE_DEBUG = re.compile(r'\d{1,3}/\d{1,3}')

def _save_ocr_debug_image(frame: np.ndarray | None, ocr_results: list[dict], turn: int) -> None:
    """
    OCR 結果を frame 上に描画して debug/ に保存する。
    色分け:
      緑  = 自分側ポケモン名候補（y >= _PLAYER_Y_THRESHOLD）
      赤  = 相手側ポケモン名候補（y < _PLAYER_Y_THRESHOLD）
      青  = HP 値
      灰  = フィルター済み / 低信頼度
    """
    if frame is None:
        return
    img = frame.copy()
    for r in ocr_results:
        bbox = r.get("bbox")
        if not bbox:
            continue
        text = r["text"].strip()
        conf = r["confidence"]
        pts = np.array(bbox, dtype=np.int32)
        center_y = (bbox[0][1] + bbox[2][1]) / 2

        # 色決定
        if conf < 0.4:
            color = (120, 120, 120)   # 灰: 低信頼度
        elif center_y > _COMMAND_Y_MIN:
            color = (0, 165, 255)     # 橙: コマンドメニュー除外エリア
        elif _HP_RE_DEBUG.search(text):
            color = (255, 100, 0)     # 青: HP 値
        elif (text.startswith("Lv") or re.match(r'^[\d\s/]+$', text)
              or text in _UI_WORDS or text in _BATTLE_RESULT_WORDS
              or text in _MOVE_ABILITY_WORDS or text in _UI_OVERLAY_WORDS
              or any(kw in text for kw in _BATTLE_RESULT_WORDS)
              or (re.match(r'^[A-Za-z0-9\s]+$', text) and len(text) < 4)
              or text.endswith("の") or text.endswith("」") or text.endswith("!")):
            color = (120, 120, 120)   # 灰: フィルター済み
        elif center_y < _PLAYER_Y_THRESHOLD:
            color = (0, 60, 220)      # 赤: 相手側
        else:
            color = (0, 180, 0)       # 緑: 自分側

        cv2.polylines(img, [pts], isClosed=True, color=color, thickness=2)
        label = f"{text} ({conf:.0%})"
        cv2.putText(img, label, (pts[0][0], pts[0][1] - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    # 分割ライン（相手/自分）
    cv2.line(img, (0, _PLAYER_Y_THRESHOLD), (img.shape[1], _PLAYER_Y_THRESHOLD),
             (0, 255, 255), 1)
    cv2.putText(img, f"y={_PLAYER_Y_THRESHOLD} opponent/player split",
                (10, _PLAYER_Y_THRESHOLD - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    # コマンドメニュー除外ライン
    cv2.line(img, (0, _COMMAND_Y_MIN), (img.shape[1], _COMMAND_Y_MIN),
             (0, 165, 255), 1)
    cv2.putText(img, f"y={_COMMAND_Y_MIN} command menu (excluded)",
                (10, _COMMAND_Y_MIN - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)

    debug_dir = Path("debug")
    debug_dir.mkdir(exist_ok=True)
    cv2.imwrite(str(debug_dir / f"ocr_turn_{turn:03d}.png"), img)
    log.info(f"OCRデバッグ画像を保存: debug/ocr_turn_{turn:03d}.png")


# ─── 実況文クリーンアップ ────────────────────────────────────────────────────

# 絵文字ブロック（U+1F300-1FAFF）はMeiryoにグリフが無く字幕が豆腐（□）化する
# 既知バグ（video-commentary SKILL.md参照）。♪♡等（U+2600-27BF）は問題ないので対象外。
# パス1検証で25本中83件と頻発が判明したため、手動除去（レビュー後にregexを都度適用）
# ではなく生成時点で自動除去する（2026-08-12）。
_EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF]")


def _clean_commentary(text: str) -> str:
    """
    Bedrock/Phi-3 mini が出力するゴミ（プロンプトの漏れ・追跡質問など）を除去する。
    - "---" / "```"（コードフェンス） / "【" 以降を切り捨て
    - HTMLタグ（</span>等）を除去
    - "指示" / "質問" / "注:" を含む行以降を切り捨て
    - 各行頭の "- " "・ " を除去
    - 鉤括弧「」を除去
    - 最初の 2 文だけ残す（。！？で区切る）
    - 絵文字ブロック（U+1F300-1FAFF）を除去（字幕豆腐化バグ対策）
    """
    # "---" 以降を除去
    text = text.split("---")[0]

    # "```"（Markdownコードフェンス）以降を除去。パス1検証で発見（2026-08-12）:
    # Phi-3が「```python # 処理例: move_used[...] ```」のような生コード片を
    # 出力してそのままVOICEVOXが読み上げる形になっていた
    text = text.split("```")[0]

    # 先頭の「【...】」ラベルを除去（例: 「【バトル開始！】テキスト」→「テキスト」）
    text = re.sub(r'^(【[^】]*】\s*)+', '', text)
    # 中間に残った「【」以降を除去（Phi-3 の「【画面分析】...」が漏れてくる場合）
    text = text.split("【")[0]

    # HTMLタグ（</span> </td> </tr> </table> </br> 等）を除去。上記と同じ実例で
    # 「</span>」も一緒に混入していた（コードフェンス除去では拾えない別経路の漏れ）
    text = re.sub(r"<[^>]*>", "", text)

    # "指示" "質問" "注:" を含む行以降を除去
    lines = text.splitlines()
    cleaned_lines = []
    for line in lines:
        if any(kw in line for kw in ["指示", "質問", "注:"]):
            break
        cleaned_lines.append(line)
    text = "\n".join(cleaned_lines).strip()

    # 各行頭の "- " "・ " を除去してから結合
    text = " ".join(
        re.sub(r"^[-・]\s*", "", line).strip()
        for line in text.splitlines()
        if line.strip()
    )

    # 鉤括弧を除去
    text = text.replace("「", "").replace("」", "")

    # 最初の 2 文だけ残す（。！？で区切る）
    sentences = re.split(r"(?<=[。！？])", text)
    text = "".join(sentences[:2]).strip()

    # 絵文字ブロック（U+1F300-1FAFF）を除去（字幕豆腐化バグ対策）
    stripped = _EMOJI_RE.sub("", text)
    if stripped != text:
        log.info(f"[実況クリーンアップ] 絵文字を除去: 「{text}」→「{stripped}」")
        text = stripped

    return text


def _detect_battle_result(text: str) -> str | None:
    """OCRテキストから勝敗を判定する（battle_end画面の「勝負に勝った/負けた」）。

    OCRの分割・スペース混入（「勝負に 勝った!」等）を吸収するため
    スペース除去後に部分一致で判定する。判定不能（降参・通信エラー等）は None。

    ⚠️ 実際の`_ocr_results_to_text`は検出テキスト断片を" / "（スラッシュ）区切りで
    結合する（例:「bennyとの / 勝負に / 勝った!」）ため、スペースだけでなく
    スラッシュも除去しないと「勝負に」と「勝った!」が別断片になった瞬間に
    判定できなくなる（実機07-03-23-34-29で確認: battle_result恒久未検出の真因）。
    """
    joined = text.replace(" ", "").replace("/", "")
    if "勝負に勝" in joined:
        return "勝ち"
    if "勝負に負" in joined:
        return "負け"
    return None


def _is_surrender_text(text: str) -> bool:
    """OCRテキストが「降参が選ばれました」（降参による決着）かを判定する。

    _detect_battle_resultと同じくスペース・スラッシュ除去後に部分一致で判定する
    （「降参が / 選ばれました」のような断片化を吸収）。
    """
    joined = text.replace(" ", "").replace("/", "")
    return "降参が選ばれ" in joined


# 「(相手名)との勝負に勝った/負けた」から相手トレーナー名を抜き出す
# （2026-08-14・WIN/LOSE画面の左右判定用に新設。詳細は_detect_result_from_win_lose_ocr参照）
_OPPONENT_TRAINER_NAME_RE = re.compile(r"(.{1,20}?)との勝負に(?:勝|負)")


def _extract_opponent_trainer_name(text: str) -> str | None:
    """OCRテキストから「〜との勝負に勝った/負けた」の相手トレーナー名を抽出する。

    _detect_battle_resultと同じくスペース・スラッシュ除去後に判定する
    （OCR断片化でトレーナー名と「との」が別トークンに割れる場合は拾えないが、
    拾えない場合はWIN/LOSE画面の左右判定にフォールバックできないだけで、
    従来通りタイムアウトで未検出のまま発行される＝安全側）。
    """
    joined = text.replace(" ", "").replace("/", "")
    m = _OPPONENT_TRAINER_NAME_RE.search(joined)
    return m.group(1) if m else None


def _check_end_screen_ocr(texts: list[str]) -> tuple[bool, str | None, str | None]:
    """終了画面連続確認中に蓄積した複数フレーム分のOCRテキストから、
    誤発火防止のキーワード一致可否・勝敗判定・相手トレーナー名抽出を行う。

    「勝負に勝った/負けた」はフェードイン等で1フレーム目には出揃わないことがあるため、
    確認フレーム全部のテキストを結合してから判定する（1フレームだけに頼ると取りこぼす）。

    戻り値: (キーワード一致可否, 勝敗判定結果, 抽出できた相手トレーナー名)
    """
    joined = "".join(texts)
    if not any(kw in joined for kw in _END_SCREEN_OCR_KEYWORDS):
        return False, None, None
    return True, _detect_battle_result(joined), _extract_opponent_trainer_name(joined)


def _detect_result_from_win_lose_ocr(
    ocr_results: list[dict], opponent_trainer_name: str | None,
) -> str | None:
    """降参終了の勝敗確定に使うWIN/LOSEロゴ画面の判定（2026-08-12実機フレーム確認で追加）。

    「降参が選ばれました」画面には勝敗を示すテキストが無いが、その後に自分・相手が
    左右に並んだ「WIN」「LOSE」ロゴ画面が表示される。

    ⚠️2026-08-12時点では「自分は常に画面右半分」という前提で実装していたが、実機2本
    （どちらも右=自分）だけを根拠にした早計な一般化だった。2026-08-14に
    `2026-06-06_17-12-07`の実機フレームで自分が左側・相手が右側のケースを確認し、
    この前提が誤りだったと判明（左右は試合ごとに変わりうる）。

    そのため、既知の相手トレーナー名（`_extract_opponent_trainer_name`で「〜との
    勝負に」から事前に抽出したもの）が画面内のどちらの陣営名テキストに近いかで
    判定する方式に変更した。相手名が未取得、または画面内に見つからない場合は
    判定不能としてNoneを返す（誤タグより無タグの方が安全という既存方針を踏襲。
    呼び出し側はタイムアウトで未検出のまま発行にフォールバックする）。
    """
    if not opponent_trainer_name:
        return None

    win_cx = lose_cx = None
    for r in ocr_results:
        text = (r.get("text") or "").upper()
        bbox = r.get("bbox")
        if not bbox:
            continue
        cx = sum(pt[0] for pt in bbox) / len(bbox)
        if "WIN" in text and win_cx is None:
            win_cx = cx
        elif "LOSE" in text and lose_cx is None:
            lose_cx = cx
    if win_cx is None and lose_cx is None:
        return None

    opponent_cx = None
    for r in ocr_results:
        text = r.get("text") or ""
        bbox = r.get("bbox")
        if bbox and opponent_trainer_name in text:
            opponent_cx = sum(pt[0] for pt in bbox) / len(bbox)
            break
    if opponent_cx is None:
        return None

    # 相手トレーナー名のx座標がWIN/LOSEどちらに近いかで、相手側の勝敗→自分側の
    # 勝敗を導く（相手名がWIN側に近い＝相手の勝ち＝自分の負け、の逆も同様）
    if win_cx is not None and (lose_cx is None or abs(opponent_cx - win_cx) < abs(opponent_cx - lose_cx)):
        return "負け"
    if lose_cx is not None:
        return "勝ち"
    return None


# ─── AIグリッチ差し替え（Bedrock保留・困惑応答対策） ─────────────────────────

# Bedrockがデータ矛盾等で実況を保留・困惑する応答（「データが矛盾していて
# 実況できません」等）を返した場合の検出キーワード。先頭グループから順に照合し、
# 最初にマッチしたグループの原因文言を定型文に差し込む。
# 言い回しの変化に応じてキーワードは今後拡張していく前提。
_GLITCH_CAUSE_KEYWORDS: list[tuple[tuple[str, ...], str]] = [
    (("矛盾", "ちぐはぐ"), "データがちぐはぐさん"),
    (("見えにく", "読み取れ"), "画面がチカチカしてた"),
    (("確定できて", "お待ち"), "情報がまだ揃ってない"),
    (("モヤモヤ", "教えてほし", "教えてもらえ", "実況できな"), "ナゾのノイズ"),
    (("了解しました", "了解いたしました", "担当させていただきます", "性格・口調の確認",
      "実況時の重要ルール", "スタンバイ完了", "実況AIとして"),
     "指示書を読みすぎちゃった"),
]

# くれぴ口調の「AIグリッチ」定型文（{cause}に原因文言が入る）。
# テンプレートはランダム選択、原因はキーワードマッチで決定する
# （原因までランダムにすると実態と合わない文になるため）。
# ⚠️絵文字（U+1F300以降）はMeiryoに無く字幕が豆腐化するので使わないこと（♪♡は可）。
_GLITCH_TEMPLATES = [
    "あれれ？{cause}で、くれぴの目がちょっとバグっちゃったかも…！次いくよ次〜♪",
    "ちょっと待って、{cause}でデータがぐるぐるしてる…！ま、いっか♪試合に戻ろ〜！",
    "エラー発生〜！原因は{cause}だって♪ くれぴだってたまには混乱するもん！",
]

# 2026-08-14: persona="neutral"用（花圓くれぴの名乗りを含まない中立版）
_GLITCH_TEMPLATES_NEUTRAL = [
    "あれ、{cause}で映像が少し乱れたようです。すぐに戻りますので少々お待ちください。",
    "{cause}のため一瞬データが乱れました。試合の続きに戻ります。",
    "只今{cause}が発生しました。すぐに実況を再開します。",
]


def _detect_glitch_cause(text: str) -> str | None:
    """保留・困惑応答なら差し込む原因文言を、通常の実況文なら None を返す。"""
    for keywords, cause in _GLITCH_CAUSE_KEYWORDS:
        if any(kw in text for kw in keywords):
            return cause
    return None


def _replace_glitch_commentary(text: str, persona: str = "kurepi") -> str:
    """Bedrockの保留・困惑応答をキャラ口調の「AIグリッチ」定型文に差し替える。

    通常の実況文はそのまま返す。差し替えはVOICEVOX合成前に呼ぶこと
    （合成後に字幕テキストだけ差し替えると音声と不一致になるため）。

    persona: "kurepi"（デフォルト）/"neutral"（2026-08-14・3Dモデル一時差し替え
    検証用。くれぴの名乗りを含まないテンプレートを使う）。
    """
    cause = _detect_glitch_cause(text)
    if cause is None:
        return text
    templates = _GLITCH_TEMPLATES if persona == "kurepi" else _GLITCH_TEMPLATES_NEUTRAL
    replaced = random.choice(templates).format(cause=cause)
    log.info("[AIグリッチ] 保留・困惑応答を検出→定型文に差し替え: 「%s」→「%s」",
             text, replaced)
    return replaced


# ─── バトル開始前の「ゆけっ！」キャッシュ用 ──────────────────────────────────

# 「ゆけっ！」の後ろを最大何トークン見るか（二つ名は1〜2トークン＋種族名1トークン）
_YUKE_LOOKAHEAD_TOKENS = 3
_SENTENCE_END_CHARS = "！!」"


def _extract_yuke_candidates(texts: list[str]) -> list[list[str]]:
    """バトル開始前のOCRトークン列から「ゆけっ！ (二つ名/フレーバー) 種族名！」を探し、
    「ゆけ」1回ごとに、後ろに続く名前候補トークンのリストを返す（並びは画面の順）。

    呼び出し側は各リストを前から分類し、最初にポケモンと判定できたものを採用する
    （二つ名やフレーバー句はポケモン名として分類されないので読み飛ばされる）。
    後ろから見ないのは、OCRが種族名の「！」を読み落としたときに、続く別メッセージの
    単語（例:「ガブリアスの」）を拾わないようにするため。
    旧実装（2026-11-26まで）は「(\\S+の\\s+)?」で「の」終わりのフレーバー句しか読み飛ばせず、
    「の」で終わらない二つ名（例:「きねんびをすごした」）だと二つ名自体を候補にして
    分類に失敗し、自分の先発ポケモンを事前キャッシュできていなかった。

    文末記号（！ ! 」）で終わるトークンまでで打ち切るので、同じフレームの別メッセージの
    単語は拾わない。

    ダブルバトルの「ゆけっ！ (二つ名) ゴリランダー！ オオニューラ！」（2匹目は改行して
    続く）の2匹目も別グループとして返す（2026-12-10・実機7本すべてで2匹目を取りこぼし、
    同名ミラー戦では自分の2匹目が試合中ずっと登録されなかった）。別メッセージの単語
    （「ガブリアスの ドラゴンクロー！」）を拾わないよう、2匹目は「名前！」か
    「(「の」で終わらない二つ名) 名前！」の形のときだけ採用する。
    """
    words = " ".join(texts).split()
    groups: list[list[str]] = []
    for i, w in enumerate(words):
        if "ゆけ" not in w:
            continue
        cands: list[str] = []
        end = None
        for j in range(i + 1, min(i + 1 + _YUKE_LOOKAHEAD_TOKENS, len(words))):
            nxt = words[j]
            if "ゆけ" in nxt:
                break
            clean = nxt.rstrip(_SENTENCE_END_CHARS + "、")
            if len(clean) >= 2:
                cands.append(clean)
            if nxt[-1] in _SENTENCE_END_CHARS:
                end = j
                break
        if cands:
            groups.append(cands)
        if end is None:
            continue
        second = words[end + 1:end + 3]
        if not second or "ゆけ" in second[0]:
            continue  # 次の「ゆけ」は自分のグループとして上で扱う
        if second[0][-1] in _SENTENCE_END_CHARS:
            second = second[:1]
        elif (len(second) == 2 and "ゆけ" not in second[1]
                and second[1][-1] in _SENTENCE_END_CHARS
                and not second[0].endswith("の")):
            pass
        else:
            continue
        cands2 = [c for c in (t.rstrip(_SENTENCE_END_CHARS + "、") for t in second) if len(c) >= 2]
        if cands2:
            groups.append(cands2)
    return groups


# ─── Bedrock Vision 呼び出し（EC2 API 経由・オプション） ─────────────────────

def _build_bedrock_context(
    game_state: dict,
    event_type: str,
    battle_context: dict | None,
    classifier,
    move_log: list[str] | None,
    persona: str = "kurepi",
) -> dict:
    """Bedrock に送る context 辞書を組み立てる（画像に依存しない部分）。

    ``_call_bedrock_vision``（ライブ・画像あり）と ``_call_bedrock_text``
    （動画モードの後付け生成・画像なし）で共通利用する。

    persona: "kurepi"（デフォルト・花圓くれぴ）/"neutral"（3Dモデル一時差し替え
    検証用・2026-08-14）。server.py側は`context.get("persona", "kurepi")`で読む。
    """
    # server.py の /api/vision は context.event_type でバリデーションする
    status_parts = (game_state.get("status", "") or "").split(" / 相手: ")
    status_player   = status_parts[0] if status_parts[0] != "なし" else "なし"
    status_opponent = status_parts[1] if len(status_parts) > 1 else "なし"

    balls = game_state.get("balls_remaining", [])
    hp_values = game_state.get("hp_values", [])
    names_player   = game_state.get("name_candidates_player", [])
    names_opponent = game_state.get("name_candidates_opponent", [])

    # RAG: 蓄積済みポケモン名（battle_context）を優先、なければ現フレームの候補を使用
    # battle_context には複数ターン分の蓄積があり現フレームより信頼度が高い
    rag_names: list[str] = []
    if battle_context:
        rag_names += battle_context.get("player_names", [])
        rag_names += battle_context.get("opponent_names", [])
    if not rag_names:
        rag_names = names_player + names_opponent  # フォールバック

    rag_info: list[str] = []
    if classifier:
        seen: set[str] = set()
        for name in rag_names:
            if name in seen:
                continue
            seen.add(name)
            info = classifier.get_pokemon_info(name)
            if info:
                abilities_str = " / ".join(info["abilities"]) if info["abilities"] else "不明"
                # 代表技は渡さない（Bedrockが「使った技」として創作するのを防ぐため）
                rag_info.append(
                    f"{info['name_ja']}: タイプ={info['type']} / 特性={abilities_str}"
                )

    return {
        "status_player":            status_player,
        "status_opponent":          status_opponent,
        "balls_remaining_player":   balls[0] if len(balls) > 0 else "?",
        "balls_remaining_opponent": balls[1] if len(balls) > 1 else "?",
        "event_type":               event_type,
        "ocr_text":                 game_state.get("ocr_text", ""),
        "hp_values":                " / ".join(hp_values) if hp_values else "不明",
        "name_candidates_player":   " / ".join(names_player)   if names_player   else "不明",
        "name_candidates_opponent": " / ".join(names_opponent) if names_opponent else "不明",
        "rag_pokemon_info":         rag_info,
        "detected_moves":           " / ".join(move_log) if move_log else "なし",
        "faint_context":            game_state.get("faint_context", ""),  # 直前のfaint情報（統合時のみ）
        "faint_repeat_hint":        game_state.get("faint_repeat_hint", ""),  # 報告済み気絶の蒸し返し防止（後付けのみ・2026-11-26までcontextに入っておらずserver.pyに届いていなかった）
        "faint_focus":              game_state.get("faint_focus", ""),  # 気絶の対象（ボール数推定確定＝合成faint／2026-08-28〜fainted_names()のdiff確定＝通常faintの両方で使う）
        "battle_result":            game_state.get("battle_result", ""),  # 勝敗（battle_endのみ・"勝ち"/"負け"）
        "battle_surrendered":       bool(game_state.get("battle_surrendered", False)),  # 降参による決着（battle_endのみ）
        "move_focus":               game_state.get("move_focus", ""),  # 実況対象の1技（move_singleのみ）
        "switch_focus":             game_state.get("switch_focus", ""),  # 実際に繰り出されたポケモン（switch/move_used・後付けのみ）
        "no_new_switch_hint":       game_state.get("no_new_switch_hint", ""),  # 交代の蒸し返し防止（switch_focusで触れられていない陣営向け・switch/move_used・後付けのみ）
        "mega_evolution_focus":     game_state.get("mega_evolution_focus", ""),  # メガシンカした対象（陣営＋ポケモン名・mega_evolutionのみ）
        "persona":                  persona,  # "kurepi"/"neutral"（2026-08-14・3Dモデル一時差し替え検証用）
    }


def _log_bedrock_send(context: dict, battle_state: dict) -> None:
    log.info(
        "[Bedrock送信] event=%s | 自分=%s | 相手=%s | HP=%s | 技ログ=%s | RAG=%s | タイプ相性ヒント=%s",
        context["event_type"],
        battle_state.get("player_pokemon", "不明"),
        battle_state.get("opponent_pokemon", "不明"),
        context["hp_values"],
        context["detected_moves"],
        " / ".join(context["rag_pokemon_info"]) if context["rag_pokemon_info"] else "なし",
        battle_state.get("type_hint") or "なし",
    )


def _call_bedrock_vision(
    ec2_url: str,
    frame: np.ndarray,
    game_state: dict,
    event_type: str,
    commentary_history: list[str],
    battle_context: dict | None = None,
    classifier=None,
    move_log: list[str] | None = None,
    persona: str = "kurepi",
) -> str | None:
    """
    EC2 API に画像と状況を送り、Bedrock Vision 分析結果を受け取る（ライブ経路）。
    失敗してもパイプラインを止めない（None を返す）。
    """
    try:
        # 縮小してから PNG エンコード（nginx の 5MB 制限対策）
        # frame=None の場合（動画末尾フォールバック等）は黒ダミー画像を使用
        if frame is None:
            small = np.zeros((450, 800, 3), dtype=np.uint8)
        else:
            small = cv2.resize(frame, (800, 450), interpolation=cv2.INTER_AREA)
        _, buf = cv2.imencode(".png", small)
        image_b64 = base64.b64encode(buf.tobytes()).decode()

        context = _build_bedrock_context(game_state, event_type, battle_context, classifier, move_log, persona)
        payload = {
            "image_base64": image_b64,
            "context": context,
            "history": commentary_history[-3:],
            "battle_state": battle_context or {},
        }
        _log_bedrock_send(context, payload["battle_state"])
        resp = requests.post(f"{ec2_url}/api/vision", json=payload, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        if data.get("success"):
            log.debug(f"Bedrock tokens: in={data.get('usage',{}).get('input_tokens')} out={data.get('usage',{}).get('output_tokens')} latency={data.get('latency_ms')}ms")
        # commentary（実況文）と analysis（状況説明）を両方返す
        return data.get("commentary"), data.get("analysis")
    except Exception as e:
        log.warning(f"Bedrock Vision 呼び出しスキップ: {e}")
        return None, None


# 実況文が出力上限で途中で切れたときに頼み直す回数（2026-12-13）
_BEDROCK_TRUNCATED_RETRIES = 1
# 古いサーバー（stop_reason を返さない・出力上限256）でも切れたと判断するための値
_LEGACY_VISION_MAX_TOKENS = 256


def _bedrock_output_truncated(data: dict) -> bool:
    """EC2 API の応答が出力上限で止まった（＝実況文が途中で切れている）か。
    実機 2026-12-09 16-56-13 の5分33秒: 上限256に達して「ドリュウズが倒れた後、
    相手がどう対応して」で切れた実況がそのまま音声になった。
    stop_reason を返すサーバー（2026-12-13〜）はそれで判定し、返さない古いサーバーは
    出力トークン数が上限256に達したかで判定する。"""
    if not data.get("success"):
        return False
    if "stop_reason" in data:
        return data.get("stop_reason") == "max_tokens"
    out = (data.get("usage") or {}).get("output_tokens") or 0
    return out >= _LEGACY_VISION_MAX_TOKENS


def _trim_to_last_sentence(text: str) -> str:
    """最後の「。！？!?」までを残す。言い切った文が1つも無ければ空文字。"""
    m = re.search(r'^.*[。！？!?]', text.strip(), flags=re.S)
    return m.group(0).strip() if m else ""


def _call_bedrock_text(
    ec2_url: str,
    game_state: dict,
    event_type: str,
    commentary_history: list[str],
    battle_context: dict | None = None,
    classifier=None,
    move_log: list[str] | None = None,
    persona: str = "kurepi",
) -> str | None:
    """
    EC2 API に画像なし・構造化データのみを送り、Bedrockの実況文を受け取る
    （動画モードの後付け生成専用・ADR-009追記）。
    蓄積済みの戦況追跡（OCR・HPバー解析）を正確な事実として扱わせるため、
    単フレーム画像からの再判定はさせない。失敗してもパイプラインを止めない（None を返す）。
    """
    try:
        context = _build_bedrock_context(game_state, event_type, battle_context, classifier, move_log, persona)
        payload = {
            "context": context,
            "history": commentary_history[-3:],
            "battle_state": battle_context or {},
        }
        _log_bedrock_send(context, payload["battle_state"])
        data: dict = {}
        for attempt in range(1 + _BEDROCK_TRUNCATED_RETRIES):
            resp = requests.post(f"{ec2_url}/api/vision", json=payload, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            if data.get("success"):
                log.debug(f"Bedrock tokens: in={data.get('usage',{}).get('input_tokens')} out={data.get('usage',{}).get('output_tokens')} latency={data.get('latency_ms')}ms")
            if not _bedrock_output_truncated(data):
                return data.get("commentary"), data.get("analysis")
            log.warning("[実況切れ] 出力が上限で止まった（%d回目）: %s",
                        attempt + 1, data.get("commentary"))
        # 頼み直しても切れた → 言い切っている文までで使う（無ければ失敗扱い）
        trimmed = _trim_to_last_sentence(data.get("commentary") or "")
        log.warning("[実況切れ] 言い切った文までに切り詰め: %s", trimmed or "（残らない→失敗扱い）")
        return (trimmed or None), data.get("analysis")
    except Exception as e:
        log.warning(f"Bedrock Text 呼び出しスキップ: {e}")
        return None, None


def _duration_label(entry: dict) -> str:
    """レンダ素材ログ用: 音声の長さ（合成待ちなら「合成待ち」）。"""
    duration = entry.get("duration")
    return "合成待ち" if duration is None else f"{duration:.1f}秒"


# ─── メインパイプライン ────────────────────────────────────────────────────────

class Pipeline:
    # ログ表示用。__init__ を通さないテスト用インスタンスでも参照できるようクラス属性にも置く
    _tts_engine: str = DEFAULT_TTS_ENGINE

    def __init__(
        self,
        camera_index: int,
        model_path: str | None,
        ball_model_path: str | None,
        end_model_path: str | None,
        interval: float,
        speaker: int,
        gpu: bool,
        conf: float,
        ec2_url: str | None,
        audio_device: int | None,
        video_path: str | None = None,
        video_sample_fps: float = 2.0,
        render_out: str | None = None,
        game_mode: str = "sv",
        persona: str = "kurepi",
        # 2026-08-14: 3Dモデル一時差し替え検証用（--persona neutral）。
        # "kurepi"=花圓くれぴ（デフォルト・従来動作）/"neutral"=中立実況口調
        tts_engine: str = DEFAULT_TTS_ENGINE,
        sbv2_url: str | None = None,
        # 2026-11-30（ADR-010）: 音声合成エンジン。"sbv2"=Style-Bert-VITS2（既定）/
        # "voicevox"=VOICEVOX。SBV2サーバー未起動ならここで止める（重い初期化の前に確認）
        # 2026-12-07（ADR-011）: "gsv"=GPT-SoVITS。パス1では合成しない（self._tts=None・
        # manifest に tts_pending を残す）。パス1.2（scripts/synthesize_tts.py）でまとめて合成する
        record_only: bool = False,
        # 2026-12-09: 戦況DB（data/battle_situations.sqlite）への記録だけを行う（--record-only）。
        # 動画スキャンは通常どおり行い、実況文の生成（Bedrock/Phi-3）と音声合成はしない
        from_scan: bool = False,
        # 2026-12-10: 保存済みのスキャン結果（scan_cache.json）から実況生成だけを行う
        # （--from-scan・run_from_scan）。動画を読まないので EasyOCR/YOLO を載せない
    ):
        log.info("=== パイプライン初期化 ===")

        self._record_only = record_only
        if record_only and not (render_out and video_path):
            raise RuntimeError("--record-only は動画モード（--input）専用です")

        self._tts_engine = tts_engine
        if record_only:
            log.info("[DB記録のみ] 実況文の生成と音声合成は行わず、戦況DBへの記録だけを行う")
            self._tts = None
        elif is_deferred_engine(tts_engine):
            # 合成をパス1から分ける（OCR/YOLO/ローカルLLMとTTSを同時にVRAMへ載せない）。
            # 素材出力の動画モード（後付け生成）専用。ライブは合成する場所が無いので止める
            if not (render_out and video_path):
                raise RuntimeError(
                    f"--tts {tts_engine} は動画モードの素材出力（--input と --render-out）専用です"
                    "（音声はパス1.2 scripts/synthesize_tts.py で合成します・ADR-011）")
            log.info("音声合成（%s）はパス1.2で行う: パス1では実況文とタイミングだけを記録", tts_engine)
            self._tts = None
        else:
            log.info("音声合成クライアント初期化（%s）...", tts_engine)
            tts_kwargs = {"speaker": speaker}
            if sbv2_url:
                tts_kwargs["sbv2_url"] = sbv2_url
            self._tts = create_tts_client(tts_engine, **tts_kwargs)
        self._persona = persona

        self._from_scan = from_scan
        if from_scan:
            if record_only:
                raise RuntimeError("--from-scan と --record-only は同時に使えません")
            log.info("[スキャン結果から生成] 動画は読まないため EasyOCR/YOLO は読み込まない")
            self._reader = None
            self._yolo = None
        else:
            log.info("EasyOCR 初期化中...")
            self._reader = init_reader(gpu=gpu)

            log.info("YoloDetector 初期化中...")
            # 状態異常検出はテキストOCR（_sync_status_from_ocr_bbox）で代替済みのため、
            # model未指定時はCOCO事前学習フォールバックを使わず無効化する（無駄な推論を防ぐ）。
            self._yolo = YoloDetector(model_path=model_path, ball_model_path=ball_model_path, end_model_path=end_model_path, conf=conf,
                                       enable_pretrained_fallback=False)

        log.info("Phi-3 クライアント初期化...")
        self._phi3 = Phi3Client(persona=persona)

        log.info("AudioPlayer 初期化...")
        self._player = AudioPlayer(device=audio_device)

        self._camera_index = camera_index
        self._video_path = video_path
        self._video_sample_fps = video_sample_fps
        self._interval = interval
        self._ec2_url = ec2_url
        self._diff_detector = DiffDetector()             # 静止フレームのスキップ用
        # 動画モードでは run() が毎フレーム _video_now に動画内時間をセットする。
        # ライブモード（None のまま）では実時間にフォールバック。
        self._video_now: float | None = None
        self._phase_classifier = BattlePhaseClassifier(clock=self._now)  # フェーズ分類 + イベント検知
        self._last_ocr_time: float = 0.0                  # 定期OCR用タイマー
        self._PERIODIC_OCR_INTERVAL_BATTLE = 1.5         # バトル中: 終了画面を取りこぼさないよう短め
        self._PERIODIC_OCR_INTERVAL_IDLE   = 3.0         # バトル外: 重くならないよう長め
        # 動画モードのバトル中の定期OCR間隔（動画内の秒）。動画モードでは定期OCRを動画内時間で
        # 決める（2026-12-12）。以前は実時間（perf_counter）で決めており、OCRの処理時間の
        # ブレで回すたびに読むフレームが変わり、ターン最初の技メッセージを読んだり逃したり
        # していた（実機16-56-13のT3ハイパーボイス: 12-10は読めて12-11は逃した）
        self._PERIODIC_OCR_INTERVAL_VIDEO_BATTLE = 1.0
        self._battle_tracker = BattleStateTracker()       # 戦況累積
        self._hpbar_analyzer = HpBarAnalyzer()             # HPバーピクセル解析
        # スロット占有者交代時にアナライザーの安定化状態をリセットする配線
        self._battle_tracker.slot_reset_cb = self._hpbar_analyzer.reset_slot
        self._msg_parser = BattleMessageParser(clock=self._now)  # バトルメッセージ解析
        self._battle_active = False  # battle_start〜battle_end の間のみ True
        self._last_battle_end_time: float = 0.0  # battle_end 後のクールダウン用
        self._BATTLE_START_COOLDOWN = 10.0  # battle_end 後この秒数は battle_start をブロック
        self._end_screen_count: int = 0  # 終了画面連続検出カウント
        self._END_SCREEN_CONFIRM = 3      # この回数連続で検出したら battle_end 確定
        self._end_screen_ocr_texts: list[str] = []  # 連続確認中の各フレームOCRを蓄積（勝敗テキストの取りこぼし対策）
        self._battle_active_since: float = 0.0  # battle_start の時刻
        self._MIN_BATTLE_DURATION = 25.0  # バトル開始からこの秒数は終了画面チェックをスキップ
        # 降参終了（「降参が選ばれました」）は勝敗を判定できるテキストが無く、
        # 約10秒後に出るWIN/LOSEロゴ画面まで待つ必要がある（2026-08-12発見・実機フレーム確認済み）。
        # battle_endの発行自体をこの分だけ遅延させ、キューに積む時点で正しいbattle_resultを持たせる。
        self._end_screen_pending_turn: int | None = None      # WIN/LOSE待ち中に発行予定のturn番号
        self._end_screen_pending_deadline: float | None = None  # 待ちのタイムアウト時刻（self._now()基準）
        self._END_SCREEN_WIN_LOSE_TIMEOUT = 15.0  # 降参検出後にWIN/LOSE画面を待つ最大秒数
        self._prev_yolo: BattleState | None = None
        self._last_ball_yolo: BattleState | None = None  # ボールが見えたフレームの最新 YOLO 結果
        self._last_ability_msg: dict[str, str] = {}     # 最後に検出した特性・道具発動メッセージ
        self._battle_result: str | None = None  # 「勝負に勝った/負けた」検出結果（"勝ち"/"負け"）
        self._battle_surrendered: bool = False  # 「降参が選ばれました」検出済み（降参による決着）
        self._opponent_trainer_name: str | None = None  # 「〜との勝負に」から抽出した相手トレーナー名
        # （2026-08-14発見・WIN/LOSE画面の左右判定用。「自分は常に右側」という固定前提が
        # 誤りだったため、既知の相手名との照合方式に切り替えた。詳細は
        # _detect_result_from_win_lose_ocr のdocstring参照）
        self._pre_battle_opponent: list[str] = []  # battle_start前に検出した相手ポケモン名キャッシュ
        self._pre_battle_player: list[str] = []    # battle_start前に検出した自分ポケモン名キャッシュ（ゆけっ！検出）
        # メッセージ由来の繰り出し履歴 (時刻, side, 名前)。繰り出し演出は
        # battle_start（コマンド画面）より先に流れるため、遅延起動中のトラッカーに
        # 登録済みでもbattle_startのリセットで消える → リセット直後に引き継ぐ
        self._recent_sendouts: list[tuple[float, str, str]] = []
        self._SENDOUT_CARRYOVER_SEC = 25.0  # battle_startからこの秒数以内の繰り出しを引き継ぐ
        self._commentary_history: list[str] = []
        self._dense_scan_remaining: int = 0  # move_used後の高密度メッセージROIスキャン残りフレーム数
        self._dense_scan_start_turn: int | None = None  # dense scan起点ターン（技ログのターン番号固定用）
        self._dense_scan_early: bool = False  # 通信待機中が消えた時点で（move_used前に）始めた密集OCRか
        self._last_full_ocr_results: list[dict] = []  # メインOCR最新結果（dense scan時の使い手特定に使用）
        self._move_log: list[str] = []   # OCRから検出した「使われた技」のリングバッファ
        # 技エントリ文字列 → 効果タグ（"バツグン"等）。「（推定）」と同じく表示時
        # （_move_log_display）にのみ付与し、_move_log 本体は書き換えない
        # （後付け修正・重複検出が完全一致文字列に依存しているため）
        self._move_effectiveness: dict[str, str] = {}
        self._tentative_opponent_moves: list[dict] = []  # dense scan フォールバックで仮確定した相手技（後付け修正用）
        self._MAX_MOVE_LOG = 8
        self._speech_thread: threading.Thread | None = None  # 音声再生スレッド
        # レンダリング素材出力（ADR-009 パス1）: 指定時は音声を再生せずWAV＋マニフェスト保存
        self._render_sink: RenderSink | None = None
        if render_out:
            if not video_path:
                log.warning("--render-out はライブモードでは非推奨: event_time が実時間になる")
            self._render_sink = RenderSink(render_out)
            self._render_sink.write_info({
                "video": video_path,
                "sample_fps": video_sample_fps,
                "speaker": speaker,
                "tts_engine": tts_engine,
            })
            log.info("[レンダ] 素材出力モード: %s（実況音声は再生せず保存）",
                     self._render_sink.out_dir)
        # 選出前チームプレビュー（2026-08-24新設）: team_preview_gui.pyで事前に
        # 保存された<render_out>/team_preview.jsonがあれば読み込む。「対戦準備中」
        # 画面はスプライトのみでテキスト名が無くOCRで自動取得できないため、
        # ユーザーがGUIで手入力したものを試合開始前にここで拾う。動画全体で
        # 一定の情報（試合中に変化しない）なので毎イベントで再計算はしない。
        self._team_preview_hint: str = self._load_team_preview_hint(self._render_sink)
        # 動画モード＋素材出力時のみ: 実況生成をスキャン完了後に後付けで行う（ADR-009追記）。
        # ライブモードは即時Bedrock Vision経路を維持するため対象外。
        self._posthoc_mode: bool = self._render_sink is not None and video_path is not None
        self._pending_render_events: list[dict] = []
        # 技の対象ヒント用の観測履歴（2026-08-15・move_single対象誤認対策）。
        # 後付け生成時に「技の直後のHP減少・状態異常付与・まもる成功」から対象を
        # 逆引きするための時系列記録。動画全体で蓄積するため_reset_battle_stateでは
        # クリアしない（_pending_render_eventsと同じライフサイクル）
        self._panel_state_history: list[tuple[float, dict]] = []  # (動画内時刻, to_panel_state())
        self._protect_history: list[tuple[float, str, str]] = []  # (動画内時刻, "自分側"/"相手側", 名前)
        self._miss_history: list[float] = []  # 命中失敗（外れた）を検出した動画内時刻（2026-08-16）
        # ひるみ（フリンチ）発生の観測履歴（2026-08-24・技の対象/結果ヒント用）。
        # まもる成功・命中失敗と同じ構造。ねこだまし等のフリンチ技を使っても
        # 実際にひるんだかどうかを観測する経路が無く、LLMが安全側でひるみへの
        # 言及を避けていた（実機2026-08-23_22-15-43のfbで発覚）ための対策。
        self._flinch_history: list[tuple[float, str, str]] = []  # (動画内時刻, "自分側"/"相手側", 名前)
        # 急所に当たった (動画内時刻, "自分側"/"相手側"/None, 名前/None)・技の結果用（2026-12-10）
        self._critical_history: list[tuple[float, str | None, str | None]] = []
        # 戦況DB用の重複除け: (種類, 側, 名前) → 最後に記録した動画内時刻（2026-12-10）
        self._luck_last_seen: dict[tuple, float] = {}
        # 交代ヒント用の繰り出し履歴（2026-08-15・switch/move_used実況のタイミングずれ対策）。
        # _recent_sendoutsは60秒トリム＋試合毎クリアがあるため後付け生成では使えず、
        # 全動画分を保持する専用の履歴を別に持つ
        self._sendout_history: list[tuple[float, str, str]] = []  # (動画内時刻, "player"/"opponent", 名前)
        # 戦況DBの行動ログ（actionsテーブル・2026-12-09）。技・繰り出し・気絶・メガシンカを
        # 動画全体で蓄積する（_move_log は直近8件しか持たないため別に持つ）
        self._action_log: list[dict] = []
        # faint保留送信: faintイベントのBedrockを即送信せず次のmove_usedで統合する
        self._pending_faint_state: dict | None = None
        self._pending_faint_battle_context: dict | None = None
        self._pending_faint_frame: "np.ndarray | None" = None
        self._pending_faint_time: float = 0.0
        self._pending_faint_game_turn: int = 0   # faint保留時点の game_turn（統合時に繰り上げ要否を判断）
        self._FAINT_PENDING_TIMEOUT: float = 75.0  # この秒数内にmove_usedが来なければ単独送信
        self._skip_next_turn_start: bool = False  # faint統合でgame_turnを繰り上げた後、直後のturn_startをスキップするフラグ
        # 気絶実況の重複防止: faintイベント（OCRの0%表示）または合成faint
        # （ボール数減少推定）で既に実況済みの (陣営, ポケモン名)。0%表示がサンプリング
        # から漏れた気絶をボール数確定時に合成実況するとき、両経路の二重言及を防ぐ。
        # 2026-09-07修正: 従来は名前のみのset[str]だったため、同名ミラー戦（自分・相手
        # 両陣営に同じ種族がいる）で片側の気絶実況が済むと、もう片側の気絶が実況済み
        # 扱いになり握りつぶされていた（実機2026-09-06_21-31-02で実例確認）。
        # (陣営, 名前) のタプルで管理して陣営を区別する
        self._announced_faints: set[tuple[str, str]] = set()
        # 直近で通常のfaintイベント（OCRの0%/たおれたテキスト検知）を処理した
        # 動画内時刻（2026-08-16・気絶の二重実況対策）。合成キャッチアップ
        # （_dispatch_faint_inferred）がこの直後の場合は抑制する
        self._last_faint_event_seen_time: float = float("-inf")
        # 合成キャッチアップの抑制窓（秒）。実機2026-08-14_20-52-59で観測された
        # 二重実況の間隔（18.3秒）に余裕を持たせた値だったが、実機
        # 2026-08-18_22-24-52では間隔46.7秒（ペリッパー452.5s直接faint→
        # battle_end499.2sの合成「両方」バンドルにペリッパーが再度混入）で
        # 抑制されず二重実況が発生した（2026-08-20修正）。より大きな余裕を
        # 持たせて60秒に拡大。
        self._FAINT_CATCHUP_SUPPRESS_SEC: float = 60.0

        # battle_start保留送信: ダブルスで味方2匹目のOCR登録がbattle_start発火に間に
        # 合わない場合（実機2026-06-03 22-57-11で確認: 2匹目が2秒遅れて登録され、
        # battle_start実況のcontextに1匹しか載らなかった）、実況生成を次のイベントまで
        # 保留し、その時点の戦況（battle_context）を使って生成する。event_timeは
        # battle_start検知時点のまま保持し、動画内の音声配置がずれないようにする。
        self._pending_battle_start_time: float | None = None
        self._pending_battle_start_frame: "np.ndarray | None" = None
        self._pending_battle_start_game_state: dict | None = None
        self._pending_battle_start_move_log: list[str] | None = None
        self._pending_battle_start_attempt_bedrock: bool = False

        # PokeDB 分類器（DB がなければ None でフォールバック動作）
        log.info("PokeClassifier 初期化中（game_mode=%s）...", game_mode)
        try:
            self._classifier: PokeClassifier | None = PokeClassifier(game_mode=game_mode)
        except FileNotFoundError as e:
            log.warning("PokeDB が見つからないため手動フィルターで動作: %s", e)
            self._classifier = None
        self._game_mode = game_mode

        log.info("=== 初期化完了 ===")

    @staticmethod
    def _load_team_preview_hint(render_sink: "RenderSink | None") -> str:
        """render_sinkの出力先からteam_preview.jsonを読み込みプロンプト用ヒント
        文字列を返す（2026-08-24新設）。render_sinkが無い/ファイルが無ければ空文字。
        """
        if render_sink is None:
            return ""
        preview = load_team_preview(render_sink.out_dir)
        if not preview:
            return ""
        hint = format_team_preview_hint(preview)
        if hint:
            log.info("[選出前チームプレビュー] %s", hint)
        return hint

    def _now(self) -> float:
        """BattlePhaseClassifier 用の時計。
        動画モードでは動画内時間（frame_pos / fps）、ライブでは実時間を返す。
        動画のフレームはOCR処理時間と無関係にフレーム数で進むため、実時間を使うと
        デバウンス・脱出弁等の時間閾値が約10倍間延びした軸で動いてしまう（実測）。
        """
        return self._video_now if self._video_now is not None else time.time()

    def _reset_battle_state(self) -> None:
        """バトル開始時の状態リセット＆アクティブ化。
        battle_start と遅延起動（battle_start 取り逃しフォールバック）の共通処理。
        トラッカー・アナライザー・実況履歴・技ログ等、前試合の残骸を全て捨てる。"""
        self._battle_tracker = BattleStateTracker()
        self._battle_tracker.slot_reset_cb = self._hpbar_analyzer.reset_slot
        # アナライザーの確定値も前試合・試合前画面の値が残るためリセット
        self._hpbar_analyzer.reset()
        self._battle_active = True
        self._battle_active_since = self._now()
        self._end_screen_count = 0
        self._end_screen_ocr_texts = []
        self._commentary_history = []
        self._move_log = []
        self._move_effectiveness = {}
        self._last_ball_yolo = None   # バトル開始時にボール情報をリセット
        self._last_ability_msg = {}   # バトル開始時に特性・道具メッセージをリセット
        self._battle_result = None    # 前試合の勝敗をリセット（連戦動画対策）
        self._battle_surrendered = False  # 前試合の降参フラグをリセット
        self._opponent_trainer_name = None  # 前試合の相手トレーナー名をリセット
        self._announced_faints = set()  # 前試合の気絶実況済み名をリセット
        self._last_faint_event_seen_time = float("-inf")  # 前試合のfaint抑制窓をリセット
        self._end_screen_pending_turn = None       # 前試合のWIN/LOSE待ち状態をリセット
        self._end_screen_pending_deadline = None

    def run(self) -> None:
        _is_video = self._video_path is not None
        cap = cv2.VideoCapture(self._video_path if _is_video else self._camera_index)
        if not cap.isOpened():
            if _is_video:
                log.error(f"動画ファイルを開けませんでした: {self._video_path}")
            else:
                log.error(f"カメラ {self._camera_index} を開けませんでした（OBS仮想カメラが起動中か確認）")
            sys.exit(1)

        if not _is_video:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
            for _ in range(10):
                cap.read()

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if _is_video:
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            # デフォルト2fps（技名などの短時間表示を取りこぼしにくくする）
            _video_frame_skip = max(1, int(fps // self._video_sample_fps))
            _video_frame_pos = 0
            log.info(f"動画ファイル: {self._video_path} ({w}x{h}, {fps:.1f}fps, {total}フレーム, skip={_video_frame_skip})")
        else:
            log.info(f"カメラ {self._camera_index} オープン: {w}x{h}")
        log.info("パイプライン開始（Ctrl+C で終了）")

        turn = 0
        try:
            while True:
                loop_start = time.perf_counter()

                ret, frame = cap.read()
                if ret and _is_video:
                    # 今読んだフレームの動画内時間を classifier の時計に反映
                    self._video_now = _video_frame_pos / fps
                if not ret:
                    if _is_video:
                        log.info("動画ファイルの末尾に達しました。終了します。")
                        if self._battle_active:
                            log.info("[battle_end] 動画末尾到達 → 試合終了イベントを合成発行")
                            turn += 1
                            self._phase_classifier.set_processing(True)
                            try:
                                self._process_event(None, None, [], "battle_end", turn)
                            finally:
                                self._phase_classifier.set_processing(False)
                                self._phase_classifier._battle_started = False
                        break
                    log.warning("フレーム取得失敗。再試行します...")
                    time.sleep(0.5)
                    continue

                # ── YOLO 検出（毎フレーム）──────────────────────────────────
                yolo_state = self._yolo.detect(frame)
                if yolo_state.detections:
                    log.debug(f"[YOLO] {yolo_state.summary()}")
                # YOLOアイコン → BattleStateTracker に状態異常を同期（per-slot）
                if self._battle_active:
                    for slot, status in enumerate([yolo_state.opponent_status_0, yolo_state.opponent_status_1]):
                        if status:
                            self._battle_tracker.update_status_from_yolo("opponent", status, slot)
                    for slot, status in enumerate([yolo_state.player_status_0, yolo_state.player_status_1]):
                        if status:
                            self._battle_tracker.update_status_from_yolo("player", status, slot)
                # ボールが見えているフレームを記憶（イベント時は animation 中でボールが映らないため）
                if yolo_state.player_balls.total > 0 or yolo_state.opponent_balls.total > 0:
                    self._last_ball_yolo = yolo_state
                elif self._phase_classifier._prev_phase == "command_select":
                    # コマンド選択中はボールアイコンが必ず表示されるため低閾値で再検出
                    ball_state = self._yolo.detect_balls(frame, conf=0.05)
                    if ball_state.player_balls.total > 0 or ball_state.opponent_balls.total > 0:
                        self._last_ball_yolo = ball_state
                        log.debug(f"[YOLO/balls] コマンド選択時に検出: {ball_state.summary()}")

                # ── 終了画面 YOLO 検知（毎フレーム・連続確認あり）──────────
                _battle_elapsed = self._now() - self._battle_active_since
                if (self._battle_active
                        and not self._phase_classifier._is_processing
                        and self._end_screen_pending_deadline is None
                        and _battle_elapsed >= self._MIN_BATTLE_DURATION):
                    if self._yolo.detect_end_screen(frame):
                        self._end_screen_count += 1
                        log.debug(f"[YOLO] 終了画面検出 {self._end_screen_count}/{self._END_SCREEN_CONFIRM}")
                        # OCR で勝敗テキストを確認（誤発火防止の AND 条件）。
                        # 「勝負に勝った/負けた」の文字はフェードイン等で1フレーム目には
                        # 出揃っていないことがあるため、連続確認の毎フレームでOCRし蓄積する
                        # （3回目の1フレームだけに頼ると取りこぼす＝battle_result未検出の原因）。
                        _end_ocr = run_ocr(self._reader, frame)
                        _end_joined = "".join(r["text"] for r in _end_ocr)
                        self._end_screen_ocr_texts.append(_end_joined)
                        if self._end_screen_count >= self._END_SCREEN_CONFIRM:
                            _kw_matched, _result, _opp_name = _check_end_screen_ocr(self._end_screen_ocr_texts)
                            if _opp_name and self._opponent_trainer_name is None:
                                self._opponent_trainer_name = _opp_name
                                log.debug(f"[終了画面] 相手トレーナー名を取得: {_opp_name}")
                            if not _kw_matched:
                                log.info(f"[YOLO] 終了画面{self._end_screen_count}回検出 → OCRキーワード不一致のため誤発火と判定 (OCR: {''.join(self._end_screen_ocr_texts)[:60]})")
                                self._end_screen_count = 0
                                self._end_screen_ocr_texts = []
                            elif _result is None:
                                # 降参終了（「降参が選ばれました」）: このテキストには勝敗情報が
                                # 無いため即発行せず、約10秒後に出るWIN/LOSEロゴ画面を待つ
                                # （2026-08-12実機フレーム確認で発見。パス1検証25本中12本で頻発）。
                                # ⚠️2026-08-14発見: 「降参が選ばれました」の数秒後に通常の
                                # 「勝負に勝った/負けた」テキストが出るケースがある
                                # （相手が降参した場合等・実機2026-06-06_17-12-07で確認）ため、
                                # 待機中も_process_event呼び出し直前のループでこのテキストを
                                # 優先的に監視する（下記「降参終了のWIN/LOSE画面待ち」参照）。
                                log.info(f"[YOLO] 終了画面を{self._end_screen_count}回連続検出（降参・勝敗未確定）→ WIN/LOSE画面を最大{self._END_SCREEN_WIN_LOSE_TIMEOUT:.0f}秒待機")
                                # キーワード一致かつ勝敗なし＝「降参が選ばれました」経由。
                                # battle_end実況が気絶による全滅と捏造しないよう記録する
                                self._battle_surrendered = True
                                self._end_screen_count = 0
                                self._end_screen_ocr_texts = []
                                turn += 1
                                self._end_screen_pending_turn = turn
                                self._end_screen_pending_deadline = self._now() + self._END_SCREEN_WIN_LOSE_TIMEOUT
                                continue
                            else:
                                log.info(f"[YOLO] 終了画面を{self._end_screen_count}回連続検出 + OCR確認済 → battle_end")
                                # YOLO経路のbattle_endはocr_results=[]で発行するため
                                # 確認用OCRテキストからここで勝敗を拾っておく
                                if self._battle_result is None:
                                    self._battle_result = _result
                                self._end_screen_count = 0
                                self._end_screen_ocr_texts = []
                                turn += 1
                                self._phase_classifier.set_processing(True)
                                try:
                                    self._process_event(frame, yolo_state, [], "battle_end", turn)
                                finally:
                                    self._phase_classifier.set_processing(False)
                                    self._phase_classifier._battle_started = False
                                    # classifier の時計（動画モードでは動画内時間）で書き込む。
                                    # time.time() だと動画モードで時計の原点が異なり debounce 判定が壊れる
                                    self._phase_classifier._last_event_time["turn_start"] = self._now()
                                continue
                    else:
                        self._end_screen_count = 0
                        self._end_screen_ocr_texts = []

                # ── 降参終了のWIN/LOSE画面待ち（毎フレーム・保留中のみ）─────
                # 上のブロックで「降参が選ばれました」を確認済み（誤発火ではない）なので、
                # ここでは勝敗確定 or タイムアウトを待つだけ。battle_endの発行自体を
                # ここまで遅らせることで、キューに積む時点で正しいbattle_resultを持たせる。
                if self._end_screen_pending_deadline is not None:
                    _wl_ocr = run_ocr(self._reader, frame)
                    _wl_joined = "".join(r["text"] for r in _wl_ocr)
                    # 2026-08-14発見: 「降参が選ばれました」の数秒後に通常の
                    # 「勝負に勝った/負けた」テキストが出るケースがある（相手が降参した
                    # 場合等）。従来はWIN/LOSE画面しか監視しておらずこのテキストを
                    # 完全に見逃していた（実機2026-06-06_17-12-07で確認: 478.0s「降参が
                    # 選ばれました」→480.0s「〜との勝負に勝った！」→485.0s WIN/LOSE画面、
                    # という順で通常テキストの方が先に出ていた）ため、WIN/LOSE画面より
                    # 優先してこちらを試す。
                    _wl_result = _detect_battle_result(_wl_joined)
                    if _wl_result is None:
                        # 相手トレーナー名が未取得ならここでも拾っておく（WIN/LOSE画面の
                        # 左右判定に使う。「降参が選ばれました」画面自体には名前が
                        # 含まれないため、この待機中に初めて取得できることもある）
                        if self._opponent_trainer_name is None:
                            _opp_name = _extract_opponent_trainer_name(_wl_joined)
                            if _opp_name:
                                self._opponent_trainer_name = _opp_name
                                log.debug(f"[終了画面] 相手トレーナー名を取得: {_opp_name}")
                        _wl_result = _detect_result_from_win_lose_ocr(_wl_ocr, self._opponent_trainer_name)
                    _wl_timed_out = self._now() >= self._end_screen_pending_deadline
                    if _wl_result is not None or _wl_timed_out:
                        if _wl_result is not None:
                            if self._battle_result is None:
                                self._battle_result = _wl_result
                            log.info(f"[終了画面] WIN/LOSE画面から勝敗を検出: {_wl_result}")
                        else:
                            log.warning("[終了画面] WIN/LOSE画面がタイムアウトまでに検出できず。battle_result未検出のまま発行")
                        _pending_turn = self._end_screen_pending_turn
                        self._end_screen_pending_turn = None
                        self._end_screen_pending_deadline = None
                        self._phase_classifier.set_processing(True)
                        try:
                            self._process_event(frame, yolo_state, [], "battle_end", _pending_turn)
                        finally:
                            self._phase_classifier.set_processing(False)
                            self._phase_classifier._battle_started = False
                            self._phase_classifier._last_event_time["turn_start"] = self._now()
                        continue

                # ── HPバーピクセル解析（バトル中は毎フレーム）────────────────
                # 軽量なピクセル処理のためOCRサイクルに依存させない。
                # コマンド画面は静止していてdiff検出が発火せず、OCRゲート内（旧実装）だと
                # 定期1.5秒間隔のみ→安定化フィルタ（連続6サンプル）が埋まらず
                # HP%がほぼ更新されなかった（実機で確認）
                if self._battle_active:
                    _pixel_hp = self._hpbar_analyzer.analyze(frame)
                    self._battle_tracker.update_pixel_hp(_pixel_hp)

                # ── 差分検出（静止フレームの OCR スキップ用）────────────────
                diff_changed, diff_score = self._diff_detector.detect(frame)
                # 動画モードは動画内時間、ライブは実時間で定期OCRを判定する
                _ocr_clock = self._now if self._video_now is not None else time.perf_counter
                now = _ocr_clock()
                if self._battle_active:
                    _interval = (self._PERIODIC_OCR_INTERVAL_VIDEO_BATTLE if self._video_now is not None
                                 else self._PERIODIC_OCR_INTERVAL_BATTLE)
                else:
                    _interval = self._PERIODIC_OCR_INTERVAL_IDLE
                periodic_ocr = (now - self._last_ocr_time) >= _interval

                if diff_changed or periodic_ocr:
                    # ── OCR（差分あり or 定期実行）──────────────────────────
                    reason = "diff" if diff_changed else "periodic"
                    t_ocr = time.perf_counter()
                    ocr_results = run_ocr(self._reader, frame)
                    self._last_ocr_time = _ocr_clock()
                    self._last_full_ocr_results = ocr_results  # dense scan時の使い手特定用にキャッシュ
                    ocr_texts = [r["text"] for r in ocr_results if r["confidence"] >= 0.4]
                    if self._battle_active and ocr_texts:
                        log.info("[OCR] %s", " / ".join(ocr_texts[:15]))
                    else:
                        log.debug(f"OCR({reason}): {len(ocr_results)} 件 | {' / '.join(ocr_texts[:10])}")

                    # 定期OCR時はデバッグ画像を保存（終了画面など未検知フェーズの診断用）
                    if periodic_ocr and ocr_results:
                        _save_ocr_debug_image(frame, ocr_results, turn * 1000 + int(now) % 1000)

                    if self._battle_active:
                        # 定期OCRでも自分側ポケモン名を蓄積（battle_start時に映らなかったポケモンの補完）
                        # イベントOCRに比べてUIノイズが多いため、y座標分類済みのみを対象とする
                        if ocr_results:
                            _periodic_gs = _extract_structured_info(ocr_results, self._classifier)
                            _periodic_player = _periodic_gs.get("name_candidates_player", [])
                            _periodic_opp = _periodic_gs.get("name_candidates_opponent", [])
                            for _pname in _periodic_player:
                                self._battle_tracker.accumulate_player_name(_pname, _periodic_opp)
                            # スロット番号の補完割当（イベント時フレームでは相手名が
                            # 読めないことが多く、ここでの割当が相手側HPpxの生命線。
                            # command_cyゲート付き=行動選択画面のみ）
                            self._battle_tracker.assign_slots_from_ocr(
                                _periodic_gs.get("name_player_with_cx", []),
                                _periodic_gs.get("name_opponent_with_cx", []),
                                _periodic_gs.get("command_cy"))
                            # 数値HPの補完割当（イベント時フレームはHP数値が
                            # 映らないことが多く、画面の正読値はここでしか拾えない。
                            # HPpxが物理限界で読めない低HP帯の生命線）。
                            # ゲートは位置ベース（y帯＋バー中心cx近接）で
                            # assign_hp_from_ocr 内で行う
                            self._battle_tracker.assign_hp_from_ocr(
                                _periodic_gs.get("hp_player_with_xy", []),
                                _periodic_gs.get("hp_opponent_with_xy", []))
                            # レンダーモード: 戦況パネル用スナップショット（v2b）
                            self._record_panel_state()
                            # 保留中のbattle_startが登録完了を待っている場合、次の
                            # イベントを待たずこの時点で即座に確定させる（2026-08-16）。
                            # 従来は「次のイベントまで」待っており、その間に別の
                            # ポケモンが新しく登場すると、開始時点にはまだ場にいない
                            # ポケモンの話をしてしまう事故があった（実機
                            # 2026-08-14_20-52-59: battle_start実況にペリッパー登場後の
                            # 情報が混入・約17秒早い）。event_timeは検知時点のまま
                            # 変えないため音声の配置はずれない。
                            if (self._pending_battle_start_time is not None
                                    and not self._battle_start_roster_incomplete()):
                                log.info("[戦況] battle_start: 登録完了を検知 → 保留実況を確定")
                                self._flush_pending_battle_start(self._battle_tracker.to_context())

                    # ── 技使用・交代メッセージの検出（バトル中は常時監視）──────
                    if self._battle_active and self._is_battle_log_screen(ocr_results):
                        log.debug("[ログ画面] 過去のメッセージなので戦況には使わない")
                    elif self._battle_active:
                        self._update_move_log(ocr_results, is_main_ocr=True, frame=frame)
                        self._update_move_effectiveness(ocr_results)
                        self._update_protect_history(ocr_results)
                        self._update_miss_history(ocr_results)
                        self._update_flinch_history(ocr_results)
                        self._update_luck_events(ocr_results)
                        self._update_battle_conditions(ocr_results)
                        self._update_mega_evolution(ocr_results, frame=frame)
                        self._update_switch_out(ocr_results)
                        # OCR bbox 位置から状態異常アイコンを検出してトラッカーに反映
                        fh, fw = frame.shape[:2]
                        self._sync_status_from_ocr_bbox(ocr_results, fh, fw)
                        # 特性・道具発動メッセージを収集
                        ability = self._scan_ability_msg(ocr_results, fh, fw)
                        if ability:
                            self._last_ability_msg = ability
                            log.info(f"[特性/道具] {ability}")
                            if self._battle_active:
                                self._record_ability_popups(ability)
                        # メッセージボックス解析（左下ROI・気絶/交代の補完）
                        _faint_msg_seen = False
                        for ev in self._msg_parser.parse(ocr_results):
                            log.info(
                                "[メッセージ] %s: %s / 「%s」",
                                ev["type"], ev["pokemon"], ev["raw"],
                            )
                            self._handle_message_event(ev)
                            _faint_msg_seen |= ev["type"] in ("faint", "opponent_faint")
                        if _faint_msg_seen:
                            self._dispatch_message_faints(ocr_results, frame)
                    else:
                        # バトル開始前: 全OCRテキストから「をくりだした」を検出してキャッシュ
                        # ROIフィルタなし（開始演出では通常のメッセージボックス外に表示される可能性あり）
                        pre_ocr_texts = [r["text"] for r in ocr_results if r["confidence"] >= 0.35]
                        log.debug("[事前OCR] %s", " / ".join(pre_ocr_texts[:15]))
                        # OCR誤読（くり→くゆ等）・漢字形式（Champions）に対応
                        _KURI_RE = re.compile(r'く[りゆ]だした|繰[りゆ]出した')
                        # 「AとBを繰り出した」の1匹目（A）も捕捉する専用RE
                        _DUAL_KURI_RE = re.compile(
                            r'([^\s]{2,12}?)と\s*([^\s]{2,12}?)を\s*(?:く[りゆ]だした|繰[りゆ]出した)'
                        )
                        full_pre_text = " ".join(pre_ocr_texts)
                        if _KURI_RE.search(full_pre_text) and self._classifier:
                            # Dual RE で「AとBを繰り出した」の1匹目・2匹目を直接捕捉
                            dm = _DUAL_KURI_RE.search(full_pre_text)
                            if dm:
                                for cand in [dm.group(1).rstrip('とをは！!」、'),
                                             dm.group(2).rstrip('とをは！!」、')]:
                                    if len(cand) < 2:
                                        continue
                                    r2 = self._classifier.classify(cand)
                                    if r2 and r2.category == CATEGORY_POKEMON and r2.score >= 80:
                                        if r2.canonical_ja not in self._pre_battle_opponent:
                                            self._pre_battle_opponent.append(r2.canonical_ja)
                                            log.info("[事前検出] 相手 %s（dual RE）", r2.canonical_ja)
                            # 全トークンもPokeClassifierでスキャン（単体繰り出し・OCR分割ケース対応）
                            for token in pre_ocr_texts:
                                clean = token.strip().rstrip('とをは！!」、')
                                if len(clean) < 2:
                                    continue
                                result = self._classifier.classify(clean)
                                if result and result.category == CATEGORY_POKEMON and result.score >= 80:
                                    if result.canonical_ja not in self._pre_battle_opponent:
                                        self._pre_battle_opponent.append(result.canonical_ja)
                                        log.info("[事前検出] 相手 %s をくりだした（battle_start待ち）", result.canonical_ja)

                        # バトル開始前: 自分ポケモンの「ゆけっ！ 〇〇！」パターンを検出してキャッシュ
                        # （battle_start OCR では技選択画面のため自分ポケモン名が映らないケースに対応）
                        if self._classifier:
                            # 二つ名対応（2026-11-26）: 「ゆけ」の後ろの候補を前から分類し、
                            # 最初にポケモンと判定できたもの（＝種族名）だけを採用する
                            for cands in _extract_yuke_candidates(pre_ocr_texts):
                                for cand in cands:
                                    r3 = self._classifier.classify(cand)
                                    if r3 and r3.category == CATEGORY_POKEMON and r3.score >= 80:
                                        if r3.canonical_ja not in self._pre_battle_player:
                                            self._pre_battle_player.append(r3.canonical_ja)
                                            log.info("[事前検出] 自分 %s（ゆけっ！検出）", r3.canonical_ja)
                                        break

                    # ── フェーズ分類 + イベント検知 ─────────────────────────
                    event_type = self._phase_classifier.detect(ocr_results)

                    # battle_end はバトル中のみ有効（バトル未開始時の成績更新画面等を誤検知しない）
                    if event_type == "battle_end" and not self._battle_active:
                        log.debug("battle_end を検知したがバトル未開始のためスキップ")
                        event_type = None

                    # 降参のWIN/LOSE待機中はフェーズ経路のbattle_endを抑止（二重発行防止・
                    # 発行は上の「降参終了のWIN/LOSE画面待ち」ブロックが担当する）
                    if (event_type == "battle_end"
                            and self._end_screen_pending_deadline is not None):
                        log.debug("battle_end を検知したが降参のWIN/LOSE待機中のためスキップ")
                        event_type = None

                    # battle_end 後クールダウン中は battle_start をブロック
                    # （リザルト画面・ロビー画面の command_select 誤検知対策）
                    if (event_type == "battle_start"
                            and self._last_battle_end_time > 0
                            and self._now() - self._last_battle_end_time < self._BATTLE_START_COOLDOWN):
                        remaining = self._BATTLE_START_COOLDOWN - (self._now() - self._last_battle_end_time)
                        log.debug(f"battle_end 後クールダウン中のため battle_start をスキップ (残り {remaining:.1f}s)")
                        event_type = None

                    # フェーズ確定後にボール検出を補完（YOLO検出時点では_prev_phaseが未更新のため）
                    if self._phase_classifier._prev_phase == "command_select":
                        if not self._last_ball_yolo or self._last_ball_yolo.player_balls.total == 0:
                            ball_state = self._yolo.detect_balls(frame, conf=0.05)
                            if ball_state.player_balls.total > 0 or ball_state.opponent_balls.total > 0:
                                self._last_ball_yolo = ball_state
                                log.debug(f"[YOLO/balls] フェーズ確定後に検出: {ball_state.summary()}")

                    # ── 通信待機中が消えた時点で密集OCRを先に始める（2026-12-12）──────────
                    # move_used は通信待機中が消えてから退出猶予3秒後に確定するため、そこから
                    # 密集OCRを始めるとターン最初のメッセージ（まもる・ねこだまし等の先制技、
                    # メガシンカ、いちばん速いポケモンの技）は全体OCRがたまたま当たった時しか
                    # 読めなかった（実機16-56-13のT3ハイパーボイス・回すたびに読めたり逃したり）。
                    # 相手を見るパネル等でバッジが隠れただけのケースでは始めず、早めに始めた後で
                    # 通信待機中が再び見えたら止める。
                    _clf = self._phase_classifier
                    if self._battle_active and event_type != "move_used":
                        _texts_now = {r["text"] for r in ocr_results if r["confidence"] >= 0.4}
                        if (_clf.comm_exit_pending and self._dense_scan_remaining <= 0
                                and not BattlePhaseClassifier._is_info_panel(_texts_now)):
                            self._dense_scan_start_turn = self._battle_tracker.game_turn
                            self._dense_scan_remaining = 9999
                            self._dense_scan_early = True
                            log.info("[密集OCR] 通信待機中が消えた → 密集OCRを先に開始（T%s）",
                                     self._dense_scan_start_turn)
                        elif (self._dense_scan_early and _clf._comm_active
                                and not _clf.comm_exit_pending):
                            self._dense_scan_remaining = 0
                            self._dense_scan_start_turn = None
                            self._dense_scan_early = False
                            log.info("[密集OCR] 通信待機中が再表示 → 先に始めた密集OCRを停止")

                    if event_type:
                        # move_used 検知時は品質チェック結果に関わらず dense scan を即起動する。
                        # オンライン対戦では move_used 直後に「通信中」（OCR 1件）となり品質チェックを
                        # 通過しないことが多いが、通信完了後のバトルメッセージ（てだすけ等）を
                        # 取りこぼさないために dense scan は必ず開始する。
                        if event_type == "move_used" and self._battle_active:
                            # 通信待機中終了 = 全コマンド確定。この時点の game_turn を起点として記録する。
                            # communication→unknown 遷移は1ターンに1回のみなので、常に上書き更新する。
                            self._dense_scan_start_turn = self._battle_tracker.game_turn
                            log.debug("[密集OCR] move_used 検知 → 起点ターン T%s を記録", self._dense_scan_start_turn)
                            # turn_start が来るまでdense scanを継続する（フレーム数で打ち切らない）。
                            # ダブルバトルではバトルアニメーションが2分を超えることがあり、
                            # 90フレーム（約54秒）では技テキストを取りこぼす。
                            self._dense_scan_remaining = 9999
                            self._dense_scan_early = False
                            log.debug("[密集OCR] move_used 検知 → dense scan 開始（turn_startまで継続）")

                        # turn_start / battle_start / battle_end: dense scan を停止する。
                        # これらのイベントはコマンド入力画面への遷移を示すため、
                        # バトルメッセージが消えており dense scan を継続しても意味がない。
                        if event_type in ("turn_start", "battle_start", "battle_end") and self._dense_scan_remaining > 0:
                            self._dense_scan_remaining = 0
                            self._dense_scan_start_turn = None
                            self._dense_scan_early = False
                            log.debug("[密集OCR] %s 検知 → dense scan 停止", event_type)

                        # ターンカウント前の品質チェック
                        # OCR 件数不足 or バトル外画面の場合はカウントも実況もスキップ
                        if event_type != "battle_end" and (
                            len(ocr_results) < 2 or not _is_battle_screen(ocr_results)
                        ):
                            log.info(
                                f"OCR 品質不足（{len(ocr_results)} 件）またはバトル外 → "
                                f"イベント '{event_type}' をスキップ（ターン未カウント）"
                            )
                            # ── faint早期フラッシュ: OCR品質不足でもmove_usedが来たら即送信 ──
                            # 「ゆけつ！」アニメーション中（OCR 0件）や通信中（1件）で
                            # move_used がスキップされると、15秒デバウンスで次の機会も
                            # 通らず 75秒タイムアウトまで待ってしまう問題を防ぐ。
                            if (event_type == "move_used"
                                    and self._pending_faint_state is not None):
                                elapsed = self._now() - self._pending_faint_time
                                log.info(
                                    "[faint早期フラッシュ] OCR品質不足だがmove_usedが来たので"
                                    "保留faintを単独送信 (%.1f秒後)", elapsed
                                )
                                self._flush_pending_faint()
                                self._pending_faint_state = None
                                self._pending_faint_battle_context = None
                                self._pending_faint_frame = None
                        else:
                            # ── 降参終了の保留（フェーズ遷移経路・2026-08-15）──────
                            # 「降参が選ばれました」テキスト由来のbattle_endは勝敗情報を
                            # 持たない。YOLO終了画面経路（2026-08-14修正済み）と同様に
                            # 即発行せず、後続の「勝負に勝った/負けた」テキスト or
                            # WIN/LOSE画面を待ってから発行する（実機2026-08-14_20-46-44で
                            # この経路が先に発火し、battle_result未検出のまま実況が
                            # 気絶による全滅と捏造した実例を確認）。
                            if event_type == "battle_end":
                                _be_joined = "".join(r["text"] for r in ocr_results)
                                if _is_surrender_text(_be_joined):
                                    self._battle_surrendered = True
                                    if (self._battle_result is None
                                            and _detect_battle_result(_be_joined) is None):
                                        turn += 1
                                        log.info(
                                            f"[フェーズ] battle_end検知（降参・勝敗未確定）→ "
                                            f"WIN/LOSE画面を最大{self._END_SCREEN_WIN_LOSE_TIMEOUT:.0f}秒待機")
                                        self._end_screen_pending_turn = turn
                                        self._end_screen_pending_deadline = (
                                            self._now() + self._END_SCREEN_WIN_LOSE_TIMEOUT)
                                        continue
                            turn += 1
                            log.info(f"[ターン {turn}] イベント検知 (diff={diff_score:.1f}, type={event_type}, phase={self._phase_classifier._prev_phase})")
                            self._phase_classifier.set_processing(True)
                            try:
                                self._process_event(frame, yolo_state, ocr_results, event_type, turn)
                            finally:
                                self._phase_classifier.set_processing(False)
                                # turn_start はリセットしない: _prev_phase=command_select を保持することで
                                # 次のOCRで再び unknown→command_select が起きて多重発火するのを防ぐ
                                # また command_select→other で move_used が正しく検知されるようになる
                                if event_type != "turn_start":
                                    self._phase_classifier.reset_after_processing(event_type)

                # ── 密集メッセージROIスキャン（move_used後の高速テキスト取りこぼし対策）──
                # move_used 後の技名テキストは < 1秒で消えることがある（まもるで防がれた場合など）。
                # diff_changed に依存せず毎フレーム実行し、メッセージボックスROIのみをスキャンする。
                if self._battle_active and self._dense_scan_remaining > 0:
                    # 通信中フレームは dense scan を一時停止（フレームカウントを消費しない）
                    if any("通信中" in r["text"] for r in ocr_results):
                        pass  # 通信中はスキップ
                    else:
                        self._dense_scan_remaining -= 1
                        if self._dense_scan_remaining <= 0:
                            self._dense_scan_start_turn = None
                            log.debug("[密集OCR] dense scan 終了 → 起点ターンをリセット")
                    _D_Y1 = BattleMessageParser.MSG_Y_MIN   # 740
                    _D_Y2 = BattleMessageParser.MSG_Y_MAX   # 930
                    _D_X2 = BattleMessageParser.MSG_X_MAX   # 1150
                    msg_roi = frame[_D_Y1:_D_Y2, 0:_D_X2]
                    dense_raw = run_ocr(self._reader, msg_roi, preprocess_dense=True)
                    # bbox y座標をオリジナルフレーム座標系にオフセット補正
                    # （preprocess_dense=True 時のbboxはすでにオリジナルスケールに戻されている）
                    dense_results = [
                        {
                            "text": r["text"],
                            "confidence": r["confidence"],
                            "bbox": [[pt[0], pt[1] + _D_Y1] for pt in r["bbox"]],
                        }
                        for r in dense_raw
                    ]
                    dense_texts = [r["text"] for r in dense_results if r["confidence"] >= 0.4]
                    if dense_texts:
                        log.info("[密集OCR] %s", " / ".join(dense_texts[:10]))
                        self._update_move_log(dense_results, frame=frame)
                        self._update_move_effectiveness(dense_results)
                        self._update_protect_history(dense_results)
                        self._update_miss_history(dense_results)
                        self._update_flinch_history(dense_results)
                        self._update_luck_events(dense_results)
                        self._update_battle_conditions(dense_results)
                        self._update_mega_evolution(dense_results, frame=frame)

                self._prev_yolo = yolo_state

                if _is_video:
                    # 動画モード: 密集スキャン中はフレームスキップを 1/5 に縮小して技名テキストを取りこぼさない
                    if self._dense_scan_remaining > 0:
                        _video_frame_pos += max(1, _video_frame_skip // 5)
                    else:
                        _video_frame_pos += _video_frame_skip
                    cap.set(cv2.CAP_PROP_POS_FRAMES, _video_frame_pos)
                else:
                    # ライブモード: 密集スキャン中はsleepを短縮（0.1s = 10fps相当）
                    elapsed = time.perf_counter() - loop_start
                    if self._dense_scan_remaining > 0:
                        time.sleep(max(0.0, 0.1 - elapsed))
                    else:
                        time.sleep(max(0.0, self._interval - elapsed))

        except KeyboardInterrupt:
            log.info(f"終了します（総ターン数: {turn}）")
            # 動画を最後までスキャンせずに止めた（2026-12-09）。途中までのデータで
            # 戦況DBの同じ試合の行を上書きしないよう、後付け生成側で記録を止める
            if self._video_path:
                self._scan_interrupted = True
        finally:
            cap.release()
            # 保留中のbattle_startがあれば安全弁として最終戦況で確定させる
            # （通常は次のイベントで即座に確定するが、battle_start直後に動画が
            # 終わるような極端なケースでも実況を取りこぼさないための保険）。
            if self._pending_battle_start_time is not None:
                self._flush_pending_battle_start(self._battle_tracker.to_context())
            # 動画モードの後付け実況生成（ADR-009追記）: スキャン完了後にまとめて
            # 実況文を生成する。画像は使わず、スキャン中に蓄積した構造化データのみを根拠にする。
            if self._posthoc_mode and self._pending_render_events:
                self._read_match_rating()
                self._save_scan_cache()
                self._generate_posthoc_commentary()
            # レンダリング素材出力のサマリー（音声合成スレッドの完了を待ってから集計）
            if getattr(self, "_record_only", False):
                if getattr(self, "_scan_interrupted", False):
                    log.warning("[DB記録のみ] 途中で止めたため戦況DBは変更していません"
                                "（この動画はもう一度最後まで回してください）")
                elif self._video_path:
                    match_id = Path(self._video_path).stem
                    log.info("[DB記録のみ] 完了: match_id=%s %d行（勝敗: %s）→ %s",
                             match_id,
                             count_match_situations(match_id, db_path=self._situation_db_path),
                             getattr(self, "_battle_result", None) or "未検出",
                             self._situation_db_path)
            elif self._render_sink is not None:
                if self._speech_thread is not None:
                    self._speech_thread.join(timeout=30)
                saved = self._render_sink.count
                if saved > 0:
                    log.info("[レンダ] 素材出力完了: %d 件 → %s", saved, self._render_sink.out_dir)
                    if self._tts is None:
                        log.info("[レンダ] 音声はまだ合成していません。次にパス1.2を実行してください: "
                                 "scripts/synthesize_tts.py %s（要 GPT-SoVITSサーバー）",
                                 self._render_sink.out_dir)
                else:
                    log.warning("[レンダ] ⚠ 実況素材が 1 件も保存されていません。"
                                "音声合成エンジン（--tts）の起動と Bedrock（--ec2-url）の設定を確認してください。")
            # self._generate_battle_template()  # 手動で scripts/generate_battle_template.py を使うため無効化

    # def _generate_battle_template(self) -> None:
    #     """終了時にログから対戦記録ひな型を自動生成する。"""
    #     try:
    #         import sys as _sys
    #         scripts_dir = Path(__file__).parent.parent / "scripts"
    #         if str(scripts_dir) not in _sys.path:
    #             _sys.path.insert(0, str(scripts_dir))
    #         from generate_battle_template import parse_log, format_template  # type: ignore
    #
    #         result = parse_log(log_file_path)
    #         output = format_template(result)
    #
    #         records_dir = Path("records")
    #         records_dir.mkdir(exist_ok=True)
    #         out_path = records_dir / f"{log_file_path.stem}.txt"
    #         out_path.write_text(output, encoding="utf-8")
    #         log.info(f"対戦記録ひな型を出力しました: {out_path}")
    #     except Exception as e:
    #         log.warning(f"対戦記録ひな型の生成に失敗しました: {e}")

    def _process_event(
        self,
        frame: np.ndarray | None,
        yolo_state: BattleState | None,
        ocr_results: list[dict],
        event_type: str,
        turn: int,
    ) -> None:
        """イベント発生時の一連の処理（game_state 構築 → Phi-3 / Bedrock → VOICEVOX → 再生）。"""
        log.debug(f"OCR: {len(ocr_results)} 件")

        # ── ターン開始イベント: ゲームターンカウントのみ（実況は不要）────────
        if event_type == "turn_start":
            if self._skip_next_turn_start:
                # faint統合でgame_turnを繰り上げ済み。直後のturn_startはスキップして二重加算を防ぐ。
                log.info(f"[ターン] turn_start スキップ（faint統合繰り上げ済み・T{self._battle_tracker.game_turn} 維持）")
                self._skip_next_turn_start = False
            else:
                self._battle_tracker.game_turn += 1
                self._battle_tracker.record_turn_snapshot()
                log.info(f"[ターン] T{self._battle_tracker.game_turn} 開始")
            # 保留中のfaintがあれば単独Bedrock送信でフラッシュ（2026-08-15:
            # 従来は75秒タイムアウト超過時のみで、タイムアウト前にturn_startが来ると
            # 保留を持ち越し→次ターンのmove_usedに統合され、47秒遅れ＋交代と混同した
            # 実況になった（実機2026-08-14_20-46-44 #14「メタグロスは耐えきれず交代」）。
            # turn_startが来た＝気絶したターンは終わっているので、ターンをまたぐ統合は
            # やめて即フラッシュする。event_timeは検知時刻を使うため配置は正確）
            if self._pending_faint_state is not None:
                log.info("[faintフラッシュ] turn_start到達 → 保留faintを単独送信")
                self._flush_pending_faint()
            return

        # ── バトル外画面はスキップ（battle_end は終了画面なので除外しない）────
        if event_type != "battle_end" and not _is_battle_screen(ocr_results):
            log.debug("バトル外の画面を検知 → スキップ")
            return

        # OCR 件数が少なすぎる場合はスキップ（battle_end は例外）
        if event_type != "battle_end" and len(ocr_results) < 2:
            log.info(f"OCR 件数が少なすぎる（{len(ocr_results)} 件）→ スキップ")
            return

        # ── game_state 構築 ───────────────────────────────────────────────────
        # イベント時は animation 中でボールが映らないため、最後にボールが見えたフレームの結果を優先する
        # frame/yolo_state が None の場合（動画末尾フォールバック）は空の BattleState を使う
        if yolo_state is None:
            yolo_state = BattleState()
        ball_yolo = self._last_ball_yolo if self._last_ball_yolo else yolo_state
        # ボール数は最新の確認済み値で yolo_state を上書き（ログと実況に反映）
        yolo_state.player_balls   = ball_yolo.player_balls
        yolo_state.opponent_balls = ball_yolo.opponent_balls
        game_state = _build_game_state(ocr_results, yolo_state, event_type, ball_yolo, self._classifier,
                                       ability_msg=self._last_ability_msg)
        log.info(f"[状態] {yolo_state.summary()} | OCR: {game_state['ocr_text']}")
        log.info(f"[構造化] HP={game_state['hp_values']} | 自分={game_state['name_candidates_player']} | 相手={game_state['name_candidates_opponent']}")
        _save_ocr_debug_image(frame, ocr_results, turn)

        # ── 戦況トラッカー更新 ────────────────────────────────────────────────
        if event_type == "battle_start":
            # バトル開始: トラッカーをリセットしてアクティブ化
            self._reset_battle_state()
            log.info("[戦況] バトル開始 → トラッカーリセット")
            # バトル開始前にキャッシュした相手ポケモンを登録
            for name in self._pre_battle_opponent:
                self._battle_tracker.register_opponent_on_field(name)
            self._pre_battle_opponent.clear()
            # バトル開始前にキャッシュした自分ポケモンを登録（ゆけっ！検出分）
            for name in self._pre_battle_player:
                self._battle_tracker.mark_on_field_by_name(name)
            self._pre_battle_player.clear()
            # battle_start直前のメッセージ由来繰り出しをリセット後のトラッカーに引き継ぐ
            # （実機: 相手ロトム/オオニューラが登録7秒後のリセットで消滅し、以降
            #   保留どまり→opponent_faintが帰属先なしで消えていた）
            now = self._now()
            for ts, side, name in self._recent_sendouts:
                if now - ts > self._SENDOUT_CARRYOVER_SEC:
                    continue
                if side == "opponent":
                    self._battle_tracker.register_opponent_on_field(name)
                else:
                    self._battle_tracker.mark_on_field_by_name(name)
            self._recent_sendouts.clear()
            self._log_starting_lineup()
            self._start_first_turn()

        # battle_start が OCR品質不足でスキップされた場合のフォールバック
        # バトルイベントが来た時点でアクティブ化（遅延起動）。
        # トラッカーは battle_start と同様にリセットする: 以前は既存情報保持のまま
        # 起動していたため、battle_end→battle_start 間の遅延起動が前試合ロスターの
        # まま走り、新試合の繰り出しで eviction 連発していた（実機 08-15-22 で
        # 目撃53回のフラエッテまで削除・自己修復まで約21秒の表示汚染）
        if not self._battle_active and event_type in {"move_used", "faint", "switch"}:
            log.warning("[戦況] battle_start 未検知 → バトルをアクティブ化（遅延起動・前試合ロスターをクリア）")
            self._reset_battle_state()
            # 事前キャッシュが残っていれば登録（battle_start スキップで未登録のケース）
            if self._pre_battle_opponent:
                for name in self._pre_battle_opponent:
                    self._battle_tracker.register_opponent_on_field(name)
                    log.info("[戦況] 遅延登録: 相手 %s（battle_start フォールバック）", name)
                self._pre_battle_opponent.clear()
            if self._pre_battle_player:
                for name in self._pre_battle_player:
                    self._battle_tracker.mark_on_field_by_name(name)
                    log.info("[戦況] 遅延登録: 自分 %s（battle_start フォールバック）", name)
                self._pre_battle_player.clear()
            self._log_starting_lineup()
            self._start_first_turn()

        faint_side: str | None = None
        inferred_faints: list[str] = []
        if self._battle_active:
            prev_fainted = self._battle_tracker.fainted_names()
            # 2026-08-28新設: 「curr_fainted - prev_fainted」（直前イベントとの差分）ではなく
            # 「curr_fainted - pre_announced_faints」（生涯の実況済み累積との差分）を
            # faintイベント用に別途使うため、_track_new_faintsが_announced_faintsを
            # 更新する前の状態をここで退避する（下記コメント参照）。
            pre_announced_faints = set(self._announced_faints)
            self._battle_tracker.update(game_state, event_type)
            curr_fainted = self._battle_tracker.fainted_names()
            if event_type == "faint":
                faint_side = self._battle_tracker.diff_fainted_side(
                    prev_fainted, curr_fainted)
            inferred_faints = self._track_new_faints(prev_fainted, curr_fainted, event_type)
            # 気絶確定ヒント（2026-08-20新設）: faint/switch経由でない任意のイベント
            # （典型例はbattle_end）の処理中にポケモンのひんしがボール数推定等で
            # 新規に確定した場合、会話履歴頼みの推測に任せず対象名を直接注入する。
            # 実機renders/2026-08-18_22-24-52で発覚——ボール数推定の確定が実際の
            # 気絶（画面上の「たおれた」表示）より数十秒遅れることがあり、battle_end
            # 処理時に初めてペリッパー・ブリジュラス両方の確定が同時に起きた際、
            # 会話履歴の直近の名前（47秒前に既に実況済みのペリッパー）をそのまま
            # 踏襲し、実際に試合を終わらせたブリジュラスの名前が一切出てこなかった。
            #
            # 2026-08-28修正（1回目・不十分だった）: 従来は直接のfaintイベント
            # （event_type=="faint"）を対象外にしていた（OCRの「たおれた」テキストから
            # 既に正しく対象を特定できている前提）。実機2026-08-28_21-52-34のターン1で
            # 反証: 自分側の場に2匹（ガブリアス・リザードン）が同時に相手の範囲技を受け、
            # 実際に落ちたのはリザードンなのにLLMが「ガブリアスが落ちてしまいました」と
            # 誤った種族名で実況した。そこでfaintイベントにも同じcurr_fainted-prev_fainted
            # 方式でfaint_focusを注入したが、これは効果ゼロだった——ログに
            # [気絶確定ヒント]が一度も出力されず、パス1を再実行しても同じ誤りが再発した。
            #
            # 2026-08-28修正（2回目・原因判明）: _track_new_faintsのdocstringが
            # 明記する通り、「たおれた」メッセージ由来の気絶確定は_process_eventの
            # 呼び出しの合間＝フレーム処理中に起きる。そのためprev_fainted
            # （このイベント処理の冒頭で読んだfainted_names()）には、直前のフレーム
            # 処理で既に確定していたリザードンの気絶が最初から含まれてしまっており、
            # curr_fainted - prev_fainted は常に空集合になっていた（1回目の修正が
            # 効かなかった直接の原因）。faintイベントについては
            # curr_fainted - pre_announced_faints（このPipelineインスタンスが生涯で
            # 実況済みとして登録した名前の累積集合との差分）を使う。こちらは
            # フレーム処理中に確定した分も正しく「まだ実況していない新情報」として
            # 拾える（_track_new_faintsが「現在の気絶−実況済み」方式を採用している
            # のと同じ理由）。非faintイベントは従来の実績があるためprev_fainted方式のまま
            # 変更しない（挙動を不必要に変えるリスクを避ける）。
            if event_type == "faint":
                # 2026-09-07修正: _announced_faintsが(陣営, 名前)タプル化されたため、
                # 陣営ごとに名前だけ取り出してから差分を取る（同名ミラー対策）
                pre_announced_player = {n for s, n in pre_announced_faints if s == "player"}
                pre_announced_opponent = {n for s, n in pre_announced_faints if s == "opponent"}
                new_player = sorted(curr_fainted[0] - pre_announced_player)
                new_opponent = sorted(curr_fainted[1] - pre_announced_opponent)
            else:
                new_player = sorted(curr_fainted[0] - prev_fainted[0])
                new_opponent = sorted(curr_fainted[1] - prev_fainted[1])
            if new_player or new_opponent:
                parts = []
                if new_player:
                    parts.append("自分の" + "と".join(new_player))
                if new_opponent:
                    parts.append("相手の" + "と".join(new_opponent))
                game_state = dict(game_state)
                game_state["faint_focus"] = "と".join(parts)
                log.info("[気絶確定ヒント] event_type=%s %s", event_type, game_state["faint_focus"])

        battle_context = self._battle_tracker.to_context()
        if getattr(self, "_team_preview_hint", ""):
            battle_context["team_preview_hint"] = self._team_preview_hint
        type_hint = self._compute_type_hint()
        if type_hint:
            battle_context["type_hint"] = type_hint
        if getattr(self, "_last_type_hint_candidates", None):
            battle_context["_type_hint_candidates"] = self._last_type_hint_candidates
        if getattr(self, "_classifier", None) is not None:
            move_effect_hint = self._latest_move_effect_hint(self._classifier)
            if move_effect_hint:
                battle_context["move_effect_hint"] = move_effect_hint
            move_range_hint = self._latest_move_target_type(self._classifier)
            if move_range_hint:
                battle_context["move_range_hint"] = move_range_hint
        condition_hint = self._compute_condition_hint(battle_context)
        if condition_hint:
            battle_context["condition_hint"] = condition_hint
        if event_type == "faint":
            battle_context["faint_side"] = faint_side

        # 保留中のbattle_startがあれば、今のイベントより先に（＝時刻順を保って）
        # 現在の戦況で実況を確定させる。次のイベントまで待てば大抵は味方2匹目の
        # 登録が間に合っているため、ここでのbattle_contextを使う。
        if event_type != "battle_start" and self._pending_battle_start_time is not None:
            self._flush_pending_battle_start(battle_context)

        # レンダーモード: イベント処理後の戦況をパネル用に記録（v2b）
        self._record_panel_state()
        log.info(
            "[戦況] T%s(G%s) 場(自)=%s | 場(相)=%s",
            self._battle_tracker.turn,
            self._battle_tracker.game_turn,
            battle_context["player_field"],
            battle_context["opponent_field"],
        )
        log.info(
            "[戦況] 控え(自)=%s | 控え(相)=%s",
            battle_context["player_bench"],
            battle_context["opponent_bench"],
        )

        # ── 気絶実況の合成（ボール数推定で新規確定した相手の気絶）──────────────
        # 現行イベントの実況より先にディスパッチし、時系列順（気絶→現行イベント）を保つ
        if inferred_faints:
            # inferred_faintsは元々 (side, name) のタプルリストなのでそのまま登録できる
            self._announced_faints.update(inferred_faints)
            self._dispatch_faint_inferred(inferred_faints, frame, game_state, battle_context,
                                           event_type)

        # ── Bedrock Vision（バトル中のみ・対象イベントのみ・EC2 URL が設定されている場合）──
        # _battle_active = False の間（選出画面等）は Bedrock を呼ばない
        attempt_bedrock = bool(self._ec2_url and event_type in BEDROCK_EVENTS and self._battle_active)
        if attempt_bedrock:
            # ── faint保留: 即送信せず次のmove_usedと統合するため保留する ──
            if event_type == "faint":
                # 通常のfaintイベント（OCRの「0%/たおれた」テキスト検知）を記録
                # （2026-08-16・気絶の二重実況対策用）。この時点ではトラッカー内部の
                # ひんしフラグがまだ確定していないことがある（コマンド画面外だと
                # HPスロット代入がゲートされ、ボールカウント確定はさらに後になる
                # ため）ので、_track_new_faintsのdiffだけでは「実況済み」を把握
                # できない。下の合成キャッチアップ（_dispatch_faint_inferred）が
                # 数秒〜数十秒後に「まだ実況していない」と誤認して同じ気絶を
                # 再実況する事故があった（実機2026-08-14_20-52-59: ブリジュラスが
                # 363.5秒→381.8秒の2回実況された）。
                self._last_faint_event_seen_time = self._now()
                # 未処理の保留faintが残っていれば先にフラッシュする（2026-08-15:
                # 従来は無条件に上書きしており、連続faintで前の気絶実況が消滅した。
                # 実機2026-08-14_20-46-44: コノヨザルの保留faintがペリッパーの
                # faintイベントで上書きされ実況されなかった）
                if self._pending_faint_state is not None:
                    log.info("[faintフラッシュ] 新しいfaint検知 → 未処理の保留faintを先に送信（上書き消滅防止）")
                    self._flush_pending_faint()
                log.info("[faint保留] Bedrock送信を保留（次のmove_usedで統合予定）")
                self._pending_faint_state = game_state
                self._pending_faint_battle_context = battle_context
                self._pending_faint_frame = frame
                self._pending_faint_time = self._now()
                self._pending_faint_game_turn = self._battle_tracker.game_turn
                # 実況・VOICEVOX もスキップして終了（戦況更新は済み）
                return

            # ── battle_endで保留中のfaintがあれば先にフラッシュ ──
            # （2026-08-15: 未フラッシュのままスキャン終了すると気絶実況が消滅する。
            # 実機2026-08-14_20-46-44: ペリッパーの保留faintがbattle_endで消滅した。
            # event_timeは検知時刻を使うため時系列順も保たれる）
            if event_type == "battle_end" and self._pending_faint_state is not None:
                log.info("[faintフラッシュ] battle_end検知 → 保留faintを先に送信")
                self._flush_pending_faint()

            # ── move_usedで保留中のfaint情報があれば統合 ──
            if event_type == "move_used" and self._pending_faint_state is not None:
                elapsed = self._now() - self._pending_faint_time
                if elapsed < self._FAINT_PENDING_TIMEOUT:
                    log.info("[faint統合] 保留faint(%.1f秒前)をmove_usedに統合", elapsed)
                    # turn_start がデバウンスで飛ばされた場合のみ繰り上げが必要。
                    # 保留時点から game_turn が変わっていなければ turn_start 未発火 → 繰り上げる。
                    # 既に turn_start が来て game_turn が進んでいれば繰り上げ不要。
                    if self._battle_tracker.game_turn == self._pending_faint_game_turn:
                        self._battle_tracker.game_turn += 1
                        log.info(f"[ターン] T{self._battle_tracker.game_turn} 開始（faint統合による繰り上げ）")
                        self._skip_next_turn_start = True  # 直後のturn_startによる二重加算を防ぐ
                        # 天候/壁/トリックルーム/おいかぜの残りターンはgame_turn基準で
                        # 計算されるため、繰り上げ後の値で再計算しないと「ターンを
                        # またいだのに前のターンの残りターン数のまま」になる
                        # （2026-08-20修正: renders/2026-08-18_22-24-52の実機検証で発覚
                        # ——ジャラランガの気絶→おいかぜ失効→ゲンガー交代、の順で実
                        # ゲームは進んでいたのに、この交代の実況は上でbattle_context
                        # 構築時点＝ターン繰り上げ前に固定計算した「おいかぜあと1ターン」
                        # のまま失効前の情報を使ってしまっていた）。
                        self._refresh_condition_hint(battle_context)
                    else:
                        log.info(
                            f"[faint統合] turn_start 済み (T{self._battle_tracker.game_turn}) → "
                            "ターン繰り上げスキップ"
                        )
                    # 保留faintの戦況を「直前の気絶情報」としてgame_stateに追加
                    pending_ctx = self._pending_faint_battle_context or {}
                    game_state = dict(game_state)
                    game_state["faint_context"] = (
                        f"場(自)={pending_ctx.get('player_field','')} | "
                        f"場(相)={pending_ctx.get('opponent_field','')}"
                    )
                    # 改善ロードマップ③（表情連動）用: 保留faintのfaint_sideを統合先の
                    # move_usedのbattle_contextにも引き継ぐ（そのままだとmanifest.jsonlの
                    # contextにfaint_sideが載らず表情連動が発火しないバグがあった）
                    if "faint_side" in pending_ctx:
                        battle_context["faint_side"] = pending_ctx["faint_side"]
                else:
                    # タイムアウト: 先に単独送信してからmove_usedを処理
                    log.info("[faint統合] タイムアウト(%.1f秒) → 先にフラッシュ", elapsed)
                    self._flush_pending_faint()
                self._pending_faint_state = None
                self._pending_faint_battle_context = None
                self._pending_faint_frame = None

        # ── 勝敗検出（battle_endのみ）─────────────────────────────────────────
        # OCRテキストから「勝負に勝った/負けた」を拾い、battle_endイベントの
        # game_stateにのみ注入する（それ以前のイベントに混ぜるとネタバレになる）。
        # 後付け生成はこのgame_stateをそのままバッファするため、ライブ・動画
        # モード共通でこの1箇所で済む。
        if event_type == "battle_end":
            if self._battle_result is None:
                self._battle_result = _detect_battle_result(game_state.get("ocr_text", ""))
            if not self._battle_surrendered and _is_surrender_text(game_state.get("ocr_text", "")):
                self._battle_surrendered = True
            if self._battle_result or self._battle_surrendered:
                game_state = dict(game_state)
            if self._battle_result:
                game_state["battle_result"] = self._battle_result
                log.info("[戦況] 勝敗検出: %s", self._battle_result)
                # 改善ロードマップ③（表情連動）用: manifest.jsonlのcontextにも
                # 載せ、VMC操作スクリプトが勝ち=喜び／負け=哀しみを選び分けられるようにする
                battle_context["battle_result"] = self._battle_result
            if self._battle_surrendered:
                # 降参による決着（2026-08-15）: 実況が「〜が倒れて全滅」等の気絶を
                # 捏造しないよう、プロンプト・manifest.jsonlの両方に明示する
                game_state["battle_surrendered"] = True
                battle_context["battle_surrendered"] = True
                log.info("[戦況] 降参による決着を記録")

        # ── 実況文の生成・再生（ライブ）／後付け生成用バッファへの追加（動画モード）──
        # event_time はこのハンドラが処理中のフレームの動画内時刻（同期実行なので
        # _now() はイベント検知時点と同値）
        if event_type == "battle_start" and self._battle_start_roster_incomplete():
            log.info("[戦況] battle_start: 場のポケモン数が左右で不揃い → "
                     "実況を保留し次のイベントまで登録を待つ")
            self._pending_battle_start_time = self._now()
            self._pending_battle_start_frame = frame
            self._pending_battle_start_game_state = game_state
            self._pending_battle_start_move_log = self._move_log_display(5)
            self._pending_battle_start_attempt_bedrock = attempt_bedrock
        else:
            self._dispatch_commentary(event_type, frame, game_state, battle_context,
                                       self._move_log_display(5), attempt_bedrock)

        # バトル終了後にアクティブフラグをリセット（Bedrock呼び出し後）
        if event_type == "battle_end":
            self._battle_active = False
            self._last_battle_end_time = self._now()
            self._pre_battle_opponent.clear()
            self._pre_battle_player.clear()
            self._recent_sendouts.clear()  # 前試合の繰り出しを次試合に引き継がない
            log.info("[戦況] バトル終了 → トラッカー非アクティブ化")

        # デバッグ用スクリーンショット保存。動画末尾で合成するbattle_endはframe=Noneで
        # 呼ばれるので保存しない（cv2.imwriteは空画像で例外を投げる。2026-11-26までは
        # run()のfinally（後付け生成・レンダサマリー）は走ったあと、最後に例外で異常終了していた）
        if frame is not None:
            debug_dir = Path("debug")
            debug_dir.mkdir(exist_ok=True)
            cv2.imwrite(str(debug_dir / f"pipeline_turn_{turn:03d}.png"), frame)

    def _dispatch_commentary(
        self,
        event_type: str,
        frame: "np.ndarray | None",
        game_state: dict,
        battle_context: dict | None,
        move_log: list[str],
        attempt_bedrock: bool,
        event_time: float | None = None,
    ) -> None:
        """実況文を決定して再生する（ライブ）か、後付け生成用にバッファする（動画モード）。

        動画モード＋素材出力時（``self._posthoc_mode``）は、Bedrock/Phi-3の呼び出しを
        一切ここでは行わず、``run()``完了後にまとめて生成する（ADR-009追記）。
        ライブモードでは従来どおりこの場でBedrock Visionを呼び、即座に再生する。
        """
        if self._posthoc_mode:
            self._pending_render_events.append({
                "event_time": event_time if event_time is not None else self._now(),
                "event_type": event_type,
                "game_state": game_state,
                "battle_context": battle_context,
                "move_log": move_log,
                "render_context": self._render_context(battle_context),
            })
            return

        bedrock_commentary: str | None = None
        bedrock_analysis: str | None = None
        if attempt_bedrock:
            log.debug("Bedrock Vision 呼び出し中...")
            if self._move_log:
                log.debug(f"[技ログ] {' / '.join(self._move_log[-5:])}")
            t0 = time.perf_counter()
            bedrock_commentary, bedrock_analysis = _call_bedrock_vision(
                self._ec2_url, frame, game_state, event_type,
                self._commentary_history, battle_context, self._classifier, move_log,
                persona=self._persona,
            )
            if bedrock_commentary:
                log.info(f"Bedrock 完了 ({time.perf_counter()-t0:.2f}s): 「{bedrock_commentary}」")

        # Bedrock が実況文を返してくれた場合はそれを優先（Phi-3 スキップ）
        if bedrock_commentary:
            commentary = _clean_commentary(bedrock_commentary)
            log.info(f"Bedrock 実況文を使用: 「{commentary}」")
        else:
            # フォールバック: Phi-3 で生成
            phi3_context = bedrock_analysis or game_state["ocr_text"]
            log.debug("Phi-3 実況文生成中（フォールバック）...")
            t0 = time.perf_counter()
            try:
                commentary = self._phi3.generate_commentary(
                    game_state, bedrock_analysis=phi3_context, battle_context=battle_context)
                commentary = _clean_commentary(commentary)
                log.info(f"Phi-3 実況文生成完了 ({time.perf_counter()-t0:.2f}s): 「{commentary}」")
            except requests.exceptions.ConnectionError:
                log.error("Ollama が起動していません。`ollama serve` を実行してください。")
                return
            except Exception as e:
                log.error(f"Phi-3 エラー: {e}")
                return

        if not commentary:
            log.warning("実況文が空のためスキップ")
            return

        # 保留・困惑応答は「AIグリッチ」定型文に差し替える（VOICEVOX合成前）
        commentary = _replace_glitch_commentary(commentary, persona=self._persona)

        self._commentary_history.append(commentary)
        if len(self._commentary_history) > 5:
            self._commentary_history.pop(0)

        self._speak_async(commentary, event_type=event_type, event_time=event_time,
                          context=self._render_context(battle_context))

    def _battle_start_roster_incomplete(self) -> bool:
        """ダブルスで片側だけ1匹しか場に登録されていない状態かを判定する。

        battle_start発火の瞬間はOCRの都合で味方2匹目（まれに相手2匹目）の名前が
        まだ登録されていないことがある（実機確認: 2秒遅れ）。相手/自分どちらかが
        既に2匹確認できているのにもう片方が1匹以下なら「登録待ち」とみなす。
        シングルバトルでは両側とも1匹で揃うため誤検出しない。
        """
        panel = self._battle_tracker.to_panel_state()
        p, o = len(panel["player"]), len(panel["opponent"])
        return max(p, o) >= 2 and min(p, o) < 2

    def _flush_pending_battle_start(self, battle_context: dict) -> None:
        """保留中のbattle_start実況を、引数の（＝現時点の）戦況で確定させる。

        event_timeはbattle_start検知時点のまま使う（音声の配置がずれないように）。
        """
        if self._pending_battle_start_time is None:
            return
        frame        = self._pending_battle_start_frame
        game_state   = self._pending_battle_start_game_state
        move_log     = self._pending_battle_start_move_log
        pending_time = self._pending_battle_start_time
        attempt_bedrock = self._pending_battle_start_attempt_bedrock
        self._pending_battle_start_time = None
        self._pending_battle_start_frame = None
        self._pending_battle_start_game_state = None
        self._pending_battle_start_move_log = None
        self._pending_battle_start_attempt_bedrock = False

        self._dispatch_commentary("battle_start", frame, game_state, battle_context,
                                   move_log, attempt_bedrock, event_time=pending_time)

    def _flush_pending_faint(self) -> None:
        """タイムアウトした保留faintを単独でBedrock送信して実況する。"""
        if self._pending_faint_state is None:
            return
        game_state      = self._pending_faint_state
        battle_context  = self._pending_faint_battle_context
        frame           = self._pending_faint_frame
        pending_time    = self._pending_faint_time
        self._pending_faint_state          = None
        self._pending_faint_battle_context = None
        self._pending_faint_frame          = None

        if not (self._ec2_url and self._battle_active):
            return

        # 2026-08-28新設: 保留開始時点（_process_event内のfaint_focus計算）では
        # 「トラッカー内部のひんしフラグがまだ確定していないことがある」（上のコメント
        # 参照）ため、_process_event側の計算が空振りすることがある。実機
        # 2026-08-28_21-52-34で実証: 「リザードンは たおれた!」のメッセージ確定は
        # faint保留開始（フェーズ遷移検知）の22秒後に届いており、_process_eventの
        # 計算タイミングでは間に合っていなかった。フラッシュはこの保留の後（数秒〜
        # 数十秒後）に起きるため、その時点のトラッカー最新状態で確定した気絶を
        # 改めてfaint_focusとして注入し直す（保留開始時点の計算より確定精度が高い）。
        curr_fainted = self._battle_tracker.fainted_names()
        # (陣営, 名前) タプル化された_announced_faintsから陣営ごとの名前集合を取り出す
        # （2026-09-07・同名ミラー戦対策）
        announced_player = {n for s, n in self._announced_faints if s == "player"}
        announced_opponent = {n for s, n in self._announced_faints if s == "opponent"}
        new_player = sorted(curr_fainted[0] - announced_player)
        new_opponent = sorted(curr_fainted[1] - announced_opponent)
        if new_player or new_opponent:
            parts = []
            if new_player:
                parts.append("自分の" + "と".join(new_player))
            if new_opponent:
                parts.append("相手の" + "と".join(new_opponent))
            game_state = dict(game_state)
            game_state["faint_focus"] = "と".join(parts)
            self._announced_faints |= {("player", n) for n in new_player}
            self._announced_faints |= {("opponent", n) for n in new_opponent}
            log.info("[気絶確定ヒント][flush] %s", game_state["faint_focus"])

        # 2026-08-29新設: battle_context（player_field/player_bench等の控え欄表記）も
        # 保留開始時点の古いスナップショットのままだと、上記のfaint_focus同様に
        # フラッシュまでの間に確定した気絶が反映されない。後段の後付け処理
        # （既報告チェック・already_narrated_deaths、pending_render_events処理内）は
        # 控え欄の「(ひんし)」表記を頼りに新規気絶を判定しているため、ここが古いままだと
        # 新規気絶を見落として「全員報告済み」と誤判定し、faintイベント自体が丸ごと
        # スキップされる（実機2026-08-28_21-52-34で実証: 保留開始時点ではまだ場に出た
        # ままだったドドゲザンの気絶がbench欄に反映されないまま握りつぶされた）。
        # _refresh_condition_hint と同じ要領で、フラッシュ時点の最新状態で該当
        # フィールドだけ作り直す。
        if battle_context is not None:
            fresh_ctx = self._battle_tracker.to_context()
            battle_context = dict(battle_context)
            for key in ("player_field", "player_bench", "opponent_field", "opponent_bench",
                        "player_pokemon", "opponent_pokemon"):
                if key in fresh_ctx:
                    battle_context[key] = fresh_ctx[key]

        # event_time は faint 検知時点の動画内時刻（保留中に動画が進んでいるため
        # 現在時刻ではなく保留開始時刻を使う）
        self._dispatch_commentary(
            "faint", frame, game_state, battle_context,
            self._move_log_display(5), attempt_bedrock=True,
            event_time=pending_time,
        )

    # 技の対象ヒント（2026-08-15・move_single対象誤認対策）の調整定数
    _TARGET_HINT_MAX_WINDOW_SEC = 20.0  # 次のイベントが無い場合の観測窓の上限
    _TARGET_HINT_MIN_HP_DROP = 3.0      # HP減少をダメージとみなす最小ポイント（数値HPノイズ対策）
    # 交代ヒント（2026-08-15・switch/move_used実況のタイミングずれ対策）の観測窓の遡り幅。
    # switchイベントは交代選択画面で発火し「ゆけっ!」は数秒後に出るため遡りは小さめ、
    # move_usedはターン冒頭のコマンド交代の繰り出しメッセージがイベント検知と
    # ほぼ同時（実機2026-08-14_20-46-44: ブリジュラス繰り出しとmove_used #14が同秒）
    # のため少し広めに取る
    _SENDOUT_HINT_LOOKBACK = {"switch": 3.0, "move_used": 5.0}
    # 交代ヒントの前方窓の上限（2026-08-24追加）。共通の_TARGET_HINT_MAX_WINDOW_SEC
    # （20秒・次イベントが無い場合の上限）をそのまま流用していたが、switchイベントは
    # 「交代選択画面」の時点で発火する＝この時点ではまだ本人は場に出ていないため、
    # 次イベントまでが20秒近く空くターンでは「20秒近く先の繰り出し」まで拾って
    # 「たった今登場」と断定させてしまっていた（実機2026-08-23_22-15-43のfbで発覚：
    # 交代選択(160.4s)〜次イベント(183.4s)の23秒窓で164s付近ではまだ未登場だった
    # ラグラージを「登場です」と実況）。switchは短め（10秒）に絞り、move_usedは
    # 従来通り（繰り出しメッセージがイベント検知とほぼ同時のため実害が薄い）。
    _SENDOUT_HINT_FORWARD_CAP = {"switch": 10.0, "move_used": _TARGET_HINT_MAX_WINDOW_SEC}

    @staticmethod
    def _move_target_window_end(events: list[dict], index: int) -> float:
        """move_singleイベント（events[index]）の観測窓の終端時刻を返す。

        次の技・交代・試合終了イベントまでの区間が「この技の結果が画面に反映される
        区間」（実機検証: HP変化・状態異常メッセージは次の技の前に必ず出る）。
        faintはこの技の結果なので窓を区切らない。次イベントが無ければ上限で打ち切る。
        """
        start = events[index]["event_time"]
        end = start + Pipeline._TARGET_HINT_MAX_WINDOW_SEC
        for nxt in events[index + 1:]:
            if nxt["event_type"] in ("move_single", "move_used", "switch", "battle_end"):
                return min(end, nxt["event_time"])
        return end

    # 技の対象範囲（PokeAPI move.target由来・_TARGET_JA参照）のうち、事前に
    # 「対象がどういう種類か」を言い切れる高価値なケースだけを文章化する
    # （2026-08-16新設）。単体対象（相手単体等）はダブルスでどちらか分からない
    # という既存の断定回避指示と実質同じなので、あえて追加しない
    _MOVE_RANGE_HINT_TEXT = {
        "自分自身":   "この技は自分自身が対象（変化技等）で、相手のポケモンを対象にしていない",
        "相手全体":   "この技は範囲技で相手の場のポケモン全員が対象",
        "自分以外全員": "この技は自分以外の場のポケモン全員が対象の範囲技",
        "場の全員":   "この技は自分・相手を問わず場の全員が対象の範囲技",
        "自分の場":   "この技は自分側の場全体が対象（壁等の設置技）で、特定のポケモンを対象にしていない",
        "相手の場":   "この技は相手側の場全体が対象（撒き菱等の設置技）で、特定のポケモンを対象にしていない",
        "場全体":     "この技は場全体が対象（天候等）で、特定のポケモンを対象にしていない",
    }
    # 単体対象の技（move.target由来）: 「どちらに当たったか」は断定しないが、
    # 「2体以上に同時に当たった」ことは技の仕様上あり得ない、という制約には使う
    # （2026-08-27新設・_compute_move_target_hintの単体化ロジック参照）。
    _SINGLE_OPPONENT_TARGET_VALUES = {"相手単体", "相手のランダム1体"}

    # 「現在HP/最大HP」形式のHP生テキスト判定用（_hp_drop_observationsの分母誤読対策で使用）
    _HP_XY_RE = re.compile(r'^(\d+)/(\d+)$')

    @staticmethod
    def _snap_panel_state(state: dict) -> dict:
        """パネル状態スナップショット1件を (陣営ラベル, 名前) -> (HP%, 状態異常, HP生テキスト) に
        変換する。`_hp_drop_observations`/`_status_change_observations`で共有。"""
        out = {}
        for side_key, label in (("player", "自分側"), ("opponent", "相手側")):
            for p in state.get(side_key, []):
                out[(label, p.get("name"))] = (p.get("hp_pct"), p.get("status"), p.get("hp_text"))
        return out

    def _panel_state_window(self, start: float, end: float) -> tuple[dict | None, list[dict]]:
        """観測窓(start, end]の基準スナップショットと窓内スナップショット一覧を返す。"""
        baseline: dict | None = None
        window_states: list[dict] = []
        for t, state in getattr(self, "_panel_state_history", []):
            if t <= start:
                baseline = state
            elif t <= end:
                window_states.append(state)
        return baseline, window_states

    def _name_reappears_after(self, label: str, name: str, after: float) -> bool:
        """`_panel_state_history`の`after`より後のスナップショットに
        (陣営ラベル, 名前) が一度でも現れるか。`_hp_drop_observations`の
        気絶消滅補完（2026-08-20新設）の誤爆防止に使う。"""
        for t, state in getattr(self, "_panel_state_history", []):
            if t <= after:
                continue
            if (label, name) in self._snap_panel_state(state):
                return True
        return False

    def _hp_drop_observations(self, start: float, end: float
                               ) -> dict[tuple[str, str], tuple[float, float]] | None:
        """観測窓(start, end]でHPが基準より一定以上下がったポケモンを
        (陣営ラベル, 名前) -> (基準HP, 最小HP) で返す。パネル状態履歴が無い/
        観測窓に該当するスナップショットが無ければNone。

        `_compute_move_target_hint`（技の対象・結果ヒント）と`_infer_primary_target_name`
        （type_hintの対象確定・2026-08-20新設）で共有する。

        気絶したポケモンは`to_panel_state()`のフィルタ（`on_field and not fainted`）
        によりHP0%表示ではなく**スナップショットからエントリごと消える**ため、
        以下のHP差分ループだけでは大ダメージ（＝気絶）が一切検出できない
        （2026-08-20修正: renders/2026-08-18_22-24-52の実機検証で発覚——気絶する
        ほどの技だったのに`move_target_hint`が「観測されていない」を返していた）。
        窓内の最後のスナップショットにいない＝窓の間に消えたベースラインの
        キーは、(1)最終的に本当に気絶していた（`fainted_names()`に含まれる）
        (2) 窓の後も二度と現れない（生きて控えに下がっただけなら後で再登場し
        得るため、それと区別する誤爆防止）の両方を満たす場合のみ
        「HPが0まで落ちた」として補完する。
        （2026-12-30: 以前は「窓内に一度も現れない」を条件にしていたため、技が当たる
        前に別のポケモンのHP更新等で1件でもスナップショットが残ると気絶を見落として
        いた。戦況DBの8試合で気絶39件中12件に結果が付いていなかった）"""
        baseline, window_states = self._panel_state_window(start, end)
        if baseline is None or not window_states:
            return None
        base_map = self._snap_panel_state(baseline)
        drops: dict[tuple, tuple[float, float]] = {}
        for state in window_states:
            for key, (hp, _status, hp_text) in self._snap_panel_state(state).items():
                base_hp, _base_status, base_hp_text = base_map.get(key, (None, None, None))
                if hp is None or base_hp is None:
                    continue
                # 2026-09-07修正: 分母（最大HP）のOCR誤読で、現在HP自体は変化して
                # いないのにHP%だけ見かけ上動くケースへの対策（実機
                # 2026-09-06_21-31-02のエルフーンで発覚: 「137/137」が「137/157」に
                # 誤読され100%→87%とHP%上は13pt下がったが、分子＝現在HPは137のまま
                # 一度も変化していなかった。自分側は「現在HP/最大HP」の絶対値表示
                # のため、分子は分母よりOCRが遥かに安定している＝実測でこの試合の
                # 分子誤読は0件・分母誤読は15回中14回）。両方がX/Y形式で分子が
                # 一致するなら、HP%の食い違いはOCR誤読とみなしHP減少ありとしない
                base_m = self._HP_XY_RE.match(base_hp_text) if base_hp_text else None
                curr_m = self._HP_XY_RE.match(hp_text) if hp_text else None
                if base_m and curr_m and base_m.group(1) == curr_m.group(1):
                    continue
                if base_hp - hp >= self._TARGET_HINT_MIN_HP_DROP:
                    prev = drops.get(key)
                    if prev is None or hp < prev[1]:
                        drops[key] = (base_hp, hp)

        tracker = getattr(self, "_battle_tracker", None)
        fainted_p, fainted_o = tracker.fainted_names() if tracker is not None else (set(), set())
        fainted_by_label = {"自分側": fainted_p, "相手側": fainted_o}
        still_there = self._snap_panel_state(window_states[-1])
        for key, (base_hp, _base_status, _base_hp_text) in base_map.items():
            if key in still_there or base_hp is None:
                continue
            label, name = key
            if name not in fainted_by_label.get(label, set()):
                continue
            if self._name_reappears_after(label, name, end):
                continue
            drops[key] = (base_hp, 0.0)
        return drops

    def _status_change_observations(self, start: float, end: float) -> dict[tuple[str, str], str]:
        """観測窓(start, end]で状態異常が新規に付与されたポケモンを
        (陣営ラベル, 名前) -> 状態異常名 で返す。`_hp_drop_observations`と対になる
        ヘルパー（`_compute_move_target_hint`から分離・2026-08-20）。"""
        baseline, window_states = self._panel_state_window(start, end)
        if baseline is None or not window_states:
            return {}
        base_map = self._snap_panel_state(baseline)
        statuses: dict[tuple, str] = {}
        for state in window_states:
            for key, (_hp, status, _hp_text) in self._snap_panel_state(state).items():
                _base_hp, base_status, _base_hp_text = base_map.get(key, (None, None, None))
                if status and status != base_status and key not in statuses:
                    statuses[key] = status
        return statuses

    def _infer_primary_target_name(self, start: float, end: float) -> str | None:
        """観測窓(start, end]で最もHPが減ったポケモンの名前を返す（無ければNone）。

        `_latest_move_type_hint`が対象を確定できず候補だけ返した場合
        （`battle_context["_type_hint_candidates"]`）に、`_generate_posthoc_commentary`
        側で実際の対象を確定させて正しい候補を選び直すために使う（2026-08-20新設）。
        """
        drops = self._hp_drop_observations(start, end)
        if not drops:
            return None
        (_label, name), _hp = max(drops.items(), key=lambda kv: kv[1][0] - kv[1][1])
        return name

    # move_target_hintの文中から「HPが○○%→0%に減少」した名前を抜き出す
    # （2026-08-24新設・faint二重報告対策）。_compute_move_target_hintが返す
    # 文字列フォーマット（f"{name}（{label}）のHPが{base}%→{low}%に減少"）に依存する。
    _HP_ZERO_HINT_RE = re.compile(r'([^（\s]+)（(?:自分側|相手側)）のHPが[\d.]+%→0%に減少')

    def _compute_move_target_hint(self, start: float, end: float,
                                   move_range: str | None = None) -> str:
        """観測窓 (start, end] のHP減少・状態異常付与・まもる成功・命中失敗から、
        技の対象・結果の観測事実を組み立てる（後付け生成専用・2026-08-15、
        命中失敗の追加と観測ゼロ時の否定ヒントは2026-08-16、技の対象範囲
        （move_range・PokeAPI由来の事前情報）の合流も2026-08-16）。

        LLMが場のポケモンから対象を推測して外す誤認（パス1検証・新レンダー
        2026-08-14_20-46-44で7件の最頻NG）への対策。観測が何も無い場合、以前は
        空文字を返して既存のプロンプト安全策（対象不明時は断定しない・施策A）に
        委ねていたが、実機2026-08-14_20-52-59の検証でLLMが「観測が無い」ことを
        「断定しない」ではなく「憶測で埋める」方向に倒れる事故が複数件あった
        （ダメージが無いのに与えた体で実況する等）。観測ゼロの場合も明示的な
        否定ヒントを返すよう変更した。

        move_rangeは事後観測とは独立した「技そのものの対象範囲」という確定事実
        （つるぎのまい＝自分自身、おいかぜ＝自分の場、等）。これがあれば観測の
        有無に関わらず最優先で提示する（自分対象の変化技を相手への攻撃として
        誤爆する等、観測ベースだけでは防げないケースの対策）。
        """
        hints: list[str] = []
        range_text = self._MOVE_RANGE_HINT_TEXT.get(move_range) if move_range else None
        if range_text:
            hints.append(range_text)

        protect_hits = [(side, name) for t, side, name in getattr(self, "_protect_history", [])
                         if start < t <= end]
        flinch_hits = [(side, name) for t, side, name in getattr(self, "_flinch_history", [])
                        if start < t <= end]
        drops = self._hp_drop_observations(start, end)
        drops_found = dict(drops) if drops is not None else {}

        # 単体対象技の複数体誤爆対策（2026-08-27新設）: 「相手単体」等の技なのに、
        # まもる／ひるみ／HP減少（観測ノイズ含む）が複数のポケモンにまたがって
        # 観測されると、単体技が「両方に着弾」したかのような誤実況を招く
        # （実機renders/2026-08-26_21-35-16: おはかまいり（相手単体）使用時、
        # やけどの毎ターンダメージがたまたま同じ観測窓に入ったガブリアスと、
        # 実際に技を防いだイダイトウの両方がHP減少・まもる成立として拾われ、
        # 「イダイトウは守りきりましたがガブリアスは大きくダメージ」と両方に
        # 言及する範囲技的な誤実況になっていた）。単体対象と分かっている場合は、
        # 最も確度の高い1件（まもる／ひるみ＝技の直接的な結果 ＞ HP減少量が
        # 最大のもの＝技と無関係なやけど等のノイズを除外）だけを残す。
        implicated = set(protect_hits) | set(flinch_hits) | set(drops_found.keys())
        if move_range in self._SINGLE_OPPONENT_TARGET_VALUES and len(implicated) > 1:
            if protect_hits:
                keep = protect_hits[0]
            elif flinch_hits:
                keep = flinch_hits[0]
            else:
                keep, _ = max(drops_found.items(), key=lambda kv: kv[1][0] - kv[1][1])
            log.info("[対象ヒント単体化] t=%.1fs 単体対象技のため %s 以外の観測(%s)を除外",
                      start, keep, implicated - {keep})
            protect_hits = [h for h in protect_hits if h == keep]
            flinch_hits = [h for h in flinch_hits if h == keep]
            drops_found = {k: v for k, v in drops_found.items() if k == keep}

        # まもる成功（この技が防がれた証拠・最優先で提示）
        for side, name in protect_hits:
            hints.append(f"{name}（{side}）は攻撃から身を守った＝この技は防がれた")
        # 命中失敗（この技が外れた証拠・2026-08-16）
        for t in getattr(self, "_miss_history", []):
            if start < t <= end:
                hints.append("この技は外れた（対象に命中していない＝ダメージ・効果なし）")
                if move_range in self._SINGLE_OPPONENT_TARGET_VALUES:
                    # 単体技が外れたなら、同じ窓のHP減少は表示が遅れて更新された前の技のもの
                    # （2026-12-29 21-40-58 T8: 外れたはかいこうせんの窓に、直前の
                    # ハイパーボイスのダメージが入っていた）
                    drops_found = {}
                break
        # ひるみ発生（この技がフリンチを引き起こした証拠・2026-08-24）
        for side, name in flinch_hits:
            hints.append(f"{name}（{side}）はひるんで技が出せなかった＝この技はひるみを引き起こした")
        # HP減少・状態異常付与（パネル状態履歴の差分）
        if drops is not None:
            for (label, name), (base_hp, low_hp) in drops_found.items():
                hints.append(
                    f"{name}（{label}）のHPが{round(base_hp)}%→{round(low_hp)}%に減少")
            statuses = self._status_change_observations(start, end)
            for (label, name), status in statuses.items():
                hints.append(f"{name}（{label}）が{status}状態になった")
        if not hints:
            # 観測ゼロ＝ダメージ・状態変化・まもる・命中失敗のいずれも確認できていない。
            # 「ヒントが無い」を「LLMが自由に憶測してよい」と誤読させないための否定ヒント
            # （2026-08-16）。数値HPノイズ等でごく小さいダメージを見逃す可能性はあるため、
            # 「無かった」と断定はせず「確認できていない」という表現に留める。
            return ("この技の直後、ダメージ・状態変化・まもる成立のいずれも観測されて"
                    "いない（対象・効果を断定しないこと。「対象不明」等ぼかした表現に留める）")
        return " / ".join(hints)

    @staticmethod
    def _voided_move_effect_hint(move_effect_hint: str, target_hint: str) -> str:
        """技が防がれた/外れたことがtarget_hintで確定した場合、move_effect_hint
        （PokeAPI由来の一般的な技効果説明）に、追加効果・反動も発生していない旨を
        注記する（2026-08-27新設）。

        move_effect_hintは技が実際に発動したかどうかを考慮しない静的テキストで、
        プロンプト側ではこれを「信頼して事実として扱ってよい」と明言しているため、
        まもる等で技そのものが不発だった場合でも追加効果が起きたかのように誤実況
        される（実機renders/2026-08-26_21-35-16の282.7s: オーバーヒートがドドゲザン
        にまもるで防がれたのに「相手は特攻が低下してしまい」と反動が発生したかの
        ように実況していた）。

        2026-08-29修正: 注記の文言に技名「まもる」を直接書くと、今まさに使われた
        技（move_focus）とは別の技名がヒント文中に混入することになり、LLMが
        両者を混同して技名をすり替える事故があった（実機2026-08-28_22-11-26:
        相手のキラフロルが使ったのは「だいちのちから」なのに、この注記中の
        「まもる」に引きずられ「相手のキラフロルもまもるで守ってくる」と誤実況）。
        技名を出さない一般的な表現に置き換えた。

        該当しない場合は move_effect_hint をそのまま返す（空文字も含む）。
        """
        voided = ("は攻撃から身を守った＝この技は防がれた" in target_hint
                  or "この技は外れた" in target_hint)
        if not voided or not move_effect_hint:
            return move_effect_hint
        return (
            move_effect_hint
            + "（ただし今回は相手の防御成功や命中失敗によりこの技自体が"
            "不発だったため、上記の追加効果・反動・能力変化は発生していない）"
        )

    def _compute_switch_focus(self, start: float, end: float) -> str:
        """観測窓 (start, end] の繰り出しメッセージ履歴から「実際に誰が繰り出されたか」を
        組み立てる（後付け生成専用・2026-08-15）。

        switchイベントは faint→switch_select 遷移＝交代選択画面の時点で発火するため、
        ディスパッチ時点では繰り出されるポケモンがまだ画面に出ておらず、LLMが直前の
        別の交代を今起きたかのように実況していた（実機2026-08-14_20-46-44 #18:
        実際はペリッパー再登場なのに7秒前時点の情報から「ブリジュラスへの交代だ！」）。
        move_usedもターン冒頭のコマンド交代と同時に発火し同じずれ方をする（同#14）。
        観測が無い場合は空文字を返す。
        """
        labels = {"player": "自分", "opponent": "相手"}
        parts: list[str] = []
        for t, side, name in getattr(self, "_sendout_history", []):
            if start < t <= end:
                entry = f"{labels.get(side, side)}の{name}"
                if entry not in parts:
                    parts.append(entry)
        return " / ".join(parts)

    def _latest_sendout_time(self, start: float, end: float) -> float | None:
        """観測窓 (start, end] に含まれる繰り出しメッセージのうち最も遅い時刻を返す
        （無ければNone）。_compute_switch_focusと同じ窓を使い、switch_focus注入時に
        実況音声の再生タイミングを実際の登場時刻まで繰り下げるために使う
        （2026-09-07新設・move_used早期発火対策）。"""
        times = [t for t, _side, _name in getattr(self, "_sendout_history", [])
                 if start < t <= end]
        return max(times) if times else None

    @staticmethod
    def _compute_no_new_switch_hint(switch_focus: str) -> str:
        """switch_focusで触れられていない陣営（自分側/相手側）について、蒸し返し
        防止の否定ヒントを組み立てる（2026-08-29新設）。

        switch_focusは観測できた陣営分の「自分の○○」「相手の○○」だけを含む
        文字列のため、含まれない側について何も言わないだけだと、LLMが控え欄に
        残る古い情報（前のターンで既に起きた交代）から「今起きた交代」を
        勝手に作文してしまう事故があった（実機2026-08-28_22-11-26: 241.5sで
        既に「相手のイダイトウ」登場を正しく報告済みなのに、287.0sの
        switch_focus="自分のエルフーン"のみのイベントで「相手はキラフロルから
        イダイトウに」と誤った起点付きで蒸し返された）。両陣営とも触れられて
        いれば（またswitch_focusが空で両陣営とも触れられていなければ両方）
        空文字/両陣営分のヒントを返す。
        """
        missing_sides = [label for label, prefix in
                          (("自分側", "自分の"), ("相手側", "相手の"))
                          if prefix not in switch_focus]
        if not missing_sides:
            return ""
        return (
            "、".join(missing_sides) + "について、このターンに新しい"
            "交代（繰り出し）は確認されていない。前のターンで既に起きた"
            "交代を、今回新たに起きたことのように語らないこと"
        )

    def _read_match_rating(self) -> None:
        """録画の最後の結果画面からレートを読む（2026-12-10・戦況DBの matches 用）。
        途中で止めたスキャンでは読まない。失敗しても後の処理は止めない
        （スキャン済みの試合は scripts/read_ratings.py で後から読める）。"""
        self._match_rating = None
        if getattr(self, "_scan_interrupted", False) or not self._video_path or getattr(self, "_reader", None) is None:
            return
        try:
            self._match_rating = read_rating_from_video(self._video_path, self._reader)
        except Exception as e:
            log.warning("[レート] 読み取りエラー: %s", e)

    # 動画スキャンの結果の保存先（2026-12-10・--from-scan で実況生成だけをやり直す用）
    SCAN_CACHE_NAME = "scan_cache.json"
    _SCAN_CACHE_VERSION = 1

    @staticmethod
    def _json_default(obj):
        """scan_cache.json の書き出し用: set は並べ替えたリスト、numpy の数値は Python の数値に。"""
        if isinstance(obj, (set, frozenset)):
            return sorted(obj, key=str)
        if hasattr(obj, "item"):
            return obj.item()
        return str(obj)

    def _save_scan_cache(self) -> None:
        """後付け実況生成に必要なスキャン結果を scan_cache.json に保存する（2026-12-10）。

        _generate_posthoc_commentary はイベントにヒントを書き足し、時刻も補正するので、
        その前に呼ぶこと。途中で止めたスキャンは保存しない（不完全な結果で動画を作らない）。
        """
        render_sink = getattr(self, "_render_sink", None)
        if render_sink is None or getattr(self, "_scan_interrupted", False):
            return
        fainted_p, fainted_o = self._battle_tracker.fainted_names()
        cache = {
            "version": self._SCAN_CACHE_VERSION,
            "video": self._video_path,
            "events": self._pending_render_events,
            "panel_state_history": self._panel_state_history,
            "protect_history": self._protect_history,
            "miss_history": self._miss_history,
            "flinch_history": self._flinch_history,
            "sendout_history": self._sendout_history,
            "fainted": {"player": sorted(fainted_p), "opponent": sorted(fainted_o)},
            "battle_result": getattr(self, "_battle_result", None),
        }
        path = render_sink.out_dir / self.SCAN_CACHE_NAME
        try:
            with path.open("w", encoding="utf-8") as fp:
                json.dump(cache, fp, ensure_ascii=False, default=self._json_default)
            log.info("[スキャン結果] 保存: %s（イベント%d件）", path, len(self._pending_render_events))
        except Exception as e:
            log.warning("スキャン結果の保存エラー: %s", e)

    def _load_scan_cache(self, cache_dir: Path) -> None:
        """_save_scan_cache が保存したスキャン結果を読み込み、後付け生成の状態を復元する。"""
        with (Path(cache_dir) / self.SCAN_CACHE_NAME).open(encoding="utf-8") as fp:
            cache = json.load(fp)
        if cache.get("version") != self._SCAN_CACHE_VERSION:
            raise RuntimeError(f"scan_cache.json の形式が違います（version={cache.get('version')}）。"
                               "--record-only か通常のパス1でスキャンし直してください")
        self._pending_render_events = cache["events"]
        self._panel_state_history = [(t, state) for t, state in cache["panel_state_history"]]
        self._protect_history = [tuple(h) for h in cache["protect_history"]]
        self._miss_history = list(cache["miss_history"])
        self._flinch_history = [tuple(h) for h in cache["flinch_history"]]
        self._sendout_history = [tuple(h) for h in cache["sendout_history"]]
        # 気絶の補完（_hp_drop_observations）がスキャン終了時点の気絶状態を使うため復元する
        tracker = self._battle_tracker
        for name in cache["fainted"]["player"]:
            tracker._player.append(FieldPokemon(name=name, fainted=True))
        for name in cache["fainted"]["opponent"]:
            tracker._opponent.append(FieldPokemon(name=name, fainted=True))
        self._battle_result = cache.get("battle_result")
        # 選出前チームプレビューはスキャン時の内容が入っているので、今の team_preview.json で
        # 置き換える（スキャンの後でパス0をやっても反映される）
        hint = getattr(self, "_team_preview_hint", "")
        if hint:
            for ev in self._pending_render_events:
                if ev.get("battle_context") is not None:
                    ev["battle_context"]["team_preview_hint"] = hint

    def run_from_scan(self, cache_dir: str | Path) -> None:
        """保存済みのスキャン結果から実況生成だけを行う（--from-scan・2026-12-10）。

        戦況DBは書き換えない（スキャンした時点で記録済み）。timeline.jsonl と
        states.jsonl はスキャン結果のフォルダからコピーする。
        """
        render_sink = self._render_sink
        src_dir = Path(cache_dir)
        # 選出前チームプレビューをスキャン側のフォルダで入力した場合はそれを使う
        # （出力先に無いときだけコピーする。出力先で入力し直したものを優先）
        preview_src = src_dir / TEAM_PREVIEW_FILENAME
        preview_dst = render_sink.out_dir / TEAM_PREVIEW_FILENAME
        if preview_src.exists() and not preview_dst.exists():
            shutil.copyfile(preview_src, preview_dst)
            self._team_preview_hint = self._load_team_preview_hint(render_sink)
            self._own_sets_cache = None  # 自分の型・相手のすがたも読み直す
            self._opponent_sets_cache = None
        self._load_scan_cache(src_dir)
        for name in ("timeline.jsonl", "states.jsonl"):
            if (src_dir / name).exists():
                shutil.copyfile(src_dir / name, render_sink.out_dir / name)
        log.info("[スキャン結果から生成] %s → %s（イベント%d件）",
                 src_dir, render_sink.out_dir, len(self._pending_render_events))
        if self._pending_render_events:
            self._generate_posthoc_commentary()
        saved = render_sink.count
        log.info("[レンダ] 素材出力完了: %d 件 → %s", saved, render_sink.out_dir)
        if saved and self._tts is None:
            log.info("[レンダ] 音声はまだ合成していません。次にパス1.2を実行してください: "
                     "scripts/synthesize_tts.py %s（要 GPT-SoVITSサーバー）", render_sink.out_dir)

    # move_used の直前にある同じターンの技の実況を「同じ内容」とみなす時間幅（秒）。
    # move_used は通信待機中が消えてから退出猶予（_COMM_EXIT_GRACE_SEC=3秒）の後に
    # 確定するので、先に始めた密集OCRが読んだ最初の技はこの幅に入る
    _REDUNDANT_MOVE_USED_SEC = 5.0


    # ── 後付け生成の実況の重なり対策（2026-12-14・実機 2026-12-09 16-56-13）────────────
    # まもる系の技（自分を守る技）。「守る技を使ったことはもう実況した」かを見るのに使う
    _PROTECT_MOVE_NAMES = ("まもる", "みきり", "キングシールド", "ニードルガード", "トーチカ",
                           "ブロッキング", "スレッドトラップ", "かえんのまもり", "ダイウォール",
                           "たたみがえし")
    _PROTECTED_HINT_RE = re.compile(
        r'([^（\s/]+)（(?:自分側|相手側)）は攻撃から身を守った＝この技は防がれた')
    # move_single で HP0% を観測した相手について、この秒数以内に気絶イベントが続くなら
    # 「倒れた」は気絶イベントの実況に任せる（12-13から気絶は「たおれた」メッセージの
    # 時点で実況するので、技の時点で言うと画面より早い）
    _FAINT_DEFER_WINDOW_SEC = 20.0
    # 実況の長さの上限: 次のイベントまでの秒数 × 話す速さ（SBV2の実測 約5.5文字/秒を
    # 少し控えめにした値）。この秒数より間が空いていれば上限を付けない
    _SPEECH_CHARS_PER_SEC = 5.0
    _SPEECH_MIN_CHARS = 15
    _SPEECH_LIMIT_MAX_GAP_SEC = 14.0

    @classmethod
    def _protect_user_name(cls, ev: dict) -> str | None:
        """move_single がまもる系の技なら使ったポケモンの名前を返す（move_focus から読む）。"""
        focus = (ev.get("game_state") or {}).get("move_focus") or ""
        for move in cls._PROTECT_MOVE_NAMES:
            suffix = "の" + move
            if focus.endswith(suffix):
                return focus[: -len(suffix)].split("の")[-1] or None
        return None

    @classmethod
    def _blocked_only_protectors(cls, target_hint: str) -> set[str] | None:
        """対象ヒントが「まもるで防がれた」だけ（HP変化・状態異常・ひるみ等が何も無い）なら、
        守ったポケモンの名前を返す。ほかの情報があれば None。"""
        range_texts = set(cls._MOVE_RANGE_HINT_TEXT.values())
        parts = [part for part in target_hint.split(" / ") if part and part not in range_texts]
        protectors = set()
        for part in parts:
            m = cls._PROTECTED_HINT_RE.fullmatch(part)
            if not m:
                return None
            protectors.add(m.group(1))
        return protectors or None

    @classmethod
    def _faint_event_follows(cls, events: list[dict], i: int, name: str) -> bool:
        """events[i] の直後（_FAINT_DEFER_WINDOW_SEC 以内）に name の気絶イベントがあるか。"""
        start = events[i]["event_time"]
        for nxt in events[i + 1:]:
            if nxt["event_time"] - start > cls._FAINT_DEFER_WINDOW_SEC:
                break
            if nxt["event_type"] != "faint":
                continue
            ctx = nxt.get("battle_context") or {}
            bench = " / ".join([ctx.get("player_bench", ""), ctx.get("opponent_bench", "")])
            focus = (nxt.get("game_state") or {}).get("faint_focus") or ""
            if f"{name}(ひんし)" in bench or name in focus:
                return True
        return False

    @classmethod
    def _speech_char_limit(cls, events: list[dict], i: int) -> int | None:
        """次のイベントまでの間が短いとき、実況文の文字数の上限を返す（長いと後ろへずれ込み、
        次の出来事の実況が遅れるため）。間が十分あれば None。試合終了には付けない。"""
        ev = events[i]
        if ev["event_type"] == "battle_end":
            return None
        for nxt in events[i + 1:]:
            gap = nxt["event_time"] - ev["event_time"]
            if gap <= 0:
                continue
            if gap >= cls._SPEECH_LIMIT_MAX_GAP_SEC:
                return None
            return max(cls._SPEECH_MIN_CHARS, int(gap * cls._SPEECH_CHARS_PER_SEC))
        return None

    @classmethod
    def _is_redundant_move_used(cls, events: list[dict], i: int) -> bool:
        """events[i] が、直前の同じターンの技の実況（move_single）と同じことを言うだけの
        move_used か（2026-12-13）。

        2026-12-12の「通信待機中が消えたら密集OCRを先に始める」で、ターン最初の技が
        move_used の確定（退出猶予3秒の後）より先に読めるようになった。その結果、
        move_single の約2秒後に move_used が来て、技ログの最新＝さっき実況した技を
        もう一度実況していた（実機 2026-12-09 16-56-13: 3分47秒→3分49秒、4分31秒→
        4分33秒、5分51秒→5分53秒。「ボーマンダが再びハイパーボイスを放つ！」と
        1回しか撃っていない技を2回撃ったように言った）。
        交代ヒント（switch_focus）がある move_used は新しく出てきたポケモンの話が
        できるので残す。"""
        ev = events[i]
        if ev.get("event_type") != "move_used":
            return False
        if (ev.get("game_state") or {}).get("switch_focus"):
            return False
        turn = (ev.get("battle_context") or {}).get("turn")
        for prev in reversed(events[:i]):
            if ev["event_time"] - prev["event_time"] > cls._REDUNDANT_MOVE_USED_SEC:
                break
            if (prev.get("event_type") == "move_single"
                    and (prev.get("battle_context") or {}).get("turn") == turn):
                return True
        return False

    # 試合終了の直前この秒数以内の気絶は、試合終了の実況にまとめる
    _FINAL_FAINT_MERGE_SEC = 15.0

    @classmethod
    def _merge_final_faints_into_battle_end(cls, events: list[dict]) -> set[int]:
        """試合終了（battle_end）の直前に続く気絶（faint）を試合終了の実況にまとめる（2026-12-13）。

        最後の1匹が倒れると数秒で試合終了になり、気絶と試合終了の実況が続けて
        「勝った！」を2回言っていた（実機 2026-12-09 16-56-13 の6分08秒）。
        battle_end の直前で、間に他の種類のイベントを挟まずに続く faint のうち、
        倒れたポケモンが分かっている（faint_focus がある）ものを試合終了の
        faint_focus に移し、その faint の index を返す（呼び出し側で実況生成を飛ばす）。
        faint_focus はどのイベントでも「倒れたことが確定したポケモン」としてプロンプトに
        入るので、試合終了の実況で最後に倒れたポケモンの名前を出せる。"""
        merged: set[int] = set()
        for end_i, end_ev in enumerate(events):
            if end_ev.get("event_type") != "battle_end":
                continue
            focuses: list[str] = []
            j = end_i - 1
            while j >= 0:
                ev = events[j]
                if ev.get("event_type") != "faint":
                    break
                if end_ev["event_time"] - ev["event_time"] > cls._FINAL_FAINT_MERGE_SEC:
                    break
                focus = (ev.get("game_state") or {}).get("faint_focus")
                if not focus:
                    break
                merged.add(j)
                focuses.insert(0, focus)
                j -= 1
            if not focuses:
                continue
            existing = (end_ev.get("game_state") or {}).get("faint_focus")
            if existing:
                focuses.append(existing)
            parts: list[str] = []
            for f in focuses:
                for part in f.split("と"):
                    if part and part not in parts:
                        parts.append(part)
            combined = "と".join(parts)
            end_ev["game_state"] = dict(end_ev.get("game_state") or {})
            end_ev["game_state"]["faint_focus"] = combined
            if end_ev.get("render_context") is not None:
                end_ev["render_context"]["faint_focus"] = combined
            log.info("[最後の気絶を試合終了に統合] t=%.1fs faint_focus=%s",
                     end_ev["event_time"], combined)
        return merged

    def _generate_posthoc_commentary(self) -> None:
        """動画モードの後付け実況生成（ADR-009追記）。

        `run()` の動画スキャンが完了した後に呼ばれる。バッファ済みの各イベントに
        ついて、画像なし・構造化データのみで Bedrock（失敗時は Phi-3）に実況文を
        生成させ、VOICEVOXで音声合成して `render_sink` に追記する。

        イベントは検知順（＝動画内時刻順）にバッファされているため、順番に処理
        することで `history`（直前の実況の繰り返し防止）がライブ経路と同じように
        機能する。各イベントのcontext/battle_stateはスキャン中に捕捉した時点の
        値のままなので、未来の情報が混ざることはない（スポイラー安全性の担保）。
        例外はmove_singleの「技の対象ヒント」（2026-08-15）: 技の直後〜次イベントまでの
        観測（HP減少・状態異常・まもる成功）だけを注入する。実況音声自体が技の数秒後に
        再生される上、観測内容はその技の結果そのものなのでネタバレにはならない。
        """
        render_sink = getattr(self, "_render_sink", None)
        # match_idは元動画ファイル名（拡張子なし）を使う。render_dir名（--render-out）
        # だと同じ動画でも出力先フォルダ名を変えて再実行した場合（例:
        # renders/foo → renders/foo_fix）に別match_id扱いとなり、clear_matchが
        # 効かず同じ試合が複数レコードとしてDBに残ってしまう
        # （2026-08-09発見。動画ファイル名なら再実行のたびに同一値になるため防げる）。
        match_id = Path(self._video_path).stem if render_sink is not None and self._video_path else None
        if getattr(self, "_from_scan", False):
            # 保存済みのスキャン結果から生成するときは、スキャンした時点で戦況DBに記録済み
            match_id = None
        if match_id and getattr(self, "_scan_interrupted", False):
            # 途中で止めた動画の不完全なデータで、前回の完全な記録を消さない（2026-12-09）
            log.warning("[戦況ウェアハウス] 動画を途中で止めたため戦況DBには記録しません: %s", match_id)
            match_id = None

        # 同じ動画（match_id=動画ファイル名）の再実行に備え、記録開始前に既存行を
        # 一度だけクリアする（RenderSinkの「前回素材の自動クリア」と同じ狙い。
        # record_situationは追記のみのため、これが無いと再実行のたびに新旧の
        # スナップショットが同じmatch_idの下に混在する）。
        if match_id:
            try:
                cleared = clear_match(match_id, db_path=self._situation_db_path)
                if cleared:
                    log.info(f"[戦況ウェアハウス] 再実行によるクリア: match_id={match_id} {cleared}行")
            except Exception as e:
                log.warning(f"戦況ウェアハウス クリアエラー: {e}")

        history: list[str] = []
        # move_singleのmove_target_hintで「HPが○○%→0%に減少」と既に伝えた名前の集合
        # （2026-08-24新設・faint二重報告対策）。move_singleはHPバーの連続監視で
        # 気絶をいち早く検出できるが、正式なfaintイベント（OCRの「0/xxx」テキスト
        # 検出）は画面にその表示が出るまで発火が遅れることがあり（実機
        # 2026-08-23_22-15-43で最大67秒差を確認）、両者が連携していないと後から来た
        # faintイベントが「初耳」の体で同じ気絶をもう一度報告してしまう。
        already_narrated_deaths: set[str] = set()
        final_faints_merged = self._merge_final_faints_into_battle_end(self._pending_render_events)
        # まもる系の技を使ったことを実況した (名前, ターン)（2026-12-14）
        protect_narrated: set[tuple[str, object]] = set()
        for i, ev in enumerate(self._pending_render_events):
            skip_blocked = False
            blocked_names: set[str] = set()
            # 技の対象ヒント（2026-08-15）: 技の直後の観測から対象を逆引きして注入
            if ev["event_type"] == "move_single":
                protect_user = self._protect_user_name(ev)
                if protect_user:
                    protect_narrated.add(
                        (protect_user, (ev.get("battle_context") or {}).get("turn")))
                window_end = self._move_target_window_end(self._pending_render_events, i)
                move_range = (ev.get("battle_context") or {}).get("move_range_hint")
                target_hint = self._compute_move_target_hint(
                    ev["event_time"], window_end, move_range=move_range)
                if target_hint:
                    if ev.get("battle_context") is None:
                        ev["battle_context"] = {}
                    ev["battle_context"]["move_target_hint"] = target_hint
                    if ev.get("render_context") is not None:
                        # manifest.jsonlで実機確認できるようにする（他ヒントと同パターン）
                        ev["render_context"]["move_target_hint"] = target_hint
                    # HP0%を観測した相手: 直後に気絶イベントがあるなら、倒れたことはそちらで
                    # 伝える（2026-12-14・この技の時点で言うと画面より早い）。無ければ従来どおり
                    # この実況で伝えたことにする（気絶を一度も実況しない事故を防ぐ）
                    zero_names = self._HP_ZERO_HINT_RE.findall(target_hint)
                    deferred = [n for n in zero_names
                                if self._faint_event_follows(self._pending_render_events, i, n)]
                    already_narrated_deaths.update(n for n in zero_names if n not in deferred)
                    if deferred:
                        names = "・".join(deferred)
                        target_hint += (
                            f"（ただし{names}が倒れるのは画面上この実況の後。倒れたことは直後の"
                            f"気絶の実況で伝えるので、この実況では「倒した」「落ちた」「HPが尽きた」"
                            f"等とは言わず、大きなダメージが入ったことまでにとどめること）")
                        ev["battle_context"]["move_target_hint"] = target_hint
                        if ev.get("render_context") is not None:
                            ev["render_context"]["move_target_hint"] = target_hint
                        log.info("[倒れたのは気絶の実況で] t=%.1fs %s", ev["event_time"], names)
                    # まもるで防がれただけの技（2026-12-14）: 守る技を使ったことをもう実況
                    # していれば、この技の実況は作らない（同じターンにまもるの話を何度もして
                    # 実況が後ろへずれ込むため）。ほかの結果もある技は「防いだことは短く」と添える
                    # （守る技そのものの実況は対象外。観測窓に自分の「身を守った」が入るため）
                    turn = (ev.get("battle_context") or {}).get("turn")
                    blocked_only = None if protect_user else self._blocked_only_protectors(target_hint)
                    protectors = set() if protect_user else set(self._PROTECTED_HINT_RE.findall(target_hint))
                    if blocked_only and all((n, turn) in protect_narrated for n in blocked_only):
                        skip_blocked = True
                        blocked_names = blocked_only
                    elif protectors and any((n, turn) in protect_narrated for n in protectors):
                        target_hint += (
                            "（※守る技を使ったことは既に実況済み。防いだことは短く触れる程度にし、"
                            "それ以外の結果を中心に実況すること）")
                        ev["battle_context"]["move_target_hint"] = target_hint
                        if ev.get("render_context") is not None:
                            ev["render_context"]["move_target_hint"] = target_hint
                    protect_narrated |= {(n, turn) for n in protectors}
                    # まもる/命中失敗による追加効果の無効化ヒント（2026-08-27新設）:
                    # move_effect_hintは技の一般的な効果説明（PokeAPI由来の静的テキスト）
                    # で、「使うと反動で自分の特攻ががくっとさがる」等の追加効果・反動が
                    # 実際に発生したかどうかは考慮していない。プロンプト側ではこれを
                    # 「信頼して事実として扱ってよい」と明言しているため、まもる等で
                    # 技そのものが不発だった場合でも追加効果が起きたかのように誤実況
                    # される（実機renders/2026-08-26_21-35-16の282.7s: オーバーヒートが
                    # ドドゲザンにまもるで防がれたのに「相手は特攻が低下してしまい」と
                    # 反動が発生したかのように実況していた）。技が防がれた/外れたことが
                    # target_hintで確定した場合、move_effect_hintにその旨を追記して
                    # 追加効果・反動も発生していないことを明示する。
                    voided_hint = self._voided_move_effect_hint(
                        ev["battle_context"].get("move_effect_hint", ""), target_hint)
                    if voided_hint != ev["battle_context"].get("move_effect_hint", ""):
                        ev["battle_context"]["move_effect_hint"] = voided_hint
                        if ev.get("render_context") is not None:
                            ev["render_context"]["move_effect_hint"] = voided_hint
                        log.info("[技効果ヒント無効化] t=%.1fs 技が不発のため追加効果ヒントに注記",
                                 ev["event_time"])
                # タイプ相性ヒントの対象確定（2026-08-20新設）: ダブルバトル等で対象が
                # 複数いて即断定を見送っていた場合、技の直後の観測（上と同じ手段）で
                # 実際の対象を確定させ、候補の中から正しい1件に差し替える。対象が
                # 確定できない/候補に無い（＝実は等倍だった）場合は誤った断定を残さず
                # 削除する（renders/2026-08-18_22-24-52の実機検証で発覚したバグの対策。
                # 詳細は`_latest_move_type_hint`のdocstring参照）。
                candidates = (ev.get("battle_context") or {}).pop("_type_hint_candidates", None)
                if candidates:
                    actual_target = self._infer_primary_target_name(ev["event_time"], window_end)
                    corrected = candidates.get(actual_target) if actual_target else None
                    if corrected:
                        ev["battle_context"]["type_hint"] = corrected
                        if ev.get("render_context") is not None:
                            ev["render_context"]["type_hint"] = corrected
                        log.info("[タイプ相性ヒント対象確定] t=%.1fs %s", ev["event_time"], corrected)
                    else:
                        ev["battle_context"].pop("type_hint", None)
                        if ev.get("render_context") is not None:
                            ev["render_context"].pop("type_hint", None)
                        log.info("[タイプ相性ヒント破棄] t=%.1fs 対象未確定のため断定を取り消し",
                                 ev["event_time"])
            # 交代ヒント（2026-08-15）: 発火後（switch=交代選択画面・move_used=ターン冒頭）に
            # 出る繰り出しメッセージから「実際に誰が出てきたか」を逆引きして注入
            if ev["event_type"] in ("switch", "move_used"):
                window_end = min(
                    self._move_target_window_end(self._pending_render_events, i),
                    ev["event_time"] + self._SENDOUT_HINT_FORWARD_CAP[ev["event_type"]],
                )
                lookback = self._SENDOUT_HINT_LOOKBACK[ev["event_type"]]
                switch_focus = self._compute_switch_focus(
                    ev["event_time"] - lookback, window_end)
                if switch_focus:
                    ev["game_state"] = dict(ev["game_state"])
                    ev["game_state"]["switch_focus"] = switch_focus
                    if ev.get("render_context") is not None:
                        ev["render_context"]["switch_focus"] = switch_focus
                    log.info("[交代ヒント] t=%.1fs %s", ev["event_time"], switch_focus)
                    # 2026-09-07新設: 音声の再生タイミング補正（move_used早期発火対策）。
                    # switch_focusはプロンプト内容の訂正のみで、event_time（音声を
                    # render_sinkへ配置する時刻）はBattlePhaseClassifierがフェーズ遷移を
                    # 検知した瞬間（＝新規登場メッセージが画面に完全表示されるより数秒前）
                    # に固定されたままだった。内容は正しいのに音声だけ先に再生される
                    # ズレが実機2026-09-06_21-31-02の1:16/2:20/2:32で確認された。
                    # switch_focusの根拠になった繰り出しメッセージの実時刻まで
                    # event_timeを繰り下げる（window_end超過なし＝次イベントより
                    # 後ろにはならない）。
                    latest_sendout_t = self._latest_sendout_time(
                        ev["event_time"] - lookback, window_end)
                    # 次イベント（種別を問わず）の時刻は超えない安全弁。window_endは
                    # move_single/move_used/switch/battle_end種別しか境界にしないため、
                    # 間に別種別（status等）のイベントが挟まっていると時系列が逆転する
                    # 恐れがある
                    if i + 1 < len(self._pending_render_events):
                        next_ev_time = self._pending_render_events[i + 1]["event_time"]
                        if latest_sendout_t is not None:
                            latest_sendout_t = min(latest_sendout_t, next_ev_time)
                    if latest_sendout_t is not None and latest_sendout_t > ev["event_time"]:
                        log.info("[交代ヒント] t=%.1fs → %.1fsへ音声タイミングを補正",
                                 ev["event_time"], latest_sendout_t)
                        ev["event_time"] = latest_sendout_t
                # 交代の蒸し返し対策（2026-08-29新設）: switch_focusに自分・相手
                # どちらかの陣営情報しか含まれていない（または完全に空の）場合、
                # 触れられていない側について何も言わないだけだと、LLMが控え欄に
                # 残る古い情報（前のターンで既に起きた交代）から「今起きた交代」を
                # 勝手に作文してしまう事故があった（実機2026-08-28_22-11-26:
                # 241.5sで既に「相手のイダイトウ」登場を正しく報告済みなのに、
                # 287.0sのswitch_focus="自分のエルフーン"のみのイベントで「相手は
                # キラフロルからイダイトウに」と誤った起点付きで蒸し返された）。
                # faint_repeat_hintと同じ発想で、触れられていない側に「新しい交代
                # は無い」と明示する否定ヒントを注入する。
                no_switch_hint = self._compute_no_new_switch_hint(switch_focus)
                if no_switch_hint:
                    ev["game_state"] = dict(ev["game_state"])
                    ev["game_state"]["no_new_switch_hint"] = no_switch_hint
                    if ev.get("render_context") is not None:
                        ev["render_context"]["no_new_switch_hint"] = no_switch_hint
                    log.info("[交代なしヒント] t=%.1fs %s", ev["event_time"], no_switch_hint)
            # faint二重報告ヒント（2026-08-24新設、2026-08-27拡張）: この気絶の対象が、既に
            # move_singleのHP観測で「落ちました」等を先に語っている名前と一致する
            # 場合、そのイベント側に「新情報ではない」ことを明示する。
            # 控え欄の「(ひんし)」表記から対象名を拾う（faintイベント自体は
            # 対象名を構造化データとして持たないため、既存の文字列表現を利用）。
            #
            # 2026-08-27拡張（renders/2026-08-26_21-35-16の実機検証で発覚した2件の穴）:
            # 1. move_usedにもヒントを付与する。従来はfaintイベントのみが対象で、
            #    move_used側のmove_log/控え欄に残る古い気絶情報をLLMがそのまま
            #    現在形で語ってしまう抜け道が塞がれていなかった（実例:
            #    リザードンの気絶を#12/#14で報告済みなのに、350.8sのmove_usedで
            #    「リザードン、ここで落ちてしまった！」と3回目の初耳実況）。
            # 2. faintイベントでヒントを付けてもLLMが従わず、108秒後・1.5秒後の
            #    2回連続で「たった今」「大きなアドバンテージ」等の驚き口調で
            #    再報告した実例が確認された（同レンダーの#12/#14）。ソフトな指示
            #    だけでは不十分と判断し、faintイベントについては現在ベンチにいる
            #    気絶済みポケモン全員が既報告（＝このfaintイベントに新情報が一切
            #    無い）場合は、ヒントに頼らずBedrock呼び出し自体をスキップして
            #    再蒸し返しを構造的に防ぐ。一部だけ既報告（新規の気絶が混在）の
            #    場合は従来どおりヒント付与に留める。
            # 2026-08-28拡張（実機2026-08-28_21-52-34で発覚した2つの穴）:
            # 1. already_narrated_deaths はmove_singleのHP0%早期検出でしか埋まらず、
            #    「相手のエルフーンとガブリアスが倒れました」のような通常のfaintイベント
            #    自身が確定させた対象は登録されていなかった。全員一致以外（一部だけ既報告）
            #    のケースで判定が緩くなっていたため、faintイベントを1件処理するたびに
            #    その時点のベンチ全員（fainted_on_bench）を無条件でここに合流させる。
            # 2. 一部だけ既報告のケースでは「これを言うな」という禁止だけを渡しており、
            #    実際に新しいのはどれかをLLMに教えていなかった。ソフトな禁止だけでは
            #    従わない実例（8/26・8/27）に続き、今回はLLMが禁止された名前をそのまま
            #    再度話してしまった（370.3sでガブリアス/ドドゲザン/メタグロスが「既報告」と
            #    ヒントされたのに「ドドゲザンが落ちてしまった」と蒸し返し、本当に新しい
            #    情報だったリザードン/エルフーンには触れず終い）。禁止対象の差集合
            #    （fainted_on_bench - repeat_names）を「こちらが新情報」として明示的に
            #    指示することで、選ぶべき対象を積極的に示す
            if ev["event_type"] in ("faint", "move_used"):
                bench_text = " / ".join([
                    (ev.get("battle_context") or {}).get("player_bench", ""),
                    (ev.get("battle_context") or {}).get("opponent_bench", ""),
                ])
                fainted_on_bench = set(re.findall(r'([^\s/]+)\(ひんし\)', bench_text))
                repeat_names = fainted_on_bench & already_narrated_deaths
                skip_event = False
                if repeat_names:
                    if (ev["event_type"] == "faint"
                            and fainted_on_bench and repeat_names == fainted_on_bench):
                        # 現在ベンチの気絶済みポケモン全員が既に報告済み＝このfaint
                        # イベントは新情報ゼロ。生成自体をスキップして再蒸し返しを防ぐ。
                        log.info("[faint重複スキップ] t=%.1fs %s は全員報告済みのため実況生成をスキップ",
                                 ev["event_time"], repeat_names)
                        skip_event = True
                    else:
                        new_focus = fainted_on_bench - repeat_names
                        hint = (
                            "、".join(sorted(repeat_names))
                            + "の気絶は、既に別のイベントで伝えている"
                            "（HP観測や正式な気絶表示が先に伝わっているため）。今のイベントで"
                            "画面上に表示が残っている・技ログに古い情報が残っているだけで、新情報ではない。"
                            "「たった今起きた」「これは大きなアドバンテージ」のような驚き・速報"
                            "口調で再度報告し直さないこと。触れる場合は一言の確認・整理に留めるか、"
                            "この後の展開（残り数・次の一手の見通し等）に焦点を移すこと"
                        )
                        if new_focus:
                            hint += (
                                "。一方、" + "、".join(sorted(new_focus))
                                + "の気絶はこのイベントで初めて伝える新情報なので、こちらを中心に実況すること"
                            )
                        ev["game_state"] = dict(ev["game_state"])
                        ev["game_state"]["faint_repeat_hint"] = hint
                        if ev.get("render_context") is not None:
                            ev["render_context"]["faint_repeat_hint"] = hint
                        log.info("[faint重複ヒント] t=%.1fs %s (%s)", ev["event_time"], repeat_names, ev["event_type"])
                if ev["event_type"] == "faint" and fainted_on_bench:
                    already_narrated_deaths |= fainted_on_bench
                if skip_event:
                    continue
            self._record_situation_snapshot(match_id, ev)
            # --record-only（2026-12-09）: DBに記録したら実況生成には進まない
            # （getattr: テストが部分構築のPipelineでこのメソッドを呼ぶため）
            if getattr(self, "_record_only", False):
                continue
            if i in final_faints_merged:
                log.info("[最後の気絶を試合終了に統合] t=%.1fs %s は試合終了の実況で伝えるため実況生成をスキップ",
                         ev["event_time"], (ev.get("game_state") or {}).get("faint_focus"))
                continue
            if skip_blocked:
                log.info("[防がれただけの技をスキップ] t=%.1fs 守る技は実況済みで、ほかの結果も無いため"
                         "実況生成をスキップ", ev["event_time"])
                # 実況を作らない代わりに、防がれたことを瞬間ログに残してフィラーに伝える
                # （2026-12-16: 技名だけだとフィラーが当たった相手を推測で決めていた）
                sink = getattr(self, "_render_sink", None)  # テストは部分構築のPipelineで呼ぶ
                if sink is not None:
                    sink.annotate_moment(
                        ev["event_time"],
                        f"{'・'.join(sorted(blocked_names))}が守る技で防いだ（どのポケモンにもダメージなし）")
                continue
            # 実況の長さの上限（2026-12-14）: 次のイベントまでが短ければ文字数を絞る
            char_limit = self._speech_char_limit(self._pending_render_events, i)
            if char_limit is not None:
                ev["battle_context"] = dict(ev.get("battle_context") or {})
                ev["battle_context"]["speech_char_limit"] = char_limit
                if ev.get("render_context") is not None:
                    ev["render_context"]["speech_char_limit"] = char_limit
            if self._is_redundant_move_used(self._pending_render_events, i):
                log.info("[move_used重複スキップ] t=%.1fs 同じターンの技の実況が直前にあり、"
                         "交代の新情報も無いため実況生成をスキップ", ev["event_time"])
                continue
            bedrock_commentary, bedrock_analysis = _call_bedrock_text(
                self._ec2_url, ev["game_state"], ev["event_type"], history,
                ev["battle_context"], self._classifier, ev["move_log"],
                persona=self._persona,
            )
            if bedrock_commentary:
                commentary = _clean_commentary(bedrock_commentary)
            else:
                phi3_context = bedrock_analysis or ev["game_state"]["ocr_text"]
                try:
                    # samples=3: PokéLLMon論文の"consistent action generation"に着想。
                    # ライブ経路は即時性優先でsamples=1（既定）のままにする
                    commentary = _clean_commentary(
                        self._phi3.generate_commentary(
                            ev["game_state"], bedrock_analysis=phi3_context,
                            battle_context=ev["battle_context"], samples=3))
                except Exception as e:
                    log.error(f"Phi-3 エラー（後付け）: {e}")
                    continue
            if not commentary:
                continue

            # 保留・困惑応答は「AIグリッチ」定型文に差し替える（VOICEVOX合成前・
            # manifest.jsonlに問題テキストを一度も書き込ませない）
            commentary = _replace_glitch_commentary(commentary, persona=self._persona)

            history.append(commentary)
            if len(history) > 5:
                history.pop(0)

            try:
                # self._tts が None＝合成はパス1.2（ADR-011）。合成待ちとして記録する
                wav_bytes = None if self._tts is None else self._tts.generate_wav(commentary)
            except Exception as e:
                log.error(f"音声合成エラー（後付け・{self._tts_engine}）: {e}")
                continue

            entry = self._render_sink.add(ev["event_time"], ev["event_type"], commentary,
                                          wav_bytes, context=ev["render_context"])
            log.info("[レンダ][後付け] #%d %s t=%.1fs (%s) → %s",
                     entry["seq"], ev["event_type"], entry["event_time"],
                     _duration_label(entry), entry["wav"])

        # データウェアハウスの箱（改善ロードマップ「戦況推論強化」続き・2026-08-04）:
        # 勝敗が確定していれば記録済みの全イベント行にバックフィルする。降参終了等で
        # battle_resultが未検出の場合はoutcome=NULLのまま残る（既知の制約・許容）。
        battle_result = getattr(self, "_battle_result", None)
        if match_id and battle_result:
            try:
                backfill_outcome(match_id, battle_result, db_path=self._situation_db_path)
            except Exception as e:
                log.warning(f"戦況ウェアハウス勝敗バックフィルエラー: {e}")
        # 試合サマリーと行動ログ（2026-12-09・対戦傾向の分析用）
        if match_id:
            try:
                match, actions = self._build_match_record(match_id)
                effects = self._build_move_effects(actions)
                record_match(match, actions, db_path=self._situation_db_path, effects=effects)
                log.info("[戦況ウェアハウス] 試合サマリーと行動ログを記録: 行動%d件・技の結果%d件%s",
                         len(actions), len(effects), "（同名ミラー戦）" if match["mirror"] else "")
                # 自分の構築の型（持ち物・特性・技）と、持ち物の発動の使い手（2026-12-10）
                render_sink = getattr(self, "_render_sink", None)
                preview = load_team_preview(render_sink.out_dir) if render_sink is not None else None
                filled = apply_team_sets_to_db(match_id, preview, match.get("build_name"),
                                               db_path=self._situation_db_path)
                if filled is not None:
                    log.info("[戦況ウェアハウス] 構築の型を記録・持ち物の使い手を%d件補完", filled)
            except Exception as e:
                log.warning(f"戦況ウェアハウス 試合サマリー記録エラー: {e}")

    # データウェアハウスの箱の既定保存先。テストでは実データを汚さないよう
    # インスタンス属性 self._situation_db_path で上書きすること（tmp_path等）。
    _situation_db_path = _SITUATION_DEFAULT_DB_PATH

    def _record_situation_snapshot(self, match_id: str | None, ev: dict) -> None:
        """データウェアハウスの箱（改善ロードマップ「戦況推論強化」続き・2026-08-04）に
        1イベント分の状況スナップショットを記録する。記録のみで判断ロジックは無い
        （`src/analytics/situation_warehouse.py`参照）。失敗しても実況生成は止めない。
        """
        if not match_id:
            return
        battle_context = ev.get("battle_context") or {}
        game_state = ev.get("game_state") or {}
        # hp_player_by_slot/hp_opponent_by_slot は自分/相手で分離済みの list[str]（例: ["87%", "45%"]）。
        # sqlite3 は list を直接バインドできない（TypeError: type 'list' is not supported）ため
        # 文字列へ結合してから渡す（実機検証2026-08-06で発覚したバグの修正）。
        hp_player_list = game_state.get("hp_player_by_slot") or []
        hp_opponent_list = game_state.get("hp_opponent_by_slot") or []
        # screens は (名前, 残りターン) のtuple（2026-08-07〜）。TEXT列にはtuple型を
        # 直接バインドできない（hp_player修正と同種のsqlite3エラーになる）ため名前だけ取り出す。
        screens_ctx = battle_context.get("screens") or {}
        screens_player = screens_ctx.get("player")
        screens_opponent = screens_ctx.get("opponent")
        try:
            record_situation({
                "match_id": match_id,
                "event_time": ev.get("event_time"),
                "turn": battle_context.get("turn"),
                "event_type": ev.get("event_type"),
                "player_pokemon": battle_context.get("player_pokemon"),
                "opponent_pokemon": battle_context.get("opponent_pokemon"),
                "weather": battle_context.get("weather"),
                "screens_player": screens_player[0] if screens_player else None,
                "screens_opponent": screens_opponent[0] if screens_opponent else None,
                "trick_room": battle_context.get("trick_room_turns_left"),
                "tailwind_player": (battle_context.get("tailwind") or {}).get("player"),
                "tailwind_opponent": (battle_context.get("tailwind") or {}).get("opponent"),
                "type_hint": battle_context.get("type_hint"),
                "hp_player": " / ".join(hp_player_list) if hp_player_list else None,
                "hp_opponent": " / ".join(hp_opponent_list) if hp_opponent_list else None,
                "field": battle_context.get("field"),
            }, db_path=self._situation_db_path)
        except Exception as e:
            log.warning(f"戦況ウェアハウス記録エラー: {e}")

    def _record_panel_state(self) -> None:
        """レンダーモード時、戦況パネル用スナップショットを states.jsonl に記録する。

        イベント処理後と定期OCR後に呼ばれる。同一状態はRenderSink側で
        デデュープされるため高頻度で呼んでも肥大しない。
        """
        render_sink = getattr(self, "_render_sink", None)
        if render_sink is None or not self._battle_active:
            return
        try:
            state = self._battle_tracker.to_panel_state()
            render_sink.add_state(self._now(), state)
            # 技の対象ヒント用のインメモリ履歴（2026-08-15）。RenderSink同様に
            # 同一状態はスキップして肥大を防ぐ
            history = getattr(self, "_panel_state_history", None)
            if history is not None and (not history or history[-1][1] != state):
                history.append((self._now(), state))
        except Exception as e:
            log.error(f"パネル状態記録エラー: {e}")

    # T{turn}:{ポケモン名}の{技名} 形式（self._move_log の生の格納形式・表示用タグは含まない）
    _MOVE_LOG_ENTRY_RE = re.compile(r"^T\d+:(.+?)の(.+)$")
    # 「(ポケモン名)の メガシンカ！」形式（改善ロードマップ「戦況推論強化」続き・2026-08-04）
    # 旧パターン「(ポケモン)の メガシンカ」は推測に留まり、実機OCRの実文言
    # 「(ポケモン)はメガ(ポケモン)にメガシンカした!」（「の」ではなく「は」〜「に」）
    # と食い違って一度も発火していなかった（2026-08-07・トリックルーム/おいかぜと
    # 同種のバグ。renders/18-12-45_condition_checkの実機ログで確認）。
    _MEGA_EVOLUTION_RE = re.compile(r"(.{2,12})は.{0,12}メガシンカ")

    def _effective_pokemon_types(self, pokemon, classifier) -> list[str] | None:
        """タイプ相性の計算に使うタイプ（改善ロードマップ「戦況推論強化」続き・2026-08-04）。
        優先順:
        1. メガシンカ済みならメガシンカ後のタイプ（姿はメッセージの名前で決めた mega_form、
           無ければ自分の型に登録したメガストーン。X/Y を決められなければ次へ）
        2. 選出入力に登録したすがた（ヒスイバクフーン＝ほのお/ゴースト 等・2026-12-10）。
           自分は型、相手は選出入力の相手のすがた
        3. 図鑑DBの通常タイプ（基本のすがた）"""
        own = self._own_set_for(pokemon)
        if own is None:
            own = self._opponent_set_for(pokemon)
        if getattr(pokemon, "mega_evolved", False):
            form = find_mega_form(pokemon.name, text=getattr(pokemon, "mega_form", "") or "",
                                  stone=own.get("item") if own else None)
            if form:
                return list(form["types"])
        if own and own.get("form"):
            info = form_info(pokemon.name, own["form"])
            if info and info["types"]:
                return info["types"]
        return classifier.get_pokemon_types(pokemon.name)

    def _own_team_sets(self) -> list[dict]:
        """自分の型（選出入力の own_sets、無ければ構築名のプリセット）。最初に使うときに
        読んで覚えておく（2026-12-10）。読めなければ空。"""
        cached = getattr(self, "_own_sets_cache", None)
        if cached is not None:
            return cached
        sets: list[dict] = []
        render_sink = getattr(self, "_render_sink", None)
        video_path = getattr(self, "_video_path", None)
        if render_sink is not None:
            try:
                preview = load_team_preview(render_sink.out_dir)
                match_id = Path(video_path).stem if video_path else None
                build_name = find_match_info(match_id, render_sink.out_dir).get("build_name") if match_id else None
                sets = team_sets_for_match(preview, build_name)
                if sets:
                    log.info("[自分の型] %s",
                             " / ".join(f"{e['pokemon']}{'(' + e['form'] + ')' if e['form'] else ''}"
                                        f"{' @' + e['item'] if e['item'] else ''}" for e in sets))
            except Exception as e:
                log.warning(f"自分の型の読み込みエラー: {e}")
        self._own_sets_cache = sets
        return sets

    def _own_moves_for(self, name: str) -> set[str]:
        """自分の型に登録したそのポケモンの技（登録が無ければ空・2026-12-11）。
        同名ミラー戦で、技からどちらの個体が使ったかを判断するのに使う。"""
        for e in self._own_team_sets():
            if e.get("pokemon") == name:
                return {m for m in e.get("moves") or [] if m}
        return set()

    def _opponent_team_sets(self) -> list[dict]:
        """相手のすがた（選出入力の opponent_sets）。最初に使うときに読んで覚えておく。"""
        cached = getattr(self, "_opponent_sets_cache", None)
        if cached is not None:
            return cached
        sets: list[dict] = []
        render_sink = getattr(self, "_render_sink", None)
        if render_sink is not None:
            try:
                sets = opponent_sets_for_match(load_team_preview(render_sink.out_dir))
                if sets:
                    log.info("[相手のすがた] %s", " / ".join(f"{e['pokemon']}({e['form']})" for e in sets))
            except Exception as e:
                log.warning(f"相手のすがたの読み込みエラー: {e}")
        self._opponent_sets_cache = sets
        return sets

    def _opponent_set_for(self, pokemon) -> dict | None:
        """相手の場・控えのポケモンなら、選出入力に登録したすがた（無ければ None）。
        持ち物は分からないので form だけ使う。"""
        tracker = getattr(self, "_battle_tracker", None)
        if tracker is None or not any(p is pokemon for p in tracker._opponent):
            return None
        for e in self._opponent_team_sets():
            if e.get("pokemon") == pokemon.name:
                return {"pokemon": e["pokemon"], "form": e.get("form", "")}
        return None

    def _own_set_for(self, pokemon) -> dict | None:
        """自分の場・控えのポケモンなら、そのポケモンの型（無ければ None）。
        同名ミラーでも相手の個体に自分の型を使わないよう、自分側のリストに入っているかで見る。"""
        tracker = getattr(self, "_battle_tracker", None)
        if tracker is None or not any(p is pokemon for p in tracker._player):
            return None
        for e in self._own_team_sets():
            if e.get("pokemon") == pokemon.name:
                return e
        return None

    def _find_mega_slot(self, name_text: str, before: str = "") -> "FieldPokemon | None":
        """メガシンカのメッセージ「(相手の)Xは …にメガシンカした!」の X の個体を探す。

        「相手の」が付いていれば相手側、無ければ自分側から探す（2026-12-11）。以前は
        名前だけで自分側→相手側の順に探していたため、同名ミラー戦（16-24-34: 両方に
        ライチュウ）で相手のメガシンカを自分の個体に付ける恐れがあった。その側に
        見つからなければ従来どおり両方から探す（「相手の」の読み違い対策）。
        """
        tracker = self._battle_tracker
        is_opp = any(k in name_text or k in before for k in ("相手", "あいて"))
        name = re.sub(r"^.*の", "", name_text) or name_text
        slots = tracker._opponent if is_opp else tracker._player
        for slot in slots:
            if tracker._fuzzy_name_match(slot.name, name):
                return slot
        return tracker._find_slot(name)

    def _update_mega_evolution(self, ocr_results: list[dict],
                                frame: "np.ndarray | None" = None) -> None:
        """OCR結果から「〜のメガシンカ」メッセージを検出し、該当ポケモンの
        `mega_evolved`フラグを立てる（改善ロードマップ「戦況推論強化」続き・2026-08-04）。
        フォーム名（X/Y等）まで正確にOCRから拾うのは信頼度が低いと想定されるため、
        「メガシンカした事実」の検出のみ行う。タイプ上書きは`mega_forms.py`に該当
        エントリがあれば適用され、無ければ通常タイプのまま（段階的な設計）。

        2026-08-29拡張: メガシンカ専用の変身アニメーション（数秒間、他の攻防は
        発生しない）が従来無実況だったユーザー指摘を受け、検出時に専用の実況
        イベント（mega_evolution）を1回だけディスパッチする。`mega_evolved`が
        既にTrueなら再ディスパッチしない（フラグ自体が複数フレーム検出への
        自然なデバウンスを兼ねる）。Zワザ/ダイマックス/テラスタルも将来的に
        同様の専用イベントとして追加予定（画面文言未確認のため今回は見送り）。
        """
        joined = "".join(r.get("text", "") for r in ocr_results)
        m = self._MEGA_EVOLUTION_RE.search(joined)
        if not m:
            return
        slot = self._find_mega_slot(m.group(1).strip(), joined[max(0, m.start() - 6):m.start()])
        if slot and not slot.mega_evolved:
            slot.mega_evolved = True
            # X/Y/Z はメッセージの姿の名前で決める。読めなければ自分の型のメガストーン
            # （2026-12-10。どちらでも決められなければ空のまま）
            own = self._own_set_for(slot)
            form = find_mega_form(slot.name, text=joined[m.start():m.end() + 12],
                                  stone=own.get("item") if own else None)
            slot.mega_form = form["mega"] if form else ""
            side = "player" if slot in self._battle_tracker._player else "opponent"
            log.info("[戦況] %s メガシンカ検出（%s）", slot.name, side)
            self._record_action("mega_evolution", side, slot.name)
            self._dispatch_mega_evolution_commentary(slot.name, side, ocr_results, frame)

    def _latest_move_type_hint(self, classifier, on_field_p: list, on_field_o: list
                                ) -> tuple[str | None, dict[str, str]]:
        """直近の技ログエントリから、実際に使われた技のタイプで相性を計算する
        （2026-08-04追加: 攻撃側の持ちタイプだけでは拾えないカバー技への対応。実機で
        「メタグロスのじだんだ（じめん技）はドドゲザン（あく/はがね）にバツグンのはずが、
        メタグロス自身のタイプ（はがね/エスパー）基準のヒントしか無くLLMが誤答した」
        実例を受けて追加。取得できた場合はこちらを優先表示する）。

        戻り値は (即断定してよいヒント文字列 or None, 対象候補dict[対象名, ヒント文字列])。
        ダブルバトル等で場の相手（防御側）が2体以上いる場合、対象を見ずに「最初に
        見つかった等倍じゃない方」を「実際に使った」と断定していたバグへの対策
        （2026-08-20修正: renders/2026-08-18_22-24-52の実機検証で発覚——ねっぷう
        （ほのお）がブリジュラス（はがね/ドラゴン・等倍）に当たったのに、場にいた
        別のペリッパー（みず/ひこう・いまひとつ）が先にヒットして誤断定していた）。
        対象が1体だけなら曖昧さが無いので即座に断定し、2体以上いる場合は断定を
        見送って候補dictだけ返す。呼び出し側（`_generate_posthoc_commentary`）が
        技の直後の観測（`_infer_primary_target_name`）で対象を確定させてから、
        候補dictの中から正しい1件を選び直す。
        """
        move_log = getattr(self, "_move_log", None)
        if not move_log:
            return None, {}
        m = self._MOVE_LOG_ENTRY_RE.match(move_log[-1])
        if not m:
            return None, {}
        pokemon_name, move_name = m.group(1), m.group(2)
        # 変化技（リフレクター/おいかぜ/トリックルーム/まもる等）はダメージを与えない
        # ためタイプ相性という概念自体が無意味。判定なしで計算すると「フシギバナの
        # リフレクターはメタグロスに4分の1」のような意味不明な文言をBedrockに渡して
        # しまい、壁が弱まった/消えたと誤解釈するハルシネーションを誘発していた
        # （2026-08-07発見・renders/07-03-23-34-29_condition_check_fixの実機検証）。
        if classifier.get_move_category(move_name) == "変化":
            return None, {}
        move_type = classifier.get_move_type(move_name)
        # ウェザーボール: 天候下ではDBのベース値（ノーマル）ではなく実際に発動する
        # タイプに上書きする（無天候時はDB値のまま）。効果が「等倍」でタイプ相性の
        # 行が出ない場合でも、タイプ自体は必ず伝える（weather_type_note）。
        # LLMは天候情報を渡されても「ウェザーボールは天候でタイプが変わる」という
        # 知識までは自力で結びつけてくれるとは限らない（実機確認・renders/2026-06-07_12-48-22
        # で「水のウェザーボール」と誤って実況していた）ため、事実として明示する。
        weather_type_note: str | None = None
        if move_name == "ウェザーボール":
            weather = getattr(self._battle_tracker, "_weather", None)
            resolved = _WEATHER_BALL_TYPE_BY_WEATHER.get(weather)
            if resolved:
                move_type = resolved
                weather_type_note = f"天候「{weather}」により{move_name}は{resolved}タイプになっている"
        if not move_type:
            return weather_type_note, {}
        p_names = {p.name for p in on_field_p}
        o_names = {p.name for p in on_field_o}
        if pokemon_name in p_names:
            defenders = on_field_o
        elif pokemon_name in o_names:
            defenders = on_field_p
        else:
            return weather_type_note, {}

        candidates: dict[str, str] = {}
        for defender in defenders:
            d_types = self._effective_pokemon_types(defender, classifier)
            if not d_types:
                continue
            label = describe_matchup(move_type, d_types)
            if label != "等倍":
                candidates[defender.name] = (
                    f"（実際に使った）{pokemon_name}の{move_name}は{defender.name}に{label}")

        if not candidates:
            return weather_type_note, {}
        if len(defenders) == 1:
            # 対象が1体のみなら曖昧さが無いので即座に断定してよい
            matchup = next(iter(candidates.values()))
            hint = f"{weather_type_note} / {matchup}" if weather_type_note else matchup
            return hint, {}
        # 対象が複数いる場合は断定せず、候補だけ返す（呼び出し側が事後観測で確定させる）
        return weather_type_note, candidates

    def _latest_move_effect_hint(self, classifier) -> str | None:
        """直近の技ログエントリの効果テキストをRAGで取得する（2026-08-14新設）。

        パス1検証（`docs/manual/pass1-verification-ng-findings.md`）で「技の効果に
        関する事実誤認」（おいかぜ/めいそう等の変化技をダメージ技として説明する等）が
        累計最頻のNGパターンと判明したための対策。`_latest_move_type_hint`と同じ
        「直近の技ログ1件だけを見る」設計だが、こちらは変化技（型ヒントでは除外する
        対象）にこそ意味がある情報のため独立して評価する。

        DBのeffectがNULL（PokeAPIキャッシュに日本語flavor_textが無い技）の場合、
        `_CHARGE_MOVE_NOTES`にあれば代わりにそちらを使う（2026-08-20新設・
        エレクトロビームの溜め技誤実況対策。詳細は`_CHARGE_MOVE_NOTES`のコメント参照）。
        """
        move_log = getattr(self, "_move_log", None)
        if not move_log:
            return None
        m = self._MOVE_LOG_ENTRY_RE.match(move_log[-1])
        if not m:
            return None
        move_name = m.group(2)
        effect = classifier.get_move_effect(move_name) or _CHARGE_MOVE_NOTES.get(move_name)
        if not effect:
            return None
        return f"{move_name}: {effect}"

    def _latest_move_target_type(self, classifier) -> str | None:
        """直近の技ログエントリの対象範囲（自分自身/相手単体/相手全体等）をDBから
        取得する（2026-08-16新設）。`_latest_move_effect_hint`と同じ「直近の技ログ
        1件だけを見る」設計。

        move_target_hint（技の対象誤認対策）が事後観測のみに頼っていたため、
        つるぎのまい等の自分対象技・全体対象の範囲技で対象を誤爆する問題があった。
        技そのものの対象範囲というPython側で確定できる事実を先に渡すことで、
        観測が無い/薄いケースでも誤爆を減らす。
        """
        move_log = getattr(self, "_move_log", None)
        if not move_log:
            return None
        m = self._MOVE_LOG_ENTRY_RE.match(move_log[-1])
        if not m:
            return None
        return classifier.get_move_target(m.group(2))

    def _compute_type_hint(self) -> str | None:
        """場に出ている自分/相手ポケモンのタイプ相性ヒントを計算する
        （Cicero型アーキテクチャ・改善ロードマップ「戦況推論強化」2026-08-04）。

        LLMにタイプ相性の計算を推測させず、Python側で確定計算した結果だけを事実として
        渡すことでハルシネーション対策にする（src/pokedb/type_chart.py参照）。
        「等倍」は情報量が無いため省略し、目立つ相性（バツグン/いまひとつ/こうかなし等）
        のみ返す。攻撃側の「持っているタイプ」をそのままSTAB技のタイプ相性として使う
        簡易計算がベースだが、直近で実際に使われた技が分かる場合は`_latest_move_type_hint`
        （カバー技にも対応）を優先して先頭に含める。
        """
        classifier = getattr(self, "_classifier", None)
        if classifier is None:
            return None

        def _matchup_lines(attackers: list, defenders: list) -> list[str]:
            # 2026-08-15検証: 「メタグロス(はがね/エスパー)のはがね技はいまひとつ」を
            # setでラベルだけまとめて技タイプ名を省略した結果、LLMが「エスパー技も
            # いまひとつ」と両方のタイプに誤って敷衍した実例あり（実質等倍なのに）。
            # タイプ名を明示してどの技タイプの話か曖昧さを無くす
            lines: list[str] = []
            for attacker in attackers:
                a_types = self._effective_pokemon_types(attacker, classifier)
                if not a_types:
                    continue
                for defender in defenders:
                    d_types = self._effective_pokemon_types(defender, classifier)
                    if not d_types:
                        continue
                    for t in a_types:
                        label = describe_matchup(t, d_types)
                        if label == "等倍":
                            continue
                        lines.append(f"{attacker.name}の{t}技は{defender.name}に{label}")
            return lines

        on_field_p = [p for p in self._battle_tracker._player if p.on_field and not p.fainted]
        on_field_o = [p for p in self._battle_tracker._opponent if p.on_field and not p.fainted]
        lines = _matchup_lines(on_field_p, on_field_o) + _matchup_lines(on_field_o, on_field_p)

        move_hint, move_candidates = self._latest_move_type_hint(classifier, on_field_p, on_field_o)
        if move_hint:
            lines = [move_hint] + lines
        # 対象が複数いて即断定を見送った場合の候補（2026-08-20）。呼び出し側が
        # battle_context["_type_hint_candidates"] に積んで、事後観測で対象確定後に
        # 正しい1件を選び直せるようにする
        self._last_type_hint_candidates = move_candidates

        return " / ".join(lines[:4]) if lines else None

    def _render_context(self, battle_context: dict | None) -> dict | None:
        """レンダリング素材のマニフェストに記録する戦況サマリーを組み立てる。

        台本パス（ADR-009・ギャップフィラー生成）がイベント間の戦況を
        把握できるようにするための情報。レンダーモード以外では None。
        """
        if self._render_sink is None:
            return None
        ctx: dict = {"move_log": self._move_log_display(5)}
        if battle_context:
            ctx["turn"] = battle_context.get("turn")
            ctx["player"] = battle_context.get("player_pokemon")
            ctx["opponent"] = battle_context.get("opponent_pokemon")
            if "faint_side" in battle_context:
                # 改善ロードマップ③（表情連動）用: "player"=自分が倒れた／
                # "opponent"=相手を倒した／None=判定不能。VMC操作スクリプトが
                # manifest.jsonlのcontext.faint_sideを見て表情を選び分ける
                ctx["faint_side"] = battle_context["faint_side"]
            if "battle_result" in battle_context:
                # 改善ロードマップ③（表情連動）用: "勝ち"/"負け"。battle_end時の
                # 表情（喜び/哀しみ）選択に使う
                ctx["battle_result"] = battle_context["battle_result"]
            if "battle_surrendered" in battle_context:
                # 降参による決着（2026-08-15）: manifest.jsonlで実機確認できるようにする
                ctx["battle_surrendered"] = battle_context["battle_surrendered"]
            if "type_hint" in battle_context:
                # 戦況推論強化（2026-08-04）用: manifest.jsonlで実機確認できるようにする
                ctx["type_hint"] = battle_context["type_hint"]
            if "move_effect_hint" in battle_context:
                # 技効果ヒントRAG（2026-08-14）用: manifest.jsonlで実機確認できるようにする
                ctx["move_effect_hint"] = battle_context["move_effect_hint"]
            if "move_range_hint" in battle_context:
                # 技の対象範囲ヒント（2026-08-16）用: manifest.jsonlで実機確認できるようにする
                ctx["move_range_hint"] = battle_context["move_range_hint"]
            if "condition_hint" in battle_context:
                ctx["condition_hint"] = battle_context["condition_hint"]
            if "team_preview_hint" in battle_context:
                # 選出前チームプレビュー（2026-08-24）用: 台本パス（_build_script_prompt）
                # がイベントのcontext経由で拾えるようにする
                ctx["team_preview_hint"] = battle_context["team_preview_hint"]
        return ctx

    def _speak_async(self, commentary: str, event_type: str = "unknown",
                     event_time: float | None = None,
                     context: dict | None = None) -> None:
        """VOICEVOX 音声合成・再生を別スレッドで実行する（メインループをブロックしない）。
        前の再生が残っていれば停止してから新しい音声を流す。

        レンダリング素材出力モード（--render-out）では再生せず、WAV保存＋
        マニフェスト追記に切り替わる。event_time はイベント検知時点の動画内時刻。
        呼び出し元スレッドで確定させる（合成スレッド内では動画が先に進んでいるため）。
        context はマニフェストに記録する戦況サマリー（``_render_context()``）。
        """
        if event_time is None:
            event_time = self._now()

        def _run() -> None:
            try:
                t0 = time.perf_counter()
                # self._tts が None＝合成はパス1.2（ADR-011・素材出力モード専用＝下で保存して終わる）
                wav_bytes = None if self._tts is None else self._tts.generate_wav(commentary)
                if wav_bytes is not None:
                    log.debug(f"音声合成完了 ({time.perf_counter()-t0:.2f}s): {len(wav_bytes)} bytes")
            except requests.exceptions.ConnectionError:
                log.error("音声合成エンジン（%s）に接続できません。起動を確認してください。",
                          self._tts_engine)
                return
            except Exception as e:
                log.error(f"音声合成エラー（{self._tts_engine}）: {e}")
                return
            # レンダリング素材出力モード: 再生せず保存して終了
            if self._render_sink is not None:
                try:
                    entry = self._render_sink.add(event_time, event_type, commentary,
                                                  wav_bytes, context=context)
                    log.info("[レンダ] #%d %s t=%.1fs (%s) → %s",
                             entry["seq"], event_type, entry["event_time"],
                             _duration_label(entry), entry["wav"])
                except Exception as e:
                    log.error(f"レンダ素材保存エラー: {e}")
                return
            # 前の再生が残っていれば停止
            self._player.stop()
            try:
                t0 = time.perf_counter()
                self._player.play(wav_bytes)
                log.debug(f"再生完了 ({time.perf_counter()-t0:.2f}s)")
            except Exception as e:
                log.error(f"音声再生エラー: {e}")

        self._speech_thread = threading.Thread(target=_run, daemon=True)
        self._speech_thread.start()

    # 状態異常アイコンとして画面に表示される単語（OCRで単体トークンとして検出される）
    _STATUS_ICON_WORDS: frozenset[str] = frozenset({"まひ", "やけど", "どく", "もうどく", "ねむり", "こおり", "こんらん"})
    # per-pokemon 状態異常アイコンエリア（絶対座標 1920x1080 基準 / visualize_coords.py と同値）
    _STATUS_ICON_AREAS: dict[tuple[str, int], dict] = {
        ("opponent", 0): dict(x1=1135, x2=1215, y1=20,  y2=80),
        ("opponent", 1): dict(x1=1535, x2=1615, y1=20,  y2=80),
        ("player",   0): dict(x1=105,  x2=170,  y1=900, y2=960),
        ("player",   1): dict(x1=505,  x2=570,  y1=900, y2=960),
    }
    # 特性・道具発動メッセージエリア（絶対座標 1920x1080 基準 / visualize_coords.py と同値）
    _ABILITY_MSG_AREAS: dict[str, dict] = {
        "player": dict(x1=0,    x2=555,  y1=450, y2=570),
        "opp":    dict(x1=1365, x2=1920, y1=450, y2=570),
    }

    def _sync_status_from_ocr_bbox(self, ocr_results: list[dict], frame_h: int, frame_w: int) -> None:
        """OCRテキストの bbox 位置から状態異常アイコンを検出してトラッカーに反映する。
        YOLOモデルが状態異常アイコンを取りこぼした場合の補完として機能する。
        per-pokemon エリア（visualize_coords.py の STATUS_ICON_CHAMP と同値）でスロットを判定する。
        """
        scale_x = 1920 / frame_w
        scale_y = 1080 / frame_h
        for r in ocr_results:
            text = r["text"].strip()
            if text not in self._STATUS_ICON_WORDS:
                continue
            bbox = r.get("bbox")
            if not bbox:
                continue
            # bbox は [[x1,y1],[x2,y2],[x3,y3],[x4,y4]] 形式 → 1920x1080 スケールに正規化
            cx = sum(p[0] for p in bbox) / 4 * scale_x
            cy = sum(p[1] for p in bbox) / 4 * scale_y
            for (side, slot), area in self._STATUS_ICON_AREAS.items():
                if area["x1"] <= cx <= area["x2"] and area["y1"] <= cy <= area["y2"]:
                    log.debug(f"[状態異常OCR] {text} → {side} slot{slot} (cx={cx:.0f}, cy={cy:.0f})")
                    self._battle_tracker.update_status_from_yolo(side, text, slot)
                    break

    def _scan_ability_msg(self, ocr_results: list[dict], frame_h: int, frame_w: int) -> dict[str, str]:
        """特性・道具発動メッセージエリアのOCRテキストを収集して返す。
        Returns:
            {"player": "テキスト", "opp": "テキスト"}  存在するsideのみ含む
        """
        scale_x = 1920 / frame_w
        scale_y = 1080 / frame_h
        buckets: dict[str, list[str]] = {"player": [], "opp": []}
        for r in ocr_results:
            if r.get("confidence", 0) < 0.3:
                continue
            bbox = r.get("bbox")
            if not bbox:
                continue
            cx = sum(p[0] for p in bbox) / 4 * scale_x
            cy = sum(p[1] for p in bbox) / 4 * scale_y
            for side, area in self._ABILITY_MSG_AREAS.items():
                if area["x1"] <= cx <= area["x2"] and area["y1"] <= cy <= area["y2"]:
                    buckets[side].append(r["text"].strip())
                    break
        return {side: " ".join(tokens) for side, tokens in buckets.items() if tokens}

    def _update_switch_out(self, ocr_results: list[dict]) -> None:
        """「〜は戻っていく」「〇〇\n戻れ！」テキストを検出してポケモンを場から降ろす。

        とんぼがえり・Uターン等の交代技ではフェーズが switch_select を経由しないため、
        テキストパターンで交代を検出して on_field=False を即時反映する。
        例: "ゴリランダーは / ともの元へ / 戻っていく"
        Champions交代: "オオニューラ / (もと) / 戻れ！" → PokeClassifierで名前を特定
        """
        texts = [r["text"].strip() for r in ocr_results if r["confidence"] >= 0.3]

        # パターン1: 「〜は戻っていく」（とんぼがえり等の交代技）
        # 例: "ゴリランダーは" → "ゴリランダー"
        # ⚠️ ゲートは「戻って」（連用形）に限定する。旧実装は「戻」1文字含有で
        # ゲートしていたため、「しろいハーブで ステータスを 元に戻した」（アイテム回復
        # メッセージ）や「攻撃から 身を守った」のOCR誤読断片「戻る」にも誤反応し、
        # set_not_on_field の無条件両側検索で無関係なポケモンを誤ベンチ化していた
        # （実機: 20-14-17でオンバーン/オオニューラが一時誤ベンチ化・自己修復。
        #   07-00-19では自分のオオニューラが試合終了まで誤ベンチのまま残留）。
        if any("戻って" in t for t in texts):
            for text in texts:
                if text.endswith("は") and len(text) >= 3:
                    # 読み違えた名前のままだと場のポケモンが見つからない（2026-12-29実機:
                    # 「ボリゴンスは…戻っていく」でポリゴンＺが場に残り、代わりに出た
                    # ポケモンとHPの左右が入れ替わった）
                    raw = text[:-1]
                    pokemon_name_candidate = (
                        (self._classifier and self._classifier.match_pokemon_name(raw)) or raw)
                    found = self._battle_tracker.set_not_on_field(pokemon_name_candidate)
                    if found:
                        log.info(f"[交代検知] {pokemon_name_candidate} が場から退いた（「戻っていく」テキスト検出）")
                        phase = getattr(self, "_phase_classifier", None)
                        if phase is not None and any(
                                s.name == pokemon_name_candidate and not s.on_field
                                for s in self._battle_tracker._player):
                            phase.expect_replacement()

        # パターン2: 「〇〇\n戻れ！」（Champions式コマンド交代）
        # OCR結合テキストに "戻れ" が含まれる場合、MSG ROI内のトークンを縦順にスキャンして
        # PokeClassifierで前方のポケモン名を特定する（「もと」等のノイズトークンをスキップ）
        if not any("戻れ" in t for t in texts) or not self._classifier:
            return
        roi_tokens: list[tuple[float, str]] = []
        for r in ocr_results:
            if r["confidence"] < 0.3 or not r.get("bbox"):
                continue
            cx = (r["bbox"][0][0] + r["bbox"][2][0]) / 2
            cy = (r["bbox"][0][1] + r["bbox"][2][1]) / 2
            if cx < BattleMessageParser.MSG_X_MAX and BattleMessageParser.MSG_Y_MIN < cy < BattleMessageParser.MSG_Y_MAX:
                roi_tokens.append((cy, r["text"].strip()))
        roi_tokens.sort()
        for i, (_, tok_text) in enumerate(roi_tokens):
            if "戻れ" not in tok_text:
                continue
            # "戻れ" トークンの前方（最大4つ）からPokeClassifierで名前を特定
            for j in range(max(0, i - 4), i):
                candidate = roi_tokens[j][1].rstrip("！!」、")
                result = self._classifier.classify(candidate)
                if result and result.canonical_ja and result.score >= 80:
                    # 「〇〇 戻れ！」は自分のコマンド交代のみ（相手は「引っこめた」形式）
                    found = self._battle_tracker.mark_bench_by_name(result.canonical_ja, side="player")
                    if found:
                        log.info(f"[交代検知] {result.canonical_ja} が場から退いた（戻れ検出）")
                    break

    def _note_sendout(self, side: str, name: str) -> None:
        """メッセージ由来の繰り出しを履歴に記録する（battle_startリセット後の引き継ぎ用）。"""
        now = self._now()
        self._recent_sendouts = [(t, s, n) for (t, s, n) in self._recent_sendouts
                                 if now - t <= 60.0]
        self._recent_sendouts.append((now, side, name))
        # 交代ヒント用の全動画履歴（2026-08-15）。同一繰り出しのOCR揺れによる
        # 二重記録（「ペリッパー」「ペリッパーー」等が正規化後に連続する）をデデュープ
        history = getattr(self, "_sendout_history", None)
        if history is not None:
            if not (history and history[-1][1:] == (side, name)
                    and now - history[-1][0] < 15.0):
                history.append((now, side, name))
                self._record_action("switch_in", side, name)

    _ACTION_SIDE_LABELS = {"player": "自分", "opponent": "相手", "自分": "自分", "相手": "相手",
                           "自分側": "自分", "相手側": "相手"}
    # 同じポケモンの気絶をこの秒数以内に重ねて拾ったら1件にまとめる（さいきのいのりで
    # 復活して再び倒れる正当なケースは、少なくとも1ターン以上あとになる）
    _FAINT_ACTION_DEDUP_SEC = 30.0
    # 同名ミラー戦で、同じターン・同じ技の「相手の」付きの読みが、先に自分の技として
    # 記録した読みからこの秒数より後なら、同じメッセージの読み直しではなく相手が
    # 別に使った技とみなす（2026-12-11）。1つのメッセージは2秒ほどで消えるため
    _MIRROR_REREAD_SEC = 3.0

    def _record_action(self, kind: str, side: str | None, pokemon: str,
                       detail: str | None = None, entry: str | None = None,
                       tentative: bool = False, turn: str | None = None) -> None:
        """戦況DBの行動ログ（actionsテーブル・2026-12-09）に1件積む。

        side は "player"/"opponent"/"自分"/"相手"/None のどれでもよい（"自分"/"相手"に揃える）。
        entry は技ログの文字列（"T3:ガブリアスのじしん"）で、使い手の後付け修正と
        効果タグ（_move_effectiveness）の突き合わせに使う。
        """
        log_ = getattr(self, "_action_log", None)
        if log_ is None:
            return
        tracker = getattr(self, "_battle_tracker", None)
        if turn is None:
            turn = str(tracker.game_turn) if tracker is not None else None
        side_label = self._ACTION_SIDE_LABELS.get(side) if side else None
        now = float(self._now())
        if kind == "faint" and any(
                a["kind"] == "faint" and a["side"] == side_label and a["pokemon"] == pokemon
                and a["event_time"] is not None
                and now - a["event_time"] <= self._FAINT_ACTION_DEDUP_SEC
                for a in log_):
            # 同じ気絶メッセージを誤読違い（ゼグレイプ/ゼグレイブ）で2回拾った（2026-12-10）
            return
        log_.append({
            "event_time": round(now, 3),
            "turn": turn,
            "side": side_label,
            "pokemon": pokemon,
            "kind": kind,
            "detail": detail,
            "entry": entry,
            "tentative": bool(tentative),
        })

    def _log_starting_lineup(self) -> None:
        """バトル開始時に場にいるポケモンを行動ログの繰り出しとして積む（2026-12-09）。

        先発の繰り出しメッセージは battle_start より前に出るため、事前検出キャッシュ
        経由で登録され _note_sendout を通らないことがある（実機: 先発の繰り出しが
        行動ログに1件も無い試合があった）。直前に同じ繰り出しを積んでいれば重複させない。
        """
        log_ = getattr(self, "_action_log", None)
        if log_ is None:
            return
        now = self._now()
        recent = {(a["side"], a["pokemon"]) for a in log_
                  if a["kind"] == "switch_in" and a["event_time"] is not None
                  and now - a["event_time"] <= self._SENDOUT_CARRYOVER_SEC}
        tracker = self._battle_tracker
        for side, slots in (("player", tracker._player), ("opponent", tracker._opponent)):
            for slot in slots:
                if slot.on_field and not slot.fainted:
                    if (self._ACTION_SIDE_LABELS[side], slot.name) not in recent:
                        self._record_action("switch_in", side, slot.name)

    def _is_same_name_mirror(self, name: str) -> bool:
        """自分側と相手側の両方に同じ名前のポケモンがいるか（同名ミラー戦）。"""
        tracker = self._battle_tracker
        return (any(s.name == name for s in tracker._player)
                and any(s.name == name for s in tracker._opponent))

    def _start_first_turn(self) -> None:
        """バトル開始（最初のコマンド画面）をT1の開始として数える（2026-12-10）。

        BattlePhaseClassifier は battle_start の直後に T1 の turn_start を出さないため、
        ここで game_turn を 1 にする。先発の繰り出しは _log_starting_lineup で T0 として
        先に記録済み。
        """
        tracker = self._battle_tracker
        if tracker.game_turn == 0:
            tracker.game_turn = 1
            tracker.record_turn_snapshot()
            log.info("[ターン] T1 開始（バトル開始）")

    def _build_match_record(self, match_id: str) -> tuple[dict, list[dict]]:
        """戦況DBの matches / actions に書く内容を組み立てる（2026-12-09）。"""
        tracker = self._battle_tracker
        actions: list[dict] = []
        effectiveness = getattr(self, "_move_effectiveness", {})
        faint_logged: set[tuple[str, str]] = set()
        for a in getattr(self, "_action_log", []):
            row = {k: a.get(k) for k in ("event_time", "turn", "side", "pokemon", "kind", "detail")}
            row["tentative"] = 1 if a.get("tentative") else 0
            entry = a.get("entry")
            if entry:
                # 使い手を後付け修正した技は、修正後の文字列で効果タグが付いていることがある
                fixed = f"{entry.split(':', 1)[0]}:{a.get('pokemon')}の{a.get('detail')}"
                row["effectiveness"] = effectiveness.get(entry) or effectiveness.get(fixed)
            if a.get("kind") == "faint":
                faint_logged.add((a.get("side"), a.get("pokemon")))
            actions.append(row)
        # 最初の行動より前に繰り出しが記録されていないポケモン（画面の名前表示など、
        # メッセージ以外で場に出たと分かったもの）は、最初の行動の直前に推定の繰り出しを補う。
        # 試合全体で繰り出しの有無を見ると、一度引っ込めて後から出し直した先発が
        # 「繰り出し済み」扱いになり、先発の繰り出しが抜ける（2026-12-10 実機で発見）
        seen_switch: set[tuple] = set()
        filled: list[dict] = []
        for row in actions:
            key = (row["side"], row["pokemon"])
            if row["kind"] == "switch_in":
                seen_switch.add(key)
            elif row["side"] and row["pokemon"] and key not in seen_switch:
                seen_switch.add(key)
                filled.append({"event_time": row["event_time"], "turn": row["turn"],
                               "side": row["side"], "pokemon": row["pokemon"],
                               "kind": "switch_in", "detail": None,
                               "effectiveness": None, "tentative": 1})
            filled.append(row)
        actions = filled
        # 気絶メッセージを取りこぼしてHPなど別経路で気絶が確定したポケモンも行動ログに残す
        # （時刻は分からないのでNULL・末尾に置く）
        for side_label, slots in (("自分", tracker._player), ("相手", tracker._opponent)):
            for slot in slots:
                if slot.fainted and (side_label, slot.name) not in faint_logged:
                    actions.append({"event_time": None, "turn": None, "side": side_label,
                                    "pokemon": slot.name, "kind": "faint", "detail": None,
                                    "effectiveness": None, "tentative": 0})
        self._label_switch_ins(actions)
        for i, row in enumerate(actions, start=1):
            row["seq"] = i

        def _names(side: str) -> list[str]:
            slots = tracker._player if side == "自分" else tracker._opponent
            names = [s.name for s in slots]
            for row in actions:
                if row["side"] == side and row["kind"] == "switch_in" and row["pokemon"] not in names:
                    names.append(row["pokemon"])
            return names

        player_team, opponent_team = _names("自分"), _names("相手")
        preview = None
        render_sink = getattr(self, "_render_sink", None)
        if render_sink is not None:
            preview = load_team_preview(render_sink.out_dir)
        # 構築名・レギュレーション（ランチャーで手入力・match_info.json）と選出前の6匹
        # （team_preview.json・自分の6匹が空なら構築名のプリセットで補う）・2026-12-10
        manual = find_match_info(match_id, render_sink.out_dir if render_sink is not None else None)
        info = match_info_for_db(preview, manual.get("build_name"))
        rating = getattr(self, "_match_rating", None) or {}
        player_preview = info["player_preview"].split(" / ") if "player_preview" in info else []
        opponent_preview = info["opponent_preview"].split(" / ") if "opponent_preview" in info else []
        mirror = bool((set(player_team) | set(player_preview))
                      & (set(opponent_team) | set(opponent_preview)))
        match = {
            "match_id": match_id,
            "recorded_at": datetime.now().isoformat(timespec="seconds"),
            "game_mode": getattr(self, "_game_mode", None),
            "outcome": getattr(self, "_battle_result", None),
            "surrendered": 1 if getattr(self, "_battle_surrendered", False) else 0,
            "turns": tracker.game_turn,
            "player_team": " / ".join(player_team) or None,
            "opponent_team": " / ".join(opponent_team) or None,
            "player_preview": " / ".join(player_preview) or None,
            "opponent_preview": " / ".join(opponent_preview) or None,
            "mirror": 1 if mirror else 0,
            "build_name": manual.get("build_name"),
            "regulation": manual.get("regulation"),
            # 録画の最後の結果画面から読んだレート（_read_match_rating）
            "rating_before": rating.get("rating_before"),
            "rating_after": rating.get("rating_after"),
            "rating_delta": rating.get("rating_delta"),
        }
        return match, actions

    @staticmethod
    def _turn_number(turn) -> int | None:
        try:
            return int(turn)
        except (TypeError, ValueError):
            return None

    @classmethod
    def _label_switch_ins(cls, actions: list[dict]) -> None:
        """繰り出し（switch_in）の detail に種類を入れる（2026-12-10）。

        - 先発: T0（バトル開始前）の繰り出し
        - ひんし後: 同じ側の気絶のあと、その次のターンまでに来た繰り出し（気絶1件につき1回）
        - 交代: それ以外（自分から交代・とんぼがえり等の交代技・だっしゅつボタン等）
        推定で補った繰り出し（tentative）は種類が分からないので、T0以外は空のまま。
        """
        pending: dict[str, list[int]] = {"自分": [], "相手": []}  # 側 → 未消化の気絶のターン
        for row in actions:
            side = row.get("side")
            turn = cls._turn_number(row.get("turn"))
            if row["kind"] == "faint" and side in pending and turn is not None:
                pending[side].append(turn)
                continue
            if row["kind"] != "switch_in":
                continue
            if turn == 0:
                row["detail"] = "先発"
                continue
            if row.get("tentative"):
                continue
            faints = [t for t in pending.get(side, []) if turn is None or turn <= t + 1]
            if faints:
                pending[side] = faints[1:]
                row["detail"] = "ひんし後"
            else:
                pending[side] = faints
                row["detail"] = "交代"

    # 技の結果を拾う区間を区切る行動（次の技・交代まで）
    _EFFECT_WINDOW_BOUNDARY_KINDS = ("move", "switch_in")

    def _build_move_effects(self, actions: list[dict]) -> list[dict]:
        """戦況DBの move_effects（技の結果・2026-12-10）に書く内容を組み立てる。

        actions（_build_match_record の戻り値・seq 付き）の技ごとに、技が出てから
        次の技・交代までの区間（上限 _TARGET_HINT_MAX_WINDOW_SEC 秒）で観測した
        HP減少・気絶・状態異常・まもる成功・命中失敗を1匹1行で返す。観測は実況の
        「技の対象ヒント」（_compute_move_target_hint）と同じ履歴を使う。
        単体技の対象の絞り込みはしない（分析側で side や減少量で判断する）。
        """
        timed = [a for a in actions if a.get("event_time") is not None]
        effects: list[dict] = []
        labels = self._ACTION_SIDE_LABELS
        for i, row in enumerate(timed):
            if row["kind"] != "move":
                continue
            start = row["event_time"]
            end = start + self._TARGET_HINT_MAX_WINDOW_SEC
            for nxt in timed[i + 1:]:
                if nxt["kind"] in self._EFFECT_WINDOW_BOUNDARY_KINDS and nxt["event_time"] > start:
                    end = min(end, nxt["event_time"])
                    break

            def _add(result, side=None, pokemon=None, hp_before=None, hp_after=None, detail=None):
                effects.append({"action_seq": row["seq"], "side": labels.get(side) if side else None,
                                "pokemon": pokemon, "result": result,
                                "hp_before": hp_before, "hp_after": hp_after, "detail": detail})

            for t, side, name in getattr(self, "_protect_history", []):
                if start < t <= end:
                    _add("protect", side, name)
            missed = any(start < t <= end for t in getattr(self, "_miss_history", []))
            if missed:
                _add("miss")
            # 外れた単体技の窓にあるHP減少は、表示が遅れて更新された前の技のもの
            classifier = getattr(self, "_classifier", None)
            missed_single = (missed and classifier is not None and row.get("detail")
                             and classifier.get_move_target(row["detail"])
                             in self._SINGLE_OPPONENT_TARGET_VALUES)
            for t, side, name in getattr(self, "_critical_history", []):
                if start < t <= end:
                    _add("critical", side, name)
            drops = {} if missed_single else (self._hp_drop_observations(start, end) or {})
            for (side, name), (base_hp, low_hp) in drops.items():
                # 使い手自身の気絶は、どく・すなあらし等のターン終了時のダメージが多い
                if low_hp <= 0 and name == row.get("pokemon") and labels.get(side) == row.get("side"):
                    continue
                _add("faint" if low_hp <= 0 else "damage", side, name,
                     round(base_hp, 1), round(low_hp, 1))
            for (side, name), status in self._status_change_observations(start, end).items():
                _add("status", side, name, detail=status)
        return effects

    def _resolve_message_pokemon(self, raw: str) -> tuple[str | None, bool]:
        """繰り出し/気絶メッセージから取った名前を正規のポケモン名にする（2026-12-09）。

        1. classify() がポケモンと判定すればそれを使う（従来どおり）
        2. 技・道具等に化けた/どれにも当たらない場合は、ポケモン一覧だけで補正する
           （match_pokemon_name）。メッセージの形からポケモン名なのは確定しているため。
           実機2026-12-09: 「ブブレイズ」（ソウブレイズの誤読）が道具に化けて存在しない
           ポケモンとして相手の場に登録され、「ゼグレイプ」（セグレイブの誤読）は
           どれにも当たらず気絶が反映されなかった。

        Returns: (正規名 or None, classify()が高確信で一致したか)。
            None は補正できなかった（＝存在しないポケモン名の可能性が高い）。
            分類器が無い場合は生の名前をそのまま返す。
        """
        if not self._classifier:
            return raw, False
        result = self._classifier.classify(raw)
        if result and result.canonical_ja and result.category == CATEGORY_POKEMON:
            return result.canonical_ja, result.score >= 90
        matched = self._classifier.match_pokemon_name(raw)
        if matched:
            log.info("[分類] メッセージのポケモン名を補正: %s → %s", raw, matched)
            return matched, False
        return None, False

    @staticmethod
    def _roster_name_from_fragment(name: str, slots: list) -> str:
        """名前の切れ端を登録済みのポケモン名に直す。1匹に決まらなければそのまま返す。

        実機2026-12-29 21-29-27: 「ボ / マンダは / たおれた!」と分かれて読まれ、
        ボーマンダとは別に「マンダ」の気絶が記録された。
        """
        if any(s.name == name for s in slots):
            return name
        found = {s.name for s in slots if len(name) >= 3 and name in s.name}
        return found.pop() if len(found) == 1 else name

    def _handle_message_event(self, ev: dict) -> None:
        """BattleMessageParser から受け取ったメッセージイベントで戦況を補完する。"""
        event_type = ev["type"]
        pokemon = ev["pokemon"]
        if event_type == "faint":
            # 自分側は従来どおり生の名前でも照合する（補正できた場合だけ置き換える）
            pokemon = self._resolve_message_pokemon(pokemon)[0] or self._roster_name_from_fragment(
                pokemon, self._battle_tracker._player)
            if self._battle_tracker.confirm_player_faint_by_name(pokemon):
                self._record_action("faint", "player", pokemon)
            else:
                log.warning(f"[戦況] 気絶メッセージの帰属先が見つかりません: 自分 {pokemon}")
        elif event_type == "opponent_faint":
            resolved, confident = self._resolve_message_pokemon(pokemon)
            canonical = resolved or self._roster_name_from_fragment(
                pokemon, self._battle_tracker._opponent)
            if self._battle_tracker.confirm_opponent_faint_by_name(canonical):
                self._record_action("faint", "opponent", canonical)
            else:
                # 繰り出し取りこぼしで未登録のまま倒れた相手の救済。
                # 気絶メッセージ＋DB高確信マッチの二重根拠がある場合のみ登録する
                if confident:
                    self._battle_tracker.register_opponent_fainted(canonical)
                    self._record_action("faint", "opponent", canonical)
                else:
                    log.warning(f"[戦況] 気絶メッセージの帰属先が見つかりません: 相手 {canonical}")
        elif event_type == "switch_in":
            # 技/特性/アイテム名には化けさせない（2026-09-07）。ポケモン一覧で補正
            # できない名前は相手側と同じく登録しない（2026-12-09: 名前が表示される前の
            # 「ゆけっ! ひにになれてる」で二つ名を、「オオニュー ラ!」で切れ端「ラ」を
            # 自分のポケモンとして登録していた）
            canonical, _ = self._resolve_message_pokemon(pokemon)
            if canonical is None:
                log.warning("[戦況] 自分の繰り出しを見送り: 「%s」はポケモン名として補正できない", pokemon)
                return
            self._battle_tracker.mark_on_field_by_name(canonical)
            self._note_sendout("player", canonical)
        elif event_type == "opponent_switch_in":
            # PokeClassifierで正規化してから相手スロットに登録。補正できない名前は
            # 登録しない（存在しないポケモンが相手の場に居座るのを防ぐ・2026-12-09）
            canonical, _ = self._resolve_message_pokemon(pokemon)
            if canonical is None:
                log.warning("[戦況] 相手の繰り出しを見送り: 「%s」はポケモン名として補正できない", pokemon)
                return
            self._battle_tracker.register_opponent_on_field(canonical)
            self._note_sendout("opponent", canonical)
        elif event_type == "switch_out":
            canonical = pokemon
            if self._classifier:
                result = self._classifier.classify(pokemon)
                if result and result.canonical_ja:
                    canonical = result.canonical_ja
            # もどれ/戻れ/こうたいした = 自分の交代（同名ミラーで相手側を誤ベンチ化しない）
            self._battle_tracker.mark_bench_by_name(canonical, side="player")
        elif event_type == "opponent_switch_out":
            canonical = pokemon
            if self._classifier:
                result = self._classifier.classify(pokemon)
                if result and result.canonical_ja:
                    canonical = result.canonical_ja
            # 「(トレーナー名)は 〇〇を 引っこめた」= 相手の交代
            self._battle_tracker.mark_bench_by_name(canonical, side="opponent")
        elif event_type == "status":
            pokemon = self._resolve_message_pokemon(pokemon)[0] or pokemon
            self._battle_tracker.update_status_by_name(pokemon, ev.get("status", ""))

    def _move_log_display(self, n: int = 5) -> list[str]:
        """Bedrock 送信用に技ログ末尾 n 件を整形する。

        使い手を特定できず「場の1匹目」フォールバックで仮登録し、まだ後付け修正
        （_update_move_log 冒頭の仮確定エントリ突合）で確定していないエントリには
        「（推定）」を付け、LLM に使い手の確度が低いことを伝える。

        「（バツグン）」等の効果タグ（_update_move_effectiveness が記録）も同様に
        表示時のみ付与する。_move_log 本体を書き換えると後付け修正・重複検出の
        完全一致文字列比較が壊れるため。
        """
        tentative_entries = {t["old_entry"] for t in self._tentative_opponent_moves}
        result = []
        for e in self._move_log[-n:]:
            eff = self._move_effectiveness.get(e)
            tag = f"（{eff}）" if eff else ""
            tag += "（推定）" if e in tentative_entries else ""
            result.append(f"{e}{tag}")
        return result

    def _update_move_effectiveness(self, ocr_results: list[dict]) -> None:
        """OCR結果から効果テキスト（現状「バツグンだ」のみ・_EFFECTIVENESS_TAGS参照）を
        検出し、直近の技ログエントリに紐付ける（改善ロードマップ・戦況推論強化）。

        既に検出済みで実際に使われている情報（_BATTLE_RESULT_WORDSで名前候補からは
        除外していたもの）を活用するだけで、新規のセンサー・推測ロジックは不要。
        """
        if not self._move_log:
            return
        latest = self._move_log[-1]
        for token, tag in _EFFECTIVENESS_TAGS.items():
            if any(token in r.get("text", "") for r in ocr_results):
                self._move_effectiveness[latest] = tag
                break

    # 「(名前)は 攻撃から身を守った!」のまもる成功メッセージ。名前とメッセージ本文の
    # 間にOCR誤読断片（「こうげきみまも」等）が挟まる実例があるため間に最大12文字許容
    # （実機2026-08-14_20-46-44:「あいて相手のライチュウはこうげきみまも攻撃から身を守った!」）
    _PROTECT_MSG_RE = re.compile(r"([ァ-ヴー]{2,})は.{0,12}身を守った")
    # 同一メッセージが複数フレームでOCRされるためのデデュープ窓。
    # ⚠️2026-08-16まで10.0秒だったが、ダブルバトルで同じポケモンが同一ターン内に
    # 2回別の攻撃をまもった場合（例: 1回目のインファイトを防いだ4.3秒後に2回目の
    # オーバーヒートも防いだ）、2回目の成功メッセージが「1回目と同じメッセージの
    # OCR再検出」と誤ってデデュープされ、2回目の技のmove_target_hintが空になって
    # 「ダメージを受けた」体で誤実況される事故があった（実機2026-08-14_20-52-59）。
    # 同一メッセージの複数フレームOCRは通常1〜2秒以内に収まるため、3秒に短縮。
    _PROTECT_DEDUP_SEC = 3.0

    _LOG_SCREEN_TITLE_RE = re.compile(r"^ターン\s*\d+$")

    @classmethod
    def _is_battle_log_screen(cls, ocr_results: list[dict]) -> bool:
        """「ログを見る」で開く過去ログの画面か（見出しの「ターン 7」で見分ける・2026-12-30）。

        過去のメッセージがそのまま並ぶため、前のターンの「攻撃から身を守った」を
        今のターンの出来事として記録していた（実機2026-12-29 21-29-27 9分00秒）。
        """
        return any(r.get("confidence", 1.0) >= 0.4
                   and cls._LOG_SCREEN_TITLE_RE.match(r.get("text", "").strip())
                   for r in ocr_results)

    def _update_protect_history(self, ocr_results: list[dict]) -> None:
        """「Xは攻撃から身を守った」（まもる成功）を検出し、時刻・陣営・名前を記録する
        （2026-08-15・技の対象ヒント用）。守った側＝直前の攻撃技の対象なので、
        後付け生成時に「この技は防がれた」という対象証拠として使う。
        """
        classifier = getattr(self, "_classifier", None)
        if classifier is None:
            return
        joined = "".join(r.get("text", "") for r in ocr_results).replace(" ", "")
        m = self._PROTECT_MSG_RE.search(joined)
        if not m:
            return
        result = classifier.classify(m.group(1))
        if not (result and result.category == CATEGORY_POKEMON and result.score >= 80):
            return
        name = result.canonical_ja
        # 陣営は名前の直前の「あいて相手の」プレフィックスで判定する。joined全体で
        # 判定すると、フルスクリーンOCRで無関係な位置の「相手」を拾って誤判定しうる
        prefix = joined[max(0, m.start() - 8):m.start()]
        side = "相手側" if ("相手" in prefix or "あいて" in prefix) else "自分側"
        history = self._protect_history
        if history and history[-1][1:] == (side, name) \
                and self._now() - history[-1][0] < self._PROTECT_DEDUP_SEC:
            return
        history.append((self._now(), side, name))
        log.info("[まもる成功] %s %s (t=%.1fs)", side, name, self._now())
        self._record_action("protect", side, name)  # 戦況DBの行動ログ（2026-12-10）

    # 「こうげきは 外れた!」「〜に あたらなかった!」の命中失敗メッセージ。
    # まもる成功と違い攻撃側・対象名がメッセージに含まれないことが多いため、
    # 名前は取らずタイムスタンプだけ記録する（2026-08-16・技の対象/結果ヒント用）。
    _MISS_MSG_RE = re.compile(r"(?:こうげきは.{0,10})?(?:外れた|[あ当]たらなかった)")
    _MISS_DEDUP_SEC = 3.0  # 同一メッセージの複数フレームOCR対策（_PROTECT_DEDUP_SECと同じ理由）

    def _update_miss_history(self, ocr_results: list[dict]) -> None:
        """技が外れた（命中しなかった）メッセージを検出し、時刻を記録する（2026-08-16）。

        まもるの検出はあるのに命中失敗の検出が無く、外れた技をLLMが「ダメージを
        与えた」体で誤実況する事故があった（実機2026-08-14_20-52-59: 2ターン目に
        まもられたオーバーヒートを、3ターン目に「もう一度使って再度ダメージ」と
        誤解＋実際は外れていた技を無視）。後付け生成時に「この技は外れた」という
        対象ヒントとして使う（`_compute_move_target_hint`参照）。
        """
        joined = "".join(r.get("text", "") for r in ocr_results).replace(" ", "")
        if not self._MISS_MSG_RE.search(joined):
            return
        history = self._miss_history
        if history and self._now() - history[-1] < self._MISS_DEDUP_SEC:
            return
        history.append(self._now())
        log.info("[技が外れた] t=%.1fs", self._now())

    # 「(名前)は ひるんで 攻撃できなかった！」のひるみメッセージ。まもる成功
    # （_PROTECT_MSG_RE）と同じ間隔許容（OCR断片混入対策）。
    _FLINCH_MSG_RE = re.compile(r"([ァ-ヴー]{2,})は.{0,12}ひるんで")
    _FLINCH_DEDUP_SEC = 3.0  # 同一メッセージの複数フレームOCR対策（_PROTECT_DEDUP_SECと同じ理由）

    def _update_flinch_history(self, ocr_results: list[dict]) -> None:
        """「Xはひるんで攻撃できなかった」（ひるみ発生）を検出し、時刻・陣営・名前を
        記録する（2026-08-24・技の対象ヒント用）。まもる成功（_update_protect_history）
        と同じ構造。ねこだまし等のフリンチ技を使っても実際にひるんだかどうかを観測する
        経路が無く、LLMが安全側でひるみへの言及を避けていた（実機2026-08-23_22-15-43の
        fbで発覚: ねこだましの直後、ひるみが起きたかどうかに一切触れなかった）ための対策。
        """
        classifier = getattr(self, "_classifier", None)
        if classifier is None:
            return
        joined = "".join(r.get("text", "") for r in ocr_results).replace(" ", "")
        m = self._FLINCH_MSG_RE.search(joined)
        if not m:
            return
        result = classifier.classify(m.group(1))
        if not (result and result.category == CATEGORY_POKEMON and result.score >= 80):
            return
        name = result.canonical_ja
        # 陣営は名前の直前の「あいて相手の」プレフィックスで判定する（_update_protect_historyと同じ）
        prefix = joined[max(0, m.start() - 8):m.start()]
        side = "相手側" if ("相手" in prefix or "あいて" in prefix) else "自分側"
        history = self._flinch_history
        if history and history[-1][1:] == (side, name) \
                and self._now() - history[-1][0] < self._FLINCH_DEDUP_SEC:
            return
        history.append((self._now(), side, name))
        log.info("[ひるみ検出] %s %s (t=%.1fs)", side, name, self._now())
        self._record_action("flinch", side, name)  # 戦況DBの行動ログ（2026-12-10）

    # 「(相手の)Xの 急所に 当たった!」。OCRはふりがなが混ざる（「フシギバナのきゅうしょあ急所に」）
    _CRITICAL_MSG_RE = re.compile(r"急所に.{0,2}当た")
    _CRITICAL_TARGET_RE = re.compile(r"([ァ-ヴー]{2,})の[ぁ-ん]{0,6}$")
    # 「Xは からだが しびれて 動けない!」「Xは 凍ってしまって 動けない!」
    # 「Xは ぐうぐう 眠っている」「Xは わけも わからず 自分を 攻撃した!」
    _IMMOBILIZED_MSG_RE = re.compile(r"([ァ-ヴー]{2,})は(.{0,16}?)(?:動けな|眠って|ねむって|わからず)")
    _IMMOBILIZED_REASONS = (("しびれ", "まひ"), ("凍", "こおり"), ("こお", "こおり"),
                            ("眠", "ねむり"), ("ねむ", "ねむり"), ("ぐうぐう", "ねむり"),
                            ("わけ", "こんらん"))
    _LUCK_DEDUP_SEC = 3.0         # 同じメッセージの複数フレームOCR対策
    _POPUP_DEDUP_SEC = 10.0       # 特性・持ち物の発動表示は数秒出たままになる

    def _seen_recently(self, key: tuple, window: float) -> bool:
        """戦況DBの記録の重複除け。直近 window 秒以内に同じ key を記録していれば True。"""
        last_seen = getattr(self, "_luck_last_seen", None)
        if last_seen is None:
            self._luck_last_seen = last_seen = {}
        now = self._now()
        if key in last_seen and now - last_seen[key] < window:
            return True
        last_seen[key] = now
        return False

    def _classify_pokemon_name(self, text: str) -> str | None:
        classifier = getattr(self, "_classifier", None)
        if classifier is None or not text:
            return None
        result = classifier.classify(_normalize_ocr_kana(text))
        if result and result.category == CATEGORY_POKEMON and result.score >= 80:
            return result.canonical_ja
        return None

    def _update_luck_events(self, ocr_results: list[dict]) -> None:
        """急所・まひ等で動けなかったメッセージを戦況DBの行動ログに積む（2026-12-10・
        負けた理由の「運」の切り分け用）。技の説明欄の「急所に当たりやすい」等を拾わないよう
        メッセージボックスROIだけを見る。"""
        joined = "".join(self._msg_roi_texts(ocr_results)).replace(" ", "")
        if not joined:
            return
        m = self._CRITICAL_MSG_RE.search(joined)
        if m:
            prefix = joined[:m.start()]
            tm = self._CRITICAL_TARGET_RE.search(prefix)
            name = self._classify_pokemon_name(tm.group(1)) if tm else None
            side = None
            if name:
                before = prefix[max(0, tm.start() - 8):tm.start()]
                side = "相手側" if ("相手" in before or "あいて" in before) else "自分側"
            if not self._seen_recently(("critical", side, name), self._LUCK_DEDUP_SEC):
                self._critical_history.append((self._now(), side, name))
                log.info("[急所] %s %s (t=%.1fs)", side, name, self._now())
                self._record_action("critical", side, name)
        m = self._IMMOBILIZED_MSG_RE.search(joined)
        # 「眠ってしまった」は眠り状態になったメッセージで、動けなかったわけではない
        # （実機17-02-58: 直後の「ぐうぐう眠っている」と二重に記録していた）
        if m and "ひるん" not in m.group(2) and "しま" not in joined[m.end():m.end() + 3]:
            text = m.group(0)[len(m.group(1)):]
            reason = next((r for kw, r in self._IMMOBILIZED_REASONS if kw in text), None)
            name = self._classify_pokemon_name(m.group(1))
            if reason and name:
                before = joined[max(0, m.start() - 8):m.start()]
                side = "相手側" if ("相手" in before or "あいて" in before) else "自分側"
                if not self._seen_recently(("immobilized", side, name), self._LUCK_DEDUP_SEC):
                    log.info("[動けない] %s %s（%s）(t=%.1fs)", side, name, reason, self._now())
                    self._record_action("immobilized", side, name, detail=reason)

    @staticmethod
    def _mega_abilities(pokemon) -> set[str]:
        """メガシンカした個体のメガ後の特性の候補（2026-12-11）。姿（X/Y等）が決まって
        いればその姿の特性、決まっていなければその種族のメガシンカ全部の特性。"""
        forms = megas_for_species(pokemon.name)
        if pokemon.mega_form:
            forms = [e for e in forms if e["mega"] == pokemon.mega_form] or forms
        return {e["ability"] for e in forms if e.get("ability")}

    def _record_ability_popups(self, popup: dict[str, str]) -> None:
        """特性・持ち物の発動表示（_scan_ability_msg の結果）を戦況DBの行動ログに積む
        （2026-12-10）。表示には使い手の名前が無いので、その側の場のポケモンから絞る:
        特性はその特性を持てる個体が1匹だけなら（メガシンカした個体はメガ後の特性で見る。
        持てる個体がいなければ、メガ後の特性のデータが無いメガシンカ個体が1匹だけならそれ）、
        持ち物は場に1匹だけなら使い手にする。
        決められなければ pokemon は空のまま記録する。"""
        classifier = getattr(self, "_classifier", None)
        if classifier is None:
            return
        labels = {"player": "自分", "opp": "相手"}
        for popup_side, text in popup.items():
            side = labels.get(popup_side)
            if side is None:
                continue
            slots = self._battle_tracker._player if side == "自分" else self._battle_tracker._opponent
            on_field_slots = [p for p in slots if p.on_field and not p.fainted]
            on_field = [p.name for p in on_field_slots]
            # メガ後の特性がデータで分からないメガシンカ個体（予備の判定用）
            mega_on_field = [p.name for p in on_field_slots
                             if p.mega_evolved and not self._mega_abilities(p)]
            for token in text.split():
                if len(token) < 3:
                    continue
                result = classifier.classify(_normalize_ocr_kana(token))
                if not (result and result.category in (CATEGORY_ABILITY, CATEGORY_ITEM)
                        and result.score >= 85):
                    continue
                name = result.canonical_ja
                kind = "ability" if result.category == CATEGORY_ABILITY else "item"
                if self._seen_recently((kind, side, name), self._POPUP_DEDUP_SEC):
                    continue
                if kind == "ability":
                    # メガシンカした個体はメガ後の特性で見る（元の特性はもう出ない・2026-12-11）
                    owners = [p.name for p in on_field_slots
                              if (name in self._mega_abilities(p) if p.mega_evolved
                                  else classifier.can_have_ability(p.name, name))]
                    if not owners:
                        # メガ後の特性のデータが無いメガシンカ個体が場に1匹だけなら、それを
                        # 使い手にする（2026-12-10の判定を、データが無い姿のための予備として残す）
                        owners = mega_on_field
                else:
                    owners = on_field
                owner = owners[0] if len(owners) == 1 else None
                log.info("[特性/道具] %s %s %s → 使い手 %s", side, kind, name, owner or "不明")
                self._record_action(kind, side, owner, detail=name)

    @staticmethod
    def _msg_roi_texts(ocr_results: list[dict]) -> list[str]:
        """メッセージボックスROI（`BattleMessageParser`と同じ領域）内のOCRテキストだけを返す。

        天候/壁/トリックルーム/おいかぜの発動検出（`_update_battle_conditions`）用
        （2026-08-16新設）。以前は画面全体のOCRテキストを対象にしていたため、
        技選択メニューに並ぶ技名候補（そのポケモンが覚えているだけで実際には
        使われていない技）まで「発動した」と誤検出していた（実機
        2026-08-14_20-52-59: 未使用の「おいかぜ」が発動中として実況される事故）。
        `dense_results`はbboxが既にオリジナルフレーム座標系にオフセット補正済み
        （呼び出し元のdense scan参照）なのでそのまま同じ判定式が使える。
        """
        out = []
        for r in ocr_results:
            if r.get("confidence", 0) < 0.3 or not r.get("bbox"):
                continue
            cx = (r["bbox"][0][0] + r["bbox"][2][0]) / 2
            cy = (r["bbox"][0][1] + r["bbox"][2][1]) / 2
            if (BattleMessageParser.MSG_X_MIN <= cx < BattleMessageParser.MSG_X_MAX
                    and BattleMessageParser.MSG_Y_MIN < cy < BattleMessageParser.MSG_Y_MAX):
                out.append(r.get("text", ""))
        return out

    @classmethod
    def _condition_message_side(cls, ocr_results: list[dict]) -> str:
        """壁/おいかぜ発動メッセージがどちら側のものかを判定する（`_FAINT_RE`と同じ
        「あいて/相手の」プレフィックス有無による簡易判定。メッセージボックスROI
        限定・2026-08-16）。"""
        texts = cls._msg_roi_texts(ocr_results)
        if any("あいて" in t or "相手" in t for t in texts):
            return "opponent"
        return "player"

    def _update_battle_conditions(self, ocr_results: list[dict]) -> None:
        """OCR結果から天候・壁・トリックルーム・おいかぜの発動メッセージを検出し、
        `BattleStateTracker`に開始ターンを記録する（改善ロードマップ「戦況推論強化」続き・
        2026-08-04）。メッセージボックスROI限定（2026-08-16・誤検出対策）。"""
        joined = "".join(self._msg_roi_texts(ocr_results))
        tracker = self._battle_tracker
        turn = tracker.game_turn

        for keyword, weather in _WEATHER_KEYWORDS.items():
            if keyword in joined:
                tracker._weather = weather
                tracker._weather_start_turn = turn
                tracker._weather_is_ability = keyword in _WEATHER_ABILITY_KEYWORDS
                break

        for keyword, screen in _SCREEN_KEYWORDS.items():
            if keyword in joined:
                side = self._condition_message_side(ocr_results)
                tracker._screens[side] = (screen, turn)

        if _TRICK_ROOM_KEYWORD in joined:
            tracker._trick_room_start_turn = turn

        if _TAILWIND_KEYWORD in joined:
            side = self._condition_message_side(ocr_results)
            tracker._tailwind_start_turn[side] = turn

        # フィールド（2026-12-10）。同じメッセージを複数フレームで読むので、変わったときだけ記録する
        field = next((f for kw, f in _FIELD_START_KEYWORDS.items() if kw in joined), None)
        if field and field != tracker._field:
            tracker._field = field
            tracker._field_start_turn = turn
            log.info("[フィールド] %s 開始 (T%s)", field, turn)
            self._record_action("field", None, field)
        elif field is None and tracker._field and _FIELD_END_RE.search(joined):
            log.info("[フィールド] %s 終了 (T%s)", tracker._field, turn)
            self._record_action("field_end", None, tracker._field)
            tracker._field = None
            tracker._field_start_turn = None

    def _compute_speed_stage_hint(self) -> str | None:
        """技ログの直近エントリ（最大8件・`_MAX_MOVE_LOG`）から素早さランク低下技の
        使用を検出し、自然文のヒントを作る（改善ロードマップ「戦況推論強化」続き・
        2026-08-04）。能力ランクを`FieldPokemon`に永続フィールドとして持たせる
        設計にはしていない（交代時のリセット処理を既存の場退出コード9箇所すべてに
        差し込む必要がありリスクが高いため）。move_logの直近ウィンドウ内だけで
        有効な近似実装として割り切っている。
        """
        move_log = getattr(self, "_move_log", None)
        if not move_log:
            return None
        on_field_p = {p.name for p in self._battle_tracker._player if p.on_field and not p.fainted}
        on_field_o = {p.name for p in self._battle_tracker._opponent if p.on_field and not p.fainted}

        stage_deltas: dict[str, int] = {}
        for entry in move_log:
            m = self._MOVE_LOG_ENTRY_RE.match(entry)
            if not m:
                continue
            user_name, move_name = m.group(1), m.group(2)
            delta = _SPEED_STAGE_MOVES.get(move_name)
            if delta is None:
                continue
            if user_name in on_field_p:
                targets = on_field_o
            elif user_name in on_field_o:
                targets = on_field_p
            else:
                continue
            for target_name in targets:
                stage_deltas[target_name] = stage_deltas.get(target_name, 0) + delta

        lines = []
        for name, total in stage_deltas.items():
            total = max(-6, min(6, total))
            if total < 0:
                lines.append(f"{name}の素早さが{abs(total)}段階下がっている")
            elif total > 0:
                lines.append(f"{name}の素早さが{total}段階上がっている")
        return " / ".join(lines) if lines else None

    def _compute_condition_hint(self, battle_context: dict) -> str | None:
        """天候・壁・トリックルーム・おいかぜ・素早さランク変化を自然文の事実として
        まとめる（Cicero型アーキテクチャ・改善ロードマップ「戦況推論強化」続き・
        2026-08-04）。`battle_context`は`BattleStateTracker.to_context()`の戻り値
        （呼び出し側で計算済みのものをそのまま渡す・二重計算を避ける）。
        """
        lines = []
        weather = battle_context.get("weather")
        if weather:
            # 表示名は技名（あまごい/にほんばれ）ではなく状態名（あめ/はれ）に正規化
            # （2026-08-16）。特性由来（あめふらし等）は技と違って5ターンで切れず
            # 継続するため、ターン数を示さず「特性による」と明示する
            display = _WEATHER_DISPLAY_NAME.get(weather, weather)
            if battle_context.get("weather_is_ability"):
                lines.append(f"{display}状態が継続中（特性による発生のため終了ターンなし）")
            else:
                lines.append(
                    f"{display}が{battle_context.get('weather_turns_left', '?')}ターン継続中")

        for side, (name, left) in (battle_context.get("screens") or {}).items():
            side_label = "自分" if side == "player" else "相手"
            lines.append(f"{side_label}側に{name}が張られている（あと{left}ターン）")

        if battle_context.get("trick_room_turns_left"):
            lines.append(
                f"トリックルーム中（あと{battle_context['trick_room_turns_left']}ターン・"
                "素早さの遅い方が先に動く）")

        for side, left in (battle_context.get("tailwind") or {}).items():
            side_label = "自分" if side == "player" else "相手"
            lines.append(f"{side_label}側におい風（あと{left}ターン・素早さ2倍）")

        speed_hint = self._compute_speed_stage_hint()
        if speed_hint:
            lines.append(speed_hint)

        return " / ".join(lines) if lines else None

    def _refresh_condition_hint(self, battle_context: dict) -> None:
        """`battle_context`内の天候/壁/トリックルーム/おいかぜ関連フィールドを
        `self._battle_tracker`の現在のgame_turnで再計算し、`condition_hint`を
        作り直す（2026-08-20新設）。

        これらのフィールドは`BattleStateTracker.to_context()`呼び出し時点の
        `game_turn`で計算されて`battle_context`に固定される。faint統合による
        game_turn繰り上げ（気絶→交代がそのターンの終了処理より後に起きるため、
        次のturn_startを待たずにここで繰り上げる）は`battle_context`構築の
        *後*に発生するため、繰り上げ前の古い残りターン数がそのまま実況に
        使われてしまっていた（renders/2026-08-18_22-24-52の実機検証で発覚:
        ジャラランガの気絶→おいかぜ失効→ゲンガー交代の順で実ゲームは進んで
        いたのに、交代の実況は失効前の「おいかぜあと1ターン」のままだった）。
        game_turnを繰り上げた直後にこれを呼んで、`battle_context`をその場で
        更新する。
        """
        fresh_ctx = self._battle_tracker.to_context()
        for key in ("turn", "weather", "weather_turns_left", "weather_is_ability",
                    "screens", "trick_room_turns_left", "tailwind", "field"):
            if key in fresh_ctx:
                battle_context[key] = fresh_ctx[key]
            else:
                battle_context.pop(key, None)
        refreshed = self._compute_condition_hint(battle_context)
        if refreshed:
            battle_context["condition_hint"] = refreshed
        else:
            battle_context.pop("condition_hint", None)

    def _track_new_faints(
        self,
        prev_fainted: tuple[set[str], set[str]],
        curr_fainted: tuple[set[str], set[str]],
        event_type: str,
    ) -> list[tuple[str, str]]:
        """現在のfainted_names()と実況済み集合の差分から、合成faint実況の対象を
        (side, 名前) のリストで返す（side="player"/"opponent"）。

        faintイベント（OCRの0%表示由来）の気絶は既存経路が実況するため
        _announced_faints への登録のみ行い、空リストを返す。それ以外のイベントでは、
        faintイベントを経ずに確定した両陣営の未実況気絶を返す。呼び出し側が実況合成時に
        _announced_faints へ登録する（重複実況防止）。

        「更新前後のdiff」ではなく「現在の気絶−実況済み」で判定するのは、気絶確定が
        _battle_tracker.update()（ボール数減少推定）以外の経路でも起きるため:
        「たおれた」メッセージ由来（_apply_message_events→confirm_*_faint_by_name）は
        フレーム処理中＝イベント間に立つので、update()前後のdiffでは常に空になり
        取りこぼす（実機2026-06-07 12-48-22のリキキリンで確認。0%表示も2Hz
        サンプリングから漏れており、diff方式では一度も実況されなかった）。

        ⚠️2026-08-15の2つの変更（実機2026-08-14_20-46-44の気絶未実況3件の対策）:
        1. faintイベント時の実況済み登録を「今回のupdateで新規に気絶した分」に限定した。
           従来は現在の全気絶を登録しており、faintイベントの実況対象ではない
           未実況の気絶（メッセージ由来で先に確定していたライチュウ）まで
           「実況済み」扱いになり、合成の機会が永久に失われていた。
           diffが空（対象を特定できない）場合のみ従来通り全登録（二重実況防止優先）。
        2. 自分側の気絶も合成対象に拡張した。従来は相手側のみ（ボール数減少推定の
           スコープ）だったが、メッセージ由来の気絶確定（「メタグロスはたおれた!」）は
           自分側でも起きており、faintイベントの取り漏らし時に保険が効かなかった。
        2026-09-07修正: _announced_faintsを(陣営, 名前)タプルの集合に変更した。従来は
        名前のみの集合だったため、同名ミラー戦（自分・相手両陣営に同じ種族がいる）で
        片側の気絶を実況すると、もう片側の気絶が実況済み扱いになり握りつぶされていた
        （実機2026-09-06_21-31-02で実例確認）。
        """
        announced_player = {n for s, n in self._announced_faints if s == "player"}
        announced_opponent = {n for s, n in self._announced_faints if s == "opponent"}
        if event_type == "faint":
            new_player = curr_fainted[0] - prev_fainted[0]
            new_opponent = curr_fainted[1] - prev_fainted[1]
            if new_player or new_opponent:
                self._announced_faints |= {("player", n) for n in new_player}
                self._announced_faints |= {("opponent", n) for n in new_opponent}
            else:
                self._announced_faints |= {("player", n) for n in curr_fainted[0]}
                self._announced_faints |= {("opponent", n) for n in curr_fainted[1]}
            return []
        return ([("player", n) for n in sorted(curr_fainted[0] - announced_player)]
                + [("opponent", n) for n in sorted(curr_fainted[1] - announced_opponent)])

    def _dispatch_message_faints(self, ocr_results: list[dict],
                                 frame: "np.ndarray | None") -> None:
        """「たおれた」メッセージで気絶が確定したその場で、気絶の実況を出す（2026-12-13）。

        従来はメッセージで確定した気絶を、次に _process_event を通るイベント（move_used・
        turn_start 等）の処理中に _track_new_faints で拾って合成していた。move_single は
        _process_event を通らないので、気絶から次のターンの move_used まで実況が遅れた
        （実機 2026-12-09 16-56-13: ムクホークは3分53秒に倒れたのに、気絶の実況は
        フシギバナが出てきた4分19秒。最後の2匹は試合終了の6分08秒にまとめて出て、
        試合終了の実況と同じ「勝った！」を2回言った）。
        二重実況の防止は _process_event 経由の合成と同じ（_announced_faints に登録・
        _dispatch_faint_inferred の通常faint近接抑制・後付け生成の faint重複スキップ）。"""
        if not hasattr(self, "_ec2_url") or not self._battle_active:
            return
        curr = self._battle_tracker.fainted_names()
        new = self._track_new_faints(curr, curr, "faint_message")
        if not new:
            return
        self._announced_faints.update(new)
        # 時系列を保つ: 保留中の faint / battle_start があれば先に出す（move_single と同じ）
        if getattr(self, "_pending_faint_state", None) is not None:
            log.info("[faintフラッシュ] 気絶メッセージ検知 → 先に保留faintを送信（時系列維持）")
            self._flush_pending_faint()
        game_state = _build_game_state(
            ocr_results, BattleState(), "faint", BattleState(),
            self._classifier, ability_msg=getattr(self, "_last_ability_msg", {}))
        battle_context = self._battle_tracker.to_context()
        if getattr(self, "_team_preview_hint", ""):
            battle_context["team_preview_hint"] = self._team_preview_hint
        if getattr(self, "_pending_battle_start_time", None) is not None:
            self._flush_pending_battle_start(battle_context)
        log.info("[気絶メッセージ] たおれたメッセージで確定した気絶をその場で実況: %s", new)
        self._dispatch_faint_inferred(new, frame, game_state, battle_context, "faint_message")

    def _dispatch_faint_inferred(
        self,
        names: list[str],
        frame: "np.ndarray | None",
        game_state: dict,
        battle_context: dict,
        event_type: str = "",
    ) -> None:
        """faintイベントを経ずに気絶が確定した瞬間に、単独のfaint実況イベントを合成する。

        names は _track_new_faints が返す (side, 名前) のリスト（side="player"/"opponent"）。
        陣営ごとに1イベントとしてディスパッチする（2026-08-15拡張・従来は相手側のみ）。

        通常のfaint実況はOCRで「0%」等が映ったフレーム（_HP_ZERO_RE）でのみ発火するため、
        2Hzサンプリングから0%表示が漏れると気絶が一度も実況されない。ボール数減少推定や
        「たおれた」メッセージ由来の気絶確定はサンプリング漏れに強いので、こちらの確定
        タイミングで実況を補完する。誤ひんし推定がOCR再検出で後から解除されるケースは
        誤実況として残るが、取りこぼし削減を優先する（move_singleのtentative実況と
        同方針・ユーザー決定）。

        既存の_pending_faint_*保留・統合機構は意図的に使わない（faint統合のgame_turn
        繰り上げが、コマンド画面検知タイミングの合成faintでは誤作動するため）。

        テストが部分構築のPipeline（Pipeline.__new__）から呼ぶケースがあるため、
        _ec2_url 等が未設定なら何もしない（早期return・_dispatch_move_commentaryと同様）。
        """
        if not hasattr(self, "_ec2_url"):
            return
        if not self._battle_active:
            return
        # 気絶の二重実況対策（2026-08-16）: 直近で通常のfaintイベント（OCRの
        # 0%/たおれたテキスト検知）を処理していた場合、その気絶がトラッカー内部で
        # 確定するのが数秒〜数十秒遅れて、この合成キャッチアップが「まだ実況して
        # いない」と誤認し同じ気絶を再実況することがある（実機
        # 2026-08-14_20-52-59・詳細は_process_event内のコメント参照）。
        # 側の特定まではできないため全体を対象に抑制する（同時多発的な気絶は
        # 元々この関数がまとめて1メッセージに合成するため実害は小さい）。
        #
        # ⚠️battle_endは例外（2026-08-21新設）: このイベントの後にはもう
        # 気絶を拾い直す機会が無い。ほろびのうた等でペリッパー・ブリジュラスの
        # ように複数体が数十秒以内に相次いで倒れると、先に倒れた側の本物のfaint
        # イベントがこの60秒窓を塞いだままbattle_endを迎え、まだ一度も実況して
        # いない後発の気絶（ブリジュラス）まで巻き込んで丸ごと握りつぶされていた
        # （実機renders/2026-08-18_22-24-52_fix・battle_endの実況が誤ってペリッパー
        # の名前を再利用する形で発覚）。battle_endでは二重実況より取りこぼしの
        # 方が実害が大きいため、ここだけは抑制をかけない。
        if (event_type != "battle_end"
                and self._now() - getattr(self, "_last_faint_event_seen_time", float("-inf"))
                < getattr(self, "_FAINT_CATCHUP_SUPPRESS_SEC", 25.0)):
            log.info("[faint合成抑制] 直近の通常faintイベントと近接のため合成実況を抑制（二重実況防止）: %s",
                      names)
            return
        attempt_bedrock = bool(
            self._ec2_url and "faint" in BEDROCK_EVENTS and self._battle_active)
        # 陣営ごとに1イベントとして合成する（faint_sideを一意に保ち、表情連動＝
        # 自分が倒れたら哀しい/相手を倒したら嬉しい、がそのまま効くようにする）
        for side, prefix in (("player", "自分の"), ("opponent", "相手の")):
            side_names = [n for s, n in names if s == side]
            if not side_names:
                continue
            side_state = dict(game_state)
            # コピー元は現行イベント（turn_start等）のgame_stateのため、event_typeを
            # faintに上書きする（phi3_client/_build_bedrock_contextはこのキーで分岐する）
            side_state["event_type"] = "faint"
            side_state["faint_focus"] = prefix + "と".join(side_names)
            side_context = dict(battle_context)
            # 表情連動（manifest.jsonlのcontext.faint_side）が既存経路でそのまま効く
            side_context["faint_side"] = side
            self._dispatch_commentary(
                "faint", frame, side_state, side_context,
                self._move_log_display(5), attempt_bedrock, event_time=self._now())

    def _dispatch_move_commentary(
        self,
        pokemon_name: str,
        move_name: str,
        side: str | None,
        ocr_results: list[dict],
        frame: "np.ndarray | None",
    ) -> None:
        """技ごとの実況（move_single）: 技1つ1つに専用の実況イベントをディスパッチする。

        _update_move_log が技エントリを確定登録した瞬間（entry の重複除外がそのまま
        デバウンス代わり）に呼ばれる。tentative（仮確定）な技検出でもそのまま実況する
        （取りこぼしを減らす方を優先・ユーザー決定）。ライブ/動画後付け両モードとも
        _dispatch_commentary の既存分岐にそのまま乗る。

        テストが部分構築のPipeline（Pipeline.__new__）から _update_move_log 経由で
        呼ぶケースがあるため、_ec2_url 等が未設定なら何もしない（早期return）。
        """
        if not hasattr(self, "_ec2_url"):
            return
        if not self._battle_active:
            return
        # 保留中のfaintがあれば先にフラッシュする（2026-08-20修正: move_singleは
        # _process_eventを経由しない別経路のため、move_usedのような統合処理が
        # 無く保留faintを放置していた。放置すると気絶より後のこの技実況が先に
        # 実況されてしまう＝時系列が乱れる。実機renders/2026-08-18_22-24-52で
        # 発覚——エルフーンの気絶が確定した直後なのに、メタグロスの技実況が
        # 気絶実況より先に出てしまっていた）。
        if getattr(self, "_pending_faint_state", None) is not None:
            log.info("[faintフラッシュ] move_single検知 → 先に保留faintを送信（時系列維持）")
            self._flush_pending_faint()
        game_state = _build_game_state(
            ocr_results, BattleState(), "move_single", BattleState(),
            self._classifier, ability_msg=getattr(self, "_last_ability_msg", {}))
        side_prefix = f"{side}の" if side else ""
        game_state["move_focus"] = f"{side_prefix}{pokemon_name}の{move_name}"
        battle_context = self._battle_tracker.to_context()
        if getattr(self, "_team_preview_hint", ""):
            battle_context["team_preview_hint"] = self._team_preview_hint
        type_hint = self._compute_type_hint()
        if type_hint:
            battle_context["type_hint"] = type_hint
        if getattr(self, "_last_type_hint_candidates", None):
            battle_context["_type_hint_candidates"] = self._last_type_hint_candidates
        if getattr(self, "_classifier", None) is not None:
            move_effect_hint = self._latest_move_effect_hint(self._classifier)
            if move_effect_hint:
                battle_context["move_effect_hint"] = move_effect_hint
            move_range_hint = self._latest_move_target_type(self._classifier)
            if move_range_hint:
                battle_context["move_range_hint"] = move_range_hint
        condition_hint = self._compute_condition_hint(battle_context)
        if condition_hint:
            battle_context["condition_hint"] = condition_hint
        attempt_bedrock = bool(
            self._ec2_url and "move_single" in BEDROCK_EVENTS and self._battle_active)

        # move_single は _process_event を経由しない別経路のため、保留中の
        # battle_startがあればここでも確定させる必要がある（さもないと次に
        # _process_event を通るイベント＝多くの場合battle_endまで持ち越され、
        # 進行しきった戦況でbattle_start実況が生成される事故になる。
        # 実機2026-06-03 22-57-11で確認）。
        if getattr(self, "_pending_battle_start_time", None) is not None:
            self._flush_pending_battle_start(battle_context)

        self._dispatch_commentary(
            "move_single", frame, game_state, battle_context,
            self._move_log_display(5), attempt_bedrock, event_time=self._now())

    def _dispatch_mega_evolution_commentary(
        self,
        pokemon_name: str,
        side: str,
        ocr_results: list[dict],
        frame: "np.ndarray | None",
    ) -> None:
        """メガシンカ検出時の専用実況（mega_evolution）をディスパッチする（2026-08-29新設）。

        メガシンカは数秒間の専用変身アニメーションを挟み、その間は他の技・戦況の
        動きが発生しないため、従来この区間が無実況になっていた（ユーザー指摘）。
        `_dispatch_move_commentary`と同じ設計に倣い、`_update_mega_evolution`が
        検出した瞬間に1件だけディスパッチする（重複防止は呼び出し元の
        `mega_evolved`フラグが担う）。

        テストが部分構築のPipeline（Pipeline.__new__）から呼ぶケースがあるため、
        _ec2_url 等が未設定なら何もしない（早期return・_dispatch_move_commentaryと同様）。
        """
        if not hasattr(self, "_ec2_url"):
            return
        if not self._battle_active:
            return
        # 保留中のfaintがあれば先にフラッシュする（_dispatch_move_commentaryと同じ理由:
        # このイベントも_process_eventを経由しない別経路のため、放置すると気絶より後の
        # この実況が先に出てしまい時系列が乱れる）
        if getattr(self, "_pending_faint_state", None) is not None:
            log.info("[faintフラッシュ] mega_evolution検知 → 先に保留faintを送信（時系列維持）")
            self._flush_pending_faint()
        game_state = _build_game_state(
            ocr_results, BattleState(), "mega_evolution", BattleState(),
            self._classifier, ability_msg=getattr(self, "_last_ability_msg", {}))
        side_prefix = "自分の" if side == "player" else "相手の"
        game_state["mega_evolution_focus"] = f"{side_prefix}{pokemon_name}"
        battle_context = self._battle_tracker.to_context()
        if getattr(self, "_team_preview_hint", ""):
            battle_context["team_preview_hint"] = self._team_preview_hint
        condition_hint = self._compute_condition_hint(battle_context)
        if condition_hint:
            battle_context["condition_hint"] = condition_hint
        attempt_bedrock = bool(
            self._ec2_url and "mega_evolution" in BEDROCK_EVENTS and self._battle_active)

        # move_singleと同じく_process_eventを経由しない別経路のため、保留中の
        # battle_startがあればここでも確定させる
        if getattr(self, "_pending_battle_start_time", None) is not None:
            self._flush_pending_battle_start(battle_context)

        self._dispatch_commentary(
            "mega_evolution", frame, game_state, battle_context,
            self._move_log_display(5), attempt_bedrock, event_time=self._now())

    def _update_move_log(self, ocr_results: list[dict], is_main_ocr: bool = False,
                          frame: "np.ndarray | None" = None) -> None:
        """OCR 結果から「〜の → 技名」パターンを検出して _move_log に追記する。

        スキャン対象:
          1. 全 OCR トークンの隣接ペア「[X]の」→「技名」（グローバルスキャン）
          2. メッセージボックスROI の結合テキスト内の「[ポケモン名]の[技名]」（ROIスキャン）
             ROI: x < 520, 740 < cy < 930 (BattleMessageParser と同じ領域)
        is_main_ocr=True の場合: dense scan フォールバックで仮確定した相手技の後付け修正も行う。
        frame: 技ごとの実況（move_single）ディスパッチ用。ライブモードのBedrock Vision呼び出しに使う
        （動画後付けモードでは画像を使わないため None でも可）。
        """
        _INVALID_POKEMON_KEYWORDS = {"相手", "あいて", "とも", "自分", "じぶん"}

        # ── 後付け修正: メインOCR時に仮確定エントリを正しい使い手で更新 ──────────
        # dense scan 時は msg ROI のみのため、_find_attacker_from_full_ocr() が空振りして
        # _get_active_opponent_name()（場の1匹目）で仮登録することがある。
        # その後のメインOCR で「ゴリランダーの」等のトークンが見つかれば上書き修正する。
        if is_main_ocr and self._tentative_opponent_moves and self._classifier:
            known_opps = {s.name for s in self._battle_tracker._opponent}
            all_toks = [(r.get("text", "").strip(), i)
                        for i, r in enumerate(ocr_results)
                        if r.get("confidence", 0) >= 0.25]
            for tidx, (tok, _) in enumerate(all_toks):
                if not tok.endswith("の"):
                    continue
                cand = tok[:-1].strip()
                if not cand or any(kw in cand for kw in _INVALID_POKEMON_KEYWORDS):
                    continue
                p_res = self._classifier.classify(_normalize_ocr_kana(cand))
                if not (p_res and p_res.category == CATEGORY_POKEMON and p_res.score >= 80):
                    continue
                canonical = p_res.canonical_ja or cand
                if canonical not in known_opps:
                    continue
                # 次トークンが技名か確認
                if tidx + 1 >= len(all_toks):
                    continue
                next_tok = all_toks[tidx + 1][0].rstrip("！!」、")
                mv_res = self._classifier.classify(_normalize_ocr_kana(next_tok))
                if not (mv_res and mv_res.category == "move" and mv_res.score >= 80):
                    continue
                move_name = mv_res.canonical_ja or next_tok
                # 仮確定エントリと突合（同ターン・同技名・異なるポケモンの場合のみ修正）
                cur_turn = str(self._battle_tracker.game_turn if self._battle_active else "?")
                for tent in self._tentative_opponent_moves[:]:
                    if (tent["move_name"] == move_name
                            and tent["turn_label"] == cur_turn
                            and tent["fallback_pokemon"] != canonical):
                        old_entry = tent["old_entry"]
                        new_entry = f"T{tent['turn_label']}:{canonical}の{move_name}"
                        for idx, e in enumerate(self._move_log):
                            if e == old_entry:
                                self._move_log[idx] = new_entry
                                log.info("[技ログ] 後付け修正: %s → %s", old_entry, new_entry)
                                break
                        for action in getattr(self, "_action_log", []):
                            if action.get("entry") == old_entry:
                                action["pokemon"] = canonical
                                action["tentative"] = False
                        self._tentative_opponent_moves.remove(tent)

        def _is_invalid_pokemon(name: str) -> bool:
            """「相手」「あいて」等を含む名前は無効（ROI結合テキストの部分マッチ誤登録を防ぐ）"""
            return any(kw in name for kw in _INVALID_POKEMON_KEYWORDS)

        def _try_register(pokemon_name: str, move_candidate: str, is_opponent: bool = False,
                          tentative: bool = False, is_player: bool = False) -> bool:
            """ポケモン名+技名候補を検証して _move_log に登録。登録したら True を返す。
            is_opponent=True の場合は update_move で相手チームのみを検索する。
            is_player=True はメッセージが使い手名から始まる（「相手の」が無い）＝自分の技の
            手がかり。同名ミラー戦の陣営判定にだけ使う（2026-12-10）。
            tentative=True（呼び出し元指定、またはロスター名前方一致救済経由／学習不可能技
            だった場合に内部で昇格）の場合は「（推定）」表示＋後付け修正の対象として
            _tentative_opponent_moves に記録する。
            """
            pokemon_name = pokemon_name.strip().rstrip("！!」、")
            move_candidate = move_candidate.strip().rstrip("！!」、")
            if not pokemon_name or _is_invalid_pokemon(pokemon_name):
                return False
            if not move_candidate or len(move_candidate) < 3:
                return False
            # ロスター名前方一致救済（下記）を経由した場合や、解決したポケモンの
            # 学習可能技リストに無い技だった場合は tentative 扱いにする
            # （断片一致幽霊技対策: 「ドドゲザンのドゲザン」のように、OCR断片が
            # ポケモン名の見切れとしても技名としても偶然どちらも実在名として通って
            # しまうケースは、個別の検証だけでは正当な登録と区別できないため）
            via_roster_fallback = False
            if self._classifier:
                # ポケモン名を正規化（OCR揺らぎ補正: 例 イエツサン → イエッサン）
                # entry の重複チェックを確実に機能させるため、技名分類より先に実施する
                p_result = self._classifier.classify(_normalize_ocr_kana(pokemon_name))
                if p_result and p_result.category == CATEGORY_POKEMON and p_result.score >= 80:
                    pokemon_name = p_result.canonical_ja or pokemon_name
                else:
                    # 図鑑全体のファジー分類に失敗した場合でも、既にロスターにいる
                    # ポケモンの使用者名見切れ（例: 「ドドゲザンの」→「ドゲザンの」）の
                    # 可能性があるため、ロスター名との前方一致吸収（_get_or_create と同じ
                    # 考え方）で救済を試みる。それも失敗するなら生のOCR断片を技ログへ
                    # 流すリスクが高いため登録を拒否する。
                    # （実機で「トムの」「キの」等の見切れ断片が無検証のまま
                    #   「信頼度高」技として実況に渡っていたバグの再発防止）
                    roster_names = {s.name for s in self._battle_tracker._player} | \
                                   {s.name for s in self._battle_tracker._opponent}
                    matched = next(
                        (rn for rn in roster_names
                         if min(len(rn), len(pokemon_name)) >= self._battle_tracker._ABSORB_MIN_LEN
                         and self._battle_tracker._fuzzy_name_match(rn, pokemon_name)),
                        None,
                    )
                    if matched:
                        log.info("[技ログ] 使用者名候補 %s はロスターの %s の見切れ断片と判定 → 補正",
                                 pokemon_name, matched)
                        pokemon_name = matched
                        via_roster_fallback = True
                    else:
                        log.debug("[技ログ] 使用者名候補 %s を分類・ロスター一致とも失敗のため棄却（技候補: %s）",
                                  pokemon_name, move_candidate)
                        return False
                # 陣営判定クロスチェック（2026-08-14・OCR文字列ヒューリスティックの
                # 誤検出対策）: is_opponent は直前OCRトークンに「相手/あいて」の文字列が
                # 含まれるかだけの弱い判定（このすぐ下のスキャンロジック参照）。解決済みの
                # pokemon_name が自分ロスターにのみ存在する（相手ロスターには居ない）ことが
                # 確定しているのに is_opponent=True だった場合、OCR誤検出と判断して
                # 自分側に補正する（実況の陣営逆転・相手ロスターへの誤登録を同時に防ぐ）。
                # 同名ミラー戦（両陣営に存在）や未登録の場合は補正せず既存の
                # ヒューリスティックを尊重する（move_user_side側のNone判定に委ねる）。
                if is_opponent:
                    in_player = any(s.name == pokemon_name for s in self._battle_tracker._player)
                    in_opponent = any(s.name == pokemon_name for s in self._battle_tracker._opponent)
                    if in_player and not in_opponent:
                        log.warning(
                            "[技ログ] 陣営判定の矛盾を検出: %s は自分ロスターのみに登録済みだが"
                            "「相手」のOCR手がかりを検出 → 自分側と判定して上書き（誤登録防止）",
                            pokemon_name)
                        is_opponent = False
                # is_opponent=True で技ログにだけ記録されロスター未登録のケースを
                # 即座に校正登録する（実機: 07-00-19でガブリアスの繰り出しメッセージが
                # OCR取りこぼしで検知されないまま技ログにだけ記録され、ロスター未登録
                # 状態がBedrockへの矛盾したcontextとして露呈し「保留」応答を誘発した）。
                # 技名はこの時点で既にPokeClassifierスコア80以上（またはロスター名
                # 前方一致）で確定済みの高信頼情報のため、低信頼OCR経路の幽霊登録
                # ヒステリシス（_NEW_NAME_CONFIRM_COUNT）を経由せず register_opponent_on_field
                # （_get_or_create low_trust=False）で即時登録してよいと判断。
                if is_opponent:
                    known_opp = {s.name for s in self._battle_tracker._opponent}
                    if pokemon_name not in known_opp:
                        self._battle_tracker.register_opponent_on_field(pokemon_name)
                        log.info("[戦況] 技ログから相手 %s をロスターへ校正登録（繰り出し検知漏れ救済）",
                                 pokemon_name)
                # OCR 大文字かな誤読を補正してから分類（例: チエ→チェ, きよじゆ→きょじゅ）
                normalized = _normalize_ocr_kana(move_candidate)
                result = self._classifier.classify(normalized)
                # 画面の数字が技名の頭にくっついた読み（「2ふぶき」・2026-12-10）。
                # 「10まんボルト」のように数字で始まる技もあるので、数字を外した方が
                # 技として高く一致する場合だけ外す
                digits = re.match(r"[0-9０-９]+", normalized)
                if digits and len(normalized) > digits.end():
                    alt = self._classifier.classify(normalized[digits.end():])
                    if alt.category == "move" and alt.score > result.score:
                        move_candidate = move_candidate[digits.end():]
                        result = alt
                # score < 80 は誤検出リスクが高いため除外
                # confident=False(80-90点台) でも category=move なら採用
                if result.category != "move":
                    return False
                if result.score < 80:
                    return False
                if len(result.canonical_ja) > len(move_candidate) * 1.5:
                    return False
                move_name = result.canonical_ja or move_candidate
                # 推定（tentative）にする条件（2026-12-10改訂）:
                #  - ロスター名前方一致救済を経由した
                #  - そのポケモンが覚えない技（僅差の2位候補を覚えるならそちらを確定で採用）
                #  - 僅差の2位候補（例: パワージェム⇔パワーシェア）もそのポケモンが覚える
                # 一致度が80〜90点（「ハイバーボイス」等の1文字違い）でも、2位候補が無く
                # そのポケモンが覚える技なら確定にする。以前は confident（90点以上）で
                # ないだけで推定にしていたため、実機で推定の技の多くが読み違い1文字だった
                runner_up = getattr(result, "runner_up_ja", "") or ""
                is_learnable = self._classifier.is_move_learnable
                if via_roster_fallback:
                    tentative = True
                elif not is_learnable(pokemon_name, move_name):
                    if runner_up and is_learnable(pokemon_name, runner_up):
                        log.info("[技ログ] %s は %s が覚えないため、僅差候補の %s を採用",
                                 move_name, pokemon_name, runner_up)
                        move_name = runner_up
                    else:
                        tentative = True
                elif runner_up and is_learnable(pokemon_name, runner_up):
                    tentative = True
            else:
                move_name = move_candidate
            # 同名ミラー戦: 自分の型に無い技なら相手の個体の技（「相手の」の読み落とし
            # 対策・2026-12-11）。推定の技は技名自体が怪しいので使わない
            mirror = self._is_same_name_mirror(pokemon_name)
            own_moves = self._own_moves_for(pokemon_name) if mirror else set()
            if mirror and own_moves and not tentative and move_name not in own_moves and not is_opponent:
                log.info("[技ログ] 同名ミラー: %s は自分の %s の型に無いので相手の技とする",
                         move_name, pokemon_name)
                is_opponent, is_player = True, False
            # dense scan 起点ターンが設定されている場合はそれを優先する。
            # 交代演出中の COMMAND 誤検知で game_turn が先行して増えても、
            # 技は dense scan を起動した時点のターン番号に記録される。
            if self._dense_scan_start_turn is not None:
                turn_label = self._dense_scan_start_turn
            else:
                turn_label = self._battle_tracker.game_turn if self._battle_active else "?"
            entry = f"T{turn_label}:{pokemon_name}の{move_name}"
            # 同ターン・同技の重複を除外（OCR誤読による使用者名違いの重複登録を防ぐ）
            # 例: T7:プテラのいわなだれ が登録済みの場合、T7:プーラのいわなだれ は登録しない
            # ダブルバトルで同一ターンに2匹が異なるポケモンとして場に出ている場合は
            # 使用者名も突き合わせ、実在の別ポケモンによる正当な同時使用は除外しない
            # （2026-08-24修正・従来はターン+技名だけで判定しており、ダブルスで2匹が
            # 同じ技を使うケースが丸ごと消えていた。実機2026-08-23_22-15-43のfbで発覚:
            # コノヨザルのれいとうパンチ登録後、同ターンのラグラージのれいとうパンチが
            # 無条件でスキップされ無実況になっていた）。
            on_field_names = (
                {p.name for p in self._battle_tracker._player if p.on_field and not p.fainted}
                | {p.name for p in self._battle_tracker._opponent if p.on_field and not p.fainted}
            )
            # 先に使ったポケモンは、後の技が出るまでに倒れたり交代したりして場にいない
            # ことがあるので、場ではなく登録済みの全員と突き合わせる（2026-12-30修正・実機
            # 2026-12-29 21-23-19 T3: ボーマンダがハイパーボイスのあと倒れ、同じターンの
            # アシレーヌのハイパーボイスが読み直し扱いで消えていた）
            roster_names = {p.name for p in (self._battle_tracker._player
                                             + self._battle_tracker._opponent)}
            is_duplicate = False
            for e in self._move_log:
                if not (e.startswith(f"T{turn_label}:") and e.endswith(f"の{move_name}")):
                    continue
                m = self._MOVE_LOG_ENTRY_RE.match(e)
                existing_user = m.group(1) if m else None
                if existing_user == pokemon_name:
                    is_duplicate = True  # 完全一致＝同一登録の再検出
                    break
                if (pokemon_name in on_field_names and existing_user in roster_names
                        and existing_user != pokemon_name):
                    continue  # 別々の実在ポケモンによる正当な同時使用
                is_duplicate = True  # 使用者名がロスターと一致しない＝OCR誤読の疑い
                break
            # 同名ミラー戦で、同じターンに両陣営の同名個体が同じ技を使った（2026-12-11・
            # 実機16-31-25 T9: 自分と相手のオオニューラが両方インファイト）。技ログの
            # 文字列には陣営が無いため、2回目を同じ技の読み直しとして捨てていた
            force_new = False
            if is_duplicate and mirror and (is_opponent or is_player):
                same = [a for a in getattr(self, "_action_log", [])
                        if a.get("entry") == entry and a.get("kind") == "move"]
                this_side = "相手" if is_opponent else "自分"
                if same and not any(a.get("side") == this_side for a in same):
                    gap = float(self._now()) - max(a["event_time"] for a in same)
                    if move_name in own_moves and gap > self._MIRROR_REREAD_SEC:
                        log.info("[技ログ] 同名ミラー: 同じターンの%sの %s を別の技として記録（前の読みから%.1f秒）",
                                 this_side, entry, gap)
                        force_new = True
            if is_duplicate and not force_new:
                if is_opponent and mirror:
                    # 同名ミラー戦: 先に「相手の」が読めずに登録した同じ技を、後から読めた
                    # 「相手の」付きの読みで相手側に直す（2026-12-10）。上の force_new で
                    # 別の技と判断したもの・相手側に記録済みのものは直さない
                    same = [a for a in getattr(self, "_action_log", []) if a.get("entry") == entry]
                    if not any(a.get("side") == "相手" for a in same):
                        for a in same:
                            log.info("[技ログ] 「相手の」付きの再読で陣営を修正: %s（%s → 相手）",
                                     entry, a.get("side"))
                            a["side"] = "相手"
                if not tentative:
                    # 名前の頭が欠けた読み（「マンダの」）で推定登録した技を、後から
                    # 欠けずに読めた同じ技で確定に上げる（2026-12-10・実機で残った推定2件）
                    for tent in self._tentative_opponent_moves[:]:
                        if tent["old_entry"] == entry:
                            self._tentative_opponent_moves.remove(tent)
                            log.info("[技ログ] 再読で推定を確定に変更: %s", entry)
                    for a in getattr(self, "_action_log", []):
                        if a.get("entry") == entry:
                            a["tentative"] = False
                log.debug("[技ログ] 同ターン同技の重複スキップ: %s", entry)
                return False
            # 同じターンに技を記録済みのポケモンへの推定の技は追加しない（2026-12-10）。
            # 1匹が1ターンに使う技は1つなので、読み欠け（「ボーマンダのーボイス」→
            # エコーボイス）による2つ目の技と判断する。同名ミラー戦では相手側の同名個体の
            # 技と区別できないため対象外にする
            if tentative and not self._is_same_name_mirror(pokemon_name):
                same_turn_moves = [
                    e for e in self._move_log
                    if e.startswith(f"T{turn_label}:{pokemon_name}の")]
                if same_turn_moves:
                    log.info("[技ログ] 同ターンに技を記録済みのため推定の技を追加しない: %s（記録済み: %s）",
                             entry, same_turn_moves[-1])
                    return False
            if force_new or entry not in self._move_log[-3:]:
                self._move_log.append(entry)
                if len(self._move_log) > self._MAX_MOVE_LOG:
                    self._move_log.pop(0)
                log.info("[技ログ] 検出: %s%s", entry, "（仮確定）" if tentative else "")
                # レンダーモード: 技が画面に映った瞬間の動画内時刻を記録
                # （台本パスがライブ実況風の時刻アンカーとして使う）
                move_side = self._battle_tracker.move_user_side(
                    pokemon_name, is_opponent=is_opponent, is_player=is_player)
                # getattr: テストが部分構築のPipelineで_update_move_logを呼ぶため
                render_sink = getattr(self, "_render_sink", None)
                if render_sink is not None:
                    render_sink.add_moment(self._now(), "move", entry, side=move_side)
                self._record_action("move", move_side, pokemon_name, detail=move_name,
                                    entry=entry, tentative=tentative,
                                    turn=str(turn_label))
                # 技ごとの実況（move_single）: 技1つ1つに専用の実況イベントをディスパッチする。
                # entry の重複除外（この if ブロック自体）がそのままデバウンス代わりになる。
                # tentative（仮確定）でも実況する（取りこぼしを減らす方を優先・ユーザー決定）
                self._dispatch_move_commentary(pokemon_name, move_name, move_side, ocr_results, frame)
                if tentative:
                    self._tentative_opponent_moves.append({
                        "old_entry": entry,
                        "move_name": move_name,
                        "turn_label": str(turn_label),
                        "fallback_pokemon": pokemon_name,
                    })
                if self._battle_active:
                    self._battle_tracker.update_move(pokemon_name, move_name, is_opponent=is_opponent)
                    self._battle_tracker.apply_status_from_move(pokemon_name, move_name)
                    # 技検出成功時: 次の技メッセージを取りこぼさないよう dense scan を最低 90 フレーム維持。
                    # ただし move_used で 9999 にセット済みの場合は縮小しない（max で保護）。
                    if self._dense_scan_remaining < 90:
                        self._dense_scan_remaining = max(self._dense_scan_remaining, 90)
                        log.debug("[密集OCR] 技検出 → dense scan 最低 90 フレーム維持")
                return True
            return False

        def _get_active_opponent_name() -> str | None:
            """場に出ている相手ポケモン名を返す（1匹だけ確定している場合に限る）。
            「相手の[技]」のように相手名がROI外でトークン未取得の場合の代替用。

            ダブルバトルで2匹とも場に出ている場合、以前は決め打ちで1匹目を返して
            いたため、実際は2匹目が使った技を1匹目の技として誤登録するケースが
            あった（実機: ソーラービーム→フシギバナ等3件）。使い手を一意に絞れない
            場合は None を返し、技ログへの登録自体を諦める（誤帰属よりタグ無しの
            方が安全という方針・set_not_on_field/move_user_side と同じ考え方）。
            """
            on_field_o = [p for p in self._battle_tracker._opponent
                          if p.on_field and not p.fainted]
            return on_field_o[0].name if len(on_field_o) == 1 else None

        def _find_attacker_from_full_ocr() -> str | None:
            """全OCR結果（ROI外含む）から「Xの」形式の相手ポケモン名トークンを探す。
            「相手のザマゼンタのきょじゅうだん」のように相手名がROI外に出るケースに対応。
            dense scan 時は msg ROI のみのため、キャッシュしたメインOCR結果も検索する。
            known_opponents に一致すれば即採用。未一致でも有効なポケモン名なら投機的候補として返す。
            上部HPバー等の誤マッチを防ぐためメッセージボックス付近（cy > 600）のみ対象。
            """
            if not self._classifier:
                return None
            known_opponents = {s.name for s in self._battle_tracker._opponent}
            # メッセージボックス直上エリアのみ対象（cy > 600）。
            # 上部HPバー（y≈50-200）やUI中段（y≈200-600）の誤マッチを防ぐ。
            # メッセージ付近（y≈600-740）に出るポケモン名トークンのみを拾う。
            _MSG_AREA_Y_MIN = BattleMessageParser.MSG_Y_MIN - 140  # 600
            # dense scan 時は ocr_results が msg ROI のみ → メインOCRキャッシュも合わせて検索する
            search_sources = ocr_results
            if self._last_full_ocr_results and self._last_full_ocr_results is not ocr_results:
                search_sources = list(ocr_results) + self._last_full_ocr_results
            speculative: str | None = None  # known_opponents 未一致でも有効なポケモン名
            for r in search_sources:
                if r["confidence"] < 0.25:
                    continue
                bbox = r.get("bbox", [])
                if not bbox:
                    continue
                cy_r = (bbox[0][1] + bbox[2][1]) / 2
                if cy_r < _MSG_AREA_Y_MIN:
                    continue  # 上部HPバー・ポケモン名表示エリアは除外
                text = r.get("text", "").strip()
                # 「Xの」（所有格）または「Xは」（主語助詞）で終わるトークンを使い手候補とする。
                # 例: 「バドレックスの」→ バドレックス / 「イエツサンは」→ イエッサン
                if text.endswith("の") or text.endswith("は"):
                    candidate = text[:-1].strip()
                else:
                    continue
                if not candidate or _is_invalid_pokemon(candidate):
                    continue
                result = self._classifier.classify(_normalize_ocr_kana(candidate))
                if (result
                        and result.category == CATEGORY_POKEMON
                        and result.score >= 80):
                    canonical = result.canonical_ja or candidate
                    if canonical in known_opponents:
                        return canonical  # 確定: known_opponents に一致
                    if speculative is None:
                        speculative = canonical  # 投機的候補（スロット割当前の可能性）
                        log.debug("[技ログ] _find_attacker 投機的候補: %s（未known）", canonical)
            if speculative:
                log.debug("[技ログ] _find_attacker 投機的候補を採用: %s", speculative)
            return speculative

        def _name_hint_from(prefix: str) -> str | None:
            """「相手の」と技名の間に読めた、使い手名の切れ端を取り出す（2026-12-12）。
            例: 「あいて相手ヌ」→「ヌ」（アシレーヌの頭が欠けた読み）。
            「相手」「あいて」より後ろの部分だけを見る。何も残らなければ None。
            """
            rest = prefix
            for kw in ("相手", "あいて"):
                k = rest.rfind(kw)
                if k >= 0:
                    rest = rest[k + len(kw):]
            rest = rest.strip().lstrip("のは").strip()
            if not rest or _is_invalid_pokemon(rest) or len(rest) > 6:
                return None
            return rest

        _SMALL_KANA = str.maketrans("ァィゥェォッャュョヮ", "アイウエオツヤユヨワ")

        def _hint_fits(name: str, hint: str) -> bool:
            """切れ端の文字が、名前の中に同じ順番で全部入っているか（小さい字は大きい字とみなす）。
            頭が欠けた「ヌ」（アシレーヌ）も、真ん中が抜けた「オオラ」（オオニューラ）・
            「ヤバヤ」（ヤバソチャ）も合う。"""
            n = _normalize_ocr_kana(name).translate(_SMALL_KANA)
            it = iter(n)
            return all(ch in it for ch in _normalize_ocr_kana(hint).translate(_SMALL_KANA))

        def _opponents_matching_hint(hint: str) -> list[str]:
            """場にいる相手（気絶していない）のうち、切れ端と合うもの。"""
            return [p.name for p in self._battle_tracker._opponent
                    if p.on_field and not p.fainted and _hint_fits(p.name, hint)]

        def _try_register_opponent_attack(move_cand: str, name_hint: str | None = None) -> bool:
            """「相手の[move_cand]」パターンの技登録。
            move_cand が「ポケモン略称+技名」の連結OCR誤読の場合は分割して正しい使い手で登録。
            例: 「イエてだすけ」→ イエッサンのてだすけ として登録。
            通常ケースは _find_attacker_from_full_ocr → _get_active_opponent_name の順で使い手を特定。

            name_hint（使い手名の切れ端・例「ヌ」）があるときは、場にいる相手のうち切れ端と
            合う（_hint_fits）1匹を使い手にする。切れ端と合わない候補は採らない
            （実機17-10-48のT4: 「相手 / ヌの / まもる」が、キャッシュに残っていた直前の
            メガシンカのメッセージ「バクーダは」のせいでバクーダの技になっていた）。
            """
            cleaned_cand = move_cand.rstrip("！!」、")
            if not cleaned_cand:
                return False
            # ── 先頭2文字がポケモン略称 + 残りが有効な技 → 分割登録 ────────────
            # 「イエてだすけ」= イエッサン略称 + てだすけ の連結誤読を修正する。
            # remainder が有効な技かを事前確認し、有効なら split パスで完結する。
            # （重複登録で _try_register が False を返した場合も通常ルートには進まない）
            # ブリザードランスのように「ブリ」=ブリムオン略称で誤判定されても
            # 「ザードランス」が技として無効なら通常ルートへフォールスルーする。
            if self._classifier and len(cleaned_cand) >= 4:
                prefix2 = cleaned_cand[:2]
                # OCR 清音→濁音誤読を考慮した候補を生成。
                # 例: 「バト」→「バド」（バドレックス の OCR 誤読）
                # ト→ド, テ→デ はポケモン名頭文字の混同で最頻出。
                _DAKUTEN = {"ト": "ド", "テ": "デ", "ツ": "ズ"}
                prefix_variants = [prefix2]
                if len(prefix2) == 2 and prefix2[1] in _DAKUTEN:
                    prefix_variants.append(prefix2[0] + _DAKUTEN[prefix2[1]])
                known_opp_set = {s.name for s in self._battle_tracker._opponent}
                for pfx in prefix_variants:
                    p_pfx = self._classifier.classify(_normalize_ocr_kana(pfx))
                    if not (p_pfx
                            and p_pfx.category == CATEGORY_POKEMON
                            and p_pfx.score >= 80):
                        continue
                    canonical = p_pfx.canonical_ja or pfx
                    # Classifierが同スコアで別ポケモン（例: バド→バンバドロ）を返した場合、
                    # known_opponents に pfx で始まる実際の対戦ポケモンがいればそちらを優先する。
                    if canonical not in known_opp_set:
                        alt = next((n for n in known_opp_set if n.startswith(pfx)), None)
                        if not alt:
                            continue
                        canonical = alt
                    remainder = cleaned_cand[2:].lstrip()
                    if len(remainder) >= 3:
                        rem_result = self._classifier.classify(_normalize_ocr_kana(remainder))
                        if rem_result and rem_result.category == "move" and rem_result.score >= 80:
                            # 分割パスが有効 → 登録（重複でも通常ルートには進まない）
                            _try_register(canonical, remainder, is_opponent=True)
                            return True
                    # remainder が技でない → 通常ルートへフォールスルー
                    break
            # ── 通常ルート: 全OCR → active opponent の順で使い手を特定 ────────
            # 同ターン・同技がすでに別ポケモンで登録済みなら重複スキップ。
            # 例: 「イエッサンのてだすけ」登録済み → 「相手のてだすけ」でザマゼンタ重複を防ぐ。
            if self._classifier:
                mv_check = self._classifier.classify(_normalize_ocr_kana(cleaned_cand))
                if mv_check and mv_check.category == "move" and mv_check.score >= 80:
                    canonical_move = mv_check.canonical_ja or cleaned_cand
                    turn_label = self._battle_tracker.game_turn if self._battle_active else "?"
                    for recent in self._move_log[-6:]:
                        if (recent.startswith(f"T{turn_label}:")
                                and recent.endswith(f"の{canonical_move}")):
                            log.debug("[技ログ] 同ターン同技が登録済みのためスキップ: %s", canonical_move)
                            return False
            if name_hint:
                hinted = _opponents_matching_hint(name_hint)
                if len(hinted) == 1:
                    log.info("[技ログ] 使い手名の切れ端「%s」→ 場にいる相手の %s と判定",
                             name_hint, hinted[0])
                    return _try_register(hinted[0], cleaned_cand, is_opponent=True)
            attacker = _find_attacker_from_full_ocr()
            if attacker and name_hint and not _hint_fits(attacker, name_hint):
                log.info("[技ログ] 使い手候補 %s は切れ端「%s」と合わないので採らない",
                         attacker, name_hint)
                attacker = None
            if attacker:
                return _try_register(attacker, cleaned_cand, is_opponent=True)
            # フォールバック: 場に1匹しかいなければ仮確定（仮確定・後付け修正の対象）。
            # 2匹とも場にいる場合は _get_active_opponent_name が None を返すため未登録のまま
            fallback = _get_active_opponent_name()
            if fallback and name_hint and not _hint_fits(fallback, name_hint):
                fallback = None
            if fallback:
                return _try_register(fallback, cleaned_cand, is_opponent=True, tentative=True)
            return False

        # ── メッセージボックスROI トークン収集 ──────────────────────────────────
        # スキャン1・2・2フォールバック共通: MSG ROI 内のトークンのみを対象とする。
        # ROI外（HPバー・コマンドUI等）のOCR誤読による誤検出を防ぐ。
        msg_items: list[tuple[float, float, str]] = []
        for r in ocr_results:
            if r["confidence"] < 0.35:
                continue
            bbox = r.get("bbox", [])
            if not bbox:
                continue
            cx = (bbox[0][0] + bbox[2][0]) / 2
            cy = (bbox[0][1] + bbox[2][1]) / 2
            if (cx < BattleMessageParser.MSG_X_MAX
                    and BattleMessageParser.MSG_Y_MIN < cy < BattleMessageParser.MSG_Y_MAX):
                msg_items.append((cy, cx, r["text"].strip()))
        if msg_items:
            msg_items.sort(key=lambda t: (round(t[0] / 40), t[1]))

        # ── スキャン1: メッセージROIトークンのペアスキャン「[X]の/は」→「技名」 ──────
        # 「の」エンディング: 直後トークンを技名候補として試みる
        #   例: 「バドレックスの」→「ブリザードランス」
        # 「は」エンディング: 後続 _HA_SCAN_WINDOW 個のトークンを技名候補として試みる
        #   例: 「イエツサンは」→「ザマゼンタを」「てだす」… 「手助けする」
        #       → _MOVE_ALIAS_MAP で「てだすけ」に変換 → PokeClassifier が move と判定して登録
        #   例: 「バドレックスは」→「まもるを」→ 末尾助詞除去で「まもる」→ move 判定して登録
        # どちらも PokeClassifier (score >= 80, category == move) が誤登録を防ぐ。
        # ※ ROI外のUI要素（HPバー・コマンド選択等）の誤読によるノイズをROI絞り込みで排除。
        _HA_SCAN_WINDOW = 4
        texts = [t[2] for t in msg_items if t[2]]  # msg_items から confidence>=0.35 のトークン
        for i, text in enumerate(texts):
            is_opp = _has_opponent_prefix(texts[:i])
            # メッセージが使い手名から始まる＝「相手の」が無い＝自分の技
            is_own = i == 0
            if text.endswith("の"):
                pokemon_name = text[:-1]
                if _is_invalid_pokemon(pokemon_name):
                    # 「相手の」→ _try_register_opponent_attack で使い手特定+分割誤読修正
                    if ("相手" in pokemon_name or "あいて" in pokemon_name) and i + 1 < len(texts):
                        _try_register_opponent_attack(texts[i + 1])
                elif i + 1 < len(texts):
                    _try_register(pokemon_name, texts[i + 1], is_opponent=is_opp, is_player=is_own)
            elif text.endswith("は"):
                pokemon_name = text[:-1]
                if _is_invalid_pokemon(pokemon_name):
                    continue
                if _PASSIVE_MOVE_MSG_RE.search("".join(texts[i + 1:i + 1 + _HA_SCAN_WINDOW])):
                    continue  # 技を受けた側・封じられた側のメッセージ（使い手ではない）
                for j in range(i + 1, min(i + 1 + _HA_SCAN_WINDOW, len(texts))):
                    # _MOVE_ALIAS_MAP で変形表記を先に正規化（例: 「手助けする」→「てだすけ」）
                    candidate = _MOVE_ALIAS_MAP.get(texts[j], texts[j])
                    # 末尾の助詞・句読点を除去（例: 「まもるを」→「まもる」）
                    candidate = candidate.rstrip("をにはがもでて！!」、")
                    _try_register(pokemon_name, candidate, is_opponent=is_opp, is_player=is_own)

        # ── スキャン2: メッセージボックスROI の結合テキスト ─────────────────
        # BattleMessageParser と同じ ROI からトークンを収集・結合し、
        # 「[ポケモン名]の[技名]」パターンを正規表現で抽出する。
        # スキャン1で拾えなかった「の」入り単一トークンや前後に文字が混じるケースを補完。
        if msg_items:
            msg_text = "".join(t[2] for t in msg_items)
            if msg_text.strip():
                log.info("[OCR/メッセージ] %s", msg_text[:120])
            for m in _MOVE_IN_MSG_RE.finditer(msg_text):
                poke_name = m.group(1)
                if _is_invalid_pokemon(poke_name):
                    # 「相手の[技]」→ _try_register_opponent_attack で使い手特定+分割誤読修正
                    if "相手" in poke_name or "あいて" in poke_name:
                        _try_register_opponent_attack(m.group(2), _name_hint_from(poke_name))
                else:
                    _try_register(poke_name, m.group(2), is_player=m.start() == 0)

            # ── スキャン2フォールバック: 「の」欠落対応・技名直接検索 ──────────
            # OCRが「ミライドンの」を「ミライドン」と読んだ場合に対応。
            # メッセージROIのトークンを個別に技名判定し、直前トークンをポケモン名として登録する。
            # メッセージROI内のトークンのみを対象とするため誤検出リスクが低く、
            # dense scanの状態に依存しないため技出現タイミングを問わず動作する。
            if self._classifier and not _PASSIVE_MOVE_MSG_RE.search(msg_text):
                # 受け身のメッセージは直前トークンが使い手ではない（「Xは かなしばりで」）
                for i, (_cy, _cx, token) in enumerate(msg_items):
                    cleaned = token.rstrip("！!」、")
                    if len(cleaned) < 3:
                        continue
                    move_result = self._classifier.classify(_normalize_ocr_kana(cleaned))
                    if not (move_result
                            and move_result.category == "move"
                            and move_result.score >= 80):
                        continue
                    if i == 0:
                        continue
                    orig_prev = msg_items[i - 1][2]
                    if orig_prev.endswith("を"):
                        # 「ザマゼンタを」= 技の対象（受け手）であり使い手ではない → スキップ
                        # 例: 「イエッサンはザマゼンタをてだすけ」の「ザマゼンタを」は対象
                        continue
                    prev_text = orig_prev.rstrip("のは！!」、")
                    if len(prev_text) < 2:
                        continue
                    p_result = self._classifier.classify(_normalize_ocr_kana(prev_text))
                    if not (p_result
                            and p_result.category == CATEGORY_POKEMON
                            and p_result.score >= 80):
                        # 「相手」等の無効トークン → _try_register_opponent_attack で使い手特定
                        if "相手" in prev_text or "あいて" in prev_text:
                            _try_register_opponent_attack(cleaned)
                        continue
                    if len(prev_text) < 3:
                        # 2文字トークン（例: 「イエ」）は canonical_ja の先頭一致も必須。
                        # 「ザー」→「リザード」のような後方一致の誤マッチを防ぐ。
                        canonical = p_result.canonical_ja or ""
                        if not canonical.startswith(prev_text):
                            continue
                    is_opp = _has_opponent_prefix([t[2] for t in msg_items[:i - 1]])
                    _try_register(prev_text, cleaned, is_opponent=is_opp, is_player=i == 1)


# ─── エントリポイント ──────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="ポケモン対戦実況AI パイプライン（Sprint 5）")
    parser.add_argument("--camera",  type=int,   default=3,
                        help="OBS仮想カメラのデバイス番号（デフォルト: 3）")
    parser.add_argument("--input",   default=None,
                        help="動画ファイルのパス（指定時はカメラの代わりに動画を使用）")
    parser.add_argument("--model",   default=None,
                        help="YOLOv8 カスタムモデルのパス（状態異常検出用・例: runs/detect/train4/weights/best.pt）。"
                             "現在はテキストOCRで代替済みのためデフォルト無効。将来再利用する場合のみ指定")
    parser.add_argument("--ball-model", default=None,
                        help="ボール検出専用モデルのパス（例: runs/detect/train7/weights/best.pt）。"
                             "現在はパイプラインで未使用（デフォルト無効）。将来再利用する場合のみ指定")
    parser.add_argument("--end-model", default=None,
                        help="終了画面検出モデルのパス（例: runs/detect/train_end_screen2/weights/best.pt）")
    parser.add_argument("--interval", type=float, default=1.0,
                        help="キャプチャ間隔（秒、デフォルト: 1.0）")
    parser.add_argument("--speaker", type=int,   default=2,
                        help="VOICEVOX 話者 ID（デフォルト: 2 = 四国めたん・--tts voicevox 時のみ有効）")
    parser.add_argument("--tts", choices=TTS_ENGINES, default=DEFAULT_TTS_ENGINE,
                        help="音声合成エンジン（既定 sbv2＝Style-Bert-VITS2・scripts/sbv2_server.py の起動が必要。"
                             "gsv＝GPT-SoVITS・動画モード専用・パス1では合成せずパス1.2 scripts/synthesize_tts.py で合成。"
                             "voicevox＝VOICEVOX）")
    parser.add_argument("--sbv2-url", default=None,
                        help="SBV2サーバーのURL（既定 http://localhost:5100）")
    parser.add_argument("--cpu",     action="store_true",
                        help="EasyOCR を CPU モードで実行（GPU 無効）")
    parser.add_argument("--conf",    type=float, default=0.5,
                        help="YOLO 信頼度閾値（デフォルト: 0.5）")
    parser.add_argument("--ec2-url", default=None,
                        help="EC2 API の URL（例: http://<EC2-IP>:5000）。指定時に Bedrock Vision を使用。")
    parser.add_argument("--audio-device", type=int, default=None,
                        help="音声出力デバイス番号（省略でシステムデフォルト）")
    parser.add_argument("--video-fps", type=float, default=2.0,
                        help="動画解析時のサンプリングレート（fps、デフォルト: 2.0）"
                             " ─ 高いほど技名取りこぼしが減るがCPU負荷増")
    parser.add_argument("--render-out", default=None,
                        help="実況動画レンダリング素材の出力ディレクトリ（ADR-009 パス1）。"
                             "指定時は実況音声を再生せず WAV + manifest.jsonl を保存する。"
                             "--input（動画モード）との併用を想定。")
    parser.add_argument("--game-mode", default="sv", choices=["sv", "champions"],
                        help="PokeClassifier のポケモン fuzzy マッチ対象（デフォルト: sv=全1025匹）。"
                             "'champions' 指定時は champions_pokemon テーブルの許可リストのみに絞り込む"
                             "（要 scripts/update_champions_roster.py によるデータ投入）。")
    parser.add_argument("--persona", default="kurepi", choices=["kurepi", "neutral"],
                        help="実況のキャラクター設定（デフォルト: kurepi=花圓くれぴ）。"
                             "'neutral' 指定時は花圓くれぴの名前・自称・口調を含まない"
                             "中立実況になる（3Dモデル一時差し替え検証用のオプション・"
                             "2026-08-14）。--ec2-url使用時はEC2側server.pyにも同じ変更を"
                             "デプロイしないとBedrock経路には反映されない点に注意。")
    parser.add_argument("--debug-prompts", action="store_true",
                        help="LLM（Phi-3ローカルフォールバック）に実際に送るプロンプト全文を"
                             "ログに出力する（RAGヒント等の確認用・2026-08-21）。"
                             "Bedrock（EC2 server.py）側のプロンプトはこのフラグでは出ない。"
                             "EC2側で見たい場合はserver.py起動環境の環境変数 DEBUG_PROMPTS=1 を"
                             "別途設定すること。")
    parser.add_argument("--record-only", action="store_true",
                        help="戦況DB（data/battle_situations.sqlite）への記録だけを行う（2026-12-09）。"
                             "動画スキャンは通常どおり行うが、実況文の生成（Bedrock/Phi-3）と"
                             "音声合成はしないので --ec2-url・TTSサーバーは不要。--input 必須。"
                             "--render-out 省略時は renders/_record_only/<動画名> に作業用の"
                             "素材が出る（⚠️既存の実況素材フォルダを指定すると中身が消えるので注意）")

    parser.add_argument("--from-scan", metavar="DIR",
                        help="保存済みのスキャン結果（DIR/scan_cache.json）から実況生成だけを行う"
                             "（2026-12-10）。動画は読まない。--record-only や通常のパス1の出力"
                             "フォルダを指定し、--render-out には別の出力先を指定する。"
                             "戦況DBは書き換えない")

    args = parser.parse_args()

    if args.from_scan:
        if args.record_only:
            parser.error("--from-scan と --record-only は同時に使えません")
        if not args.render_out:
            parser.error("--from-scan には --render-out（実況素材の出力先）が必要です")
        scan_dir = Path(args.from_scan)
        if not (scan_dir / Pipeline.SCAN_CACHE_NAME).exists():
            parser.error(f"{scan_dir / Pipeline.SCAN_CACHE_NAME} がありません"
                         "（--record-only か通常のパス1でスキャンし直してください）")
        if scan_dir.resolve() == Path(args.render_out).resolve():
            # 出力先は起動時に前回の素材を消すので、スキャン結果まで消えてしまう
            parser.error("--render-out には --from-scan と別のフォルダを指定してください")
        try:
            scan_info = json.loads((scan_dir / "render_info.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            scan_info = {}
        args.input = scan_info.get("video") or args.input or str(scan_dir / "video.mp4")
        if scan_info.get("sample_fps"):
            args.video_fps = scan_info["sample_fps"]

    if args.record_only:
        if not args.input:
            parser.error("--record-only には --input（動画ファイル）が必要です")
        if not args.render_out:
            args.render_out = str(Path("renders/_record_only") / Path(args.input).stem)

    if args.debug_prompts:
        logging.getLogger("src.commentary.phi3_client").setLevel(logging.DEBUG)
        log.info("--debug-prompts: Phi-3プロンプト全文のログ出力を有効化しました")

    pipeline = Pipeline(
        camera_index=args.camera,
        model_path=args.model,
        ball_model_path=args.ball_model,
        end_model_path=args.end_model,
        interval=args.interval,
        speaker=args.speaker,
        gpu=not args.cpu,
        conf=args.conf,
        ec2_url=args.ec2_url,
        audio_device=args.audio_device,
        video_path=args.input,
        video_sample_fps=args.video_fps,
        render_out=args.render_out,
        game_mode=args.game_mode,
        persona=args.persona,
        tts_engine=args.tts,
        sbv2_url=args.sbv2_url,
        record_only=args.record_only,
        from_scan=bool(args.from_scan),
    )
    if args.from_scan:
        pipeline.run_from_scan(args.from_scan)
    else:
        pipeline.run()


if __name__ == "__main__":
    main()
