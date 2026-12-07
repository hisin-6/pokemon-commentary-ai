"""パス1.2: 音声合成（ADR-011）。

`--tts gsv` のパス1は実況文とタイミングだけを manifest.jsonl に書き、音声を合成しない
（``tts_pending: true``）。このスクリプトが、パイプラインの終了後（VRAMが空いた状態）に
まとめて合成し、WAV と duration を埋める。

話す速さはイベントごとに変える（`src/output/speech_tempo.py`）:
  1. イベントの種類と実況文の言葉から速さを決める（普段1.25・盛り上がり1.45・ピンチ1.05 など）
  2. 次の実況までに言い終わらなければ、上限1.45まで速くして合成し直す（パス2での破棄を減らす）

実行（Windows PowerShell・GPT-SoVITSサーバーを先に起動しておく）:
  venv\\Scripts\\python.exe scripts\\synthesize_tts.py renders\\<動画名>
  venv\\Scripts\\python.exe scripts\\synthesize_tts.py renders\\<動画名> --dry-run   # 速さの予定だけ表示
  venv\\Scripts\\python.exe scripts\\synthesize_tts.py renders\\<動画名> --force     # 合成済みも作り直す

途中で止まっても、合成できたものから manifest.jsonl に書き戻しているので、
もう一度実行すれば残りだけ合成する。
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.output.speech_tempo import fit_tempo, tempo_for  # noqa: E402

logger = logging.getLogger(__name__)

# 次の実況との間に最低限空ける秒数（パス2の既定の実況間隔に近い値）
_DEFAULT_MARGIN_SEC = 0.3


def read_manifest_rows(path: Path) -> list[dict]:
    """manifest.jsonl をファイルの行順のまま読む（並べ替えない＝書き戻しで順序を変えない）。"""
    rows = []
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_manifest_rows(path: Path, rows: list[dict]) -> None:
    """manifest.jsonl を一時ファイル経由で書き戻す（途中で落ちても壊れないように）。"""
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def available_seconds(rows: list[dict], margin: float = _DEFAULT_MARGIN_SEC) -> dict[int, float | None]:
    """各実況（seq）が次の実況までに使える秒数。最後の実況は制限なし（None）。"""
    ordered = sorted(rows, key=lambda r: r["event_time"])
    result: dict[int, float | None] = {}
    for i, row in enumerate(ordered):
        if i + 1 < len(ordered):
            result[row["seq"]] = max(0.0, ordered[i + 1]["event_time"] - row["event_time"] - margin)
        else:
            result[row["seq"]] = None
    return result


def wav_duration(wav_bytes: bytes) -> float:
    from src.output.render_sink import RenderSink

    return RenderSink.wav_duration(wav_bytes)


def synthesize_row(client, row: dict, available: float | None) -> tuple[bytes, float, float]:
    """1件を合成する。収まらなければ速くして合成し直す。

    Returns:
        (WAVバイト列, 音声の長さ, 使った速さ)
    """
    speed = tempo_for(row.get("event_type"), row["commentary"])
    wav = client.generate_wav(row["commentary"], speed=speed)
    duration = wav_duration(wav)
    fitted = fit_tempo(speed, duration, available)
    if fitted > speed:
        logger.info("  → 次の実況まで %.1f秒に %.1f秒は収まらない: 速さ %.2f → %.2f で合成し直す",
                    available, duration, speed, fitted)
        wav = client.generate_wav(row["commentary"], speed=fitted)
        duration = wav_duration(wav)
        speed = fitted
    return wav, duration, speed


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="パス1.2: 音声合成（ADR-011）")
    parser.add_argument("render_dir", help="パス1の素材ディレクトリ（renders/<動画名>）")
    parser.add_argument("--gsv-url", default=None, help="GPT-SoVITSサーバーのURL（既定 http://localhost:5200）")
    parser.add_argument("--force", action="store_true", help="合成済みの実況も作り直す")
    parser.add_argument("--dry-run", action="store_true", help="速さの予定を表示するだけ（サーバー不要）")
    parser.add_argument("--margin", type=float, default=_DEFAULT_MARGIN_SEC,
                        help=f"次の実況との間に空ける最低秒数（既定{_DEFAULT_MARGIN_SEC}）")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    render_dir = Path(args.render_dir)
    manifest_path = render_dir / "manifest.jsonl"
    if not manifest_path.exists():
        logger.error("manifest.jsonl が見つかりません: %s", render_dir)
        return 1
    info_path = render_dir / "render_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}

    from src.output.tts_factory import create_tts_client, engine_from_render_info, is_deferred_engine

    engine = engine_from_render_info(info)
    if not is_deferred_engine(engine):
        logger.error("このパスは --tts gsv で作った素材専用です（render_info.json の tts_engine=%s）。"
                     "%s はパス1で合成済みです", engine, engine)
        return 1

    rows = read_manifest_rows(manifest_path)
    targets = [r for r in rows if args.force or r.get("tts_pending")]
    if not targets:
        logger.info("合成待ちの実況はありません（作り直すなら --force）")
        return 0
    avail = available_seconds(rows, margin=args.margin)

    if args.dry_run:
        for row in sorted(targets, key=lambda r: r["event_time"]):
            a = avail[row["seq"]]
            logger.info("#%d %s t=%.1fs 速さ%.2f 使える時間=%s %s", row["seq"], row["event_type"],
                        row["event_time"], tempo_for(row.get("event_type"), row["commentary"]),
                        "制限なし" if a is None else f"{a:.1f}秒", row["commentary"][:30])
        return 0

    kwargs = {"gsv_url": args.gsv_url} if args.gsv_url else {}
    try:
        client = create_tts_client(engine, **kwargs)
    except RuntimeError as e:
        logger.error("%s", e)
        return 1

    wav_dir = render_dir / "wav"
    wav_dir.mkdir(exist_ok=True)
    sped_up = overflow = 0
    for i, row in enumerate(sorted(targets, key=lambda r: r["event_time"]), 1):
        a = avail[row["seq"]]
        base_speed = tempo_for(row.get("event_type"), row["commentary"])
        wav, duration, speed = synthesize_row(client, row, a)
        (render_dir / row["wav"]).write_bytes(wav)
        row["duration"] = round(duration, 3)
        row["tts_speed"] = speed
        row.pop("tts_pending", None)
        write_manifest_rows(manifest_path, rows)  # 1件ごとに書き戻す（途中で止まっても再開できる）
        if speed > base_speed:
            sped_up += 1
        if a is not None and duration > a:
            overflow += 1
        logger.info("[合成] %d/%d #%d %s t=%.1fs 速さ%.2f (%.1f秒) %s", i, len(targets), row["seq"],
                    row["event_type"], row["event_time"], speed, duration, row["commentary"][:30])

    logger.info("パス1.2 完了: %d件を合成（収まらず速くした %d件・それでも次の実況にかかる %d件）",
                len(targets), sped_up, overflow)
    logger.info("次はパス1.5（generate_gap_commentary.py）へ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
