"""録画の最後の結果画面からレートを読み、戦況DB（matches）に書く（2026-12-10）。

DB記録（--record-only・パス1）でも最後に同じ読み取りをするが、スキャン済みの試合を
スキャンし直さずにレートだけ入れたいとき用。1本数秒。

使い方（Windows）:
    venv\\Scripts\\python.exe scripts\\read_ratings.py "D:\\ゲーム録画\\2026-12-09 16-40-36.mp4" [...]
    （--cpu で GPU を使わない。スキャン中に回すときなど）
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.analytics.rating_reader import read_rating_from_video  # noqa: E402
from src.analytics.situation_warehouse import DEFAULT_DB_PATH, update_match_info  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="録画の結果画面からレートを読み、戦況DBに書く")
    parser.add_argument("videos", nargs="+", help="録画ファイル（戦況DBの match_id はファイル名）")
    parser.add_argument("--cpu", action="store_true", help="OCRにGPUを使わない")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        datefmt="%H:%M:%S")
    log = logging.getLogger("read_ratings")

    from src.capture.screen_capture import init_reader
    reader = init_reader(gpu=not args.cpu)
    failed = 0
    for video in args.videos:
        match_id = Path(video).stem
        rating = read_rating_from_video(video, reader)
        if not rating:
            failed += 1
            continue
        info = {k: v for k, v in rating.items() if v is not None}
        if update_match_info(match_id, info, db_path=Path(args.db)):
            log.info("[レート] 戦況DBに記録: %s", match_id)
        else:
            log.warning("[レート] 戦況DBにこの試合がありません（先にDB記録を回してください）: %s", match_id)
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
