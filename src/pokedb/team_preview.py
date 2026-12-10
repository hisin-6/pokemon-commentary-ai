"""選出前チームプレビュー（自分・相手それぞれ6匹の種族名のみ）の保存・読み込み。

背景（2026-08-24）: 「対戦準備中」画面には両陣営6匹の構築がスプライト（画像）で
表示されるが、テキスト名は一切無いためOCR+PokeClassifierの既存パイプラインでは
自動取得できない（実機2026-08-23_22-15-43のフレーム確認で判明）。スプライト認識の
新規実装はコスト（時間）がかかるとユーザー判断のため、ユーザーが画面を目視して
GUI（`scripts/team_preview_gui.py`）から手入力→ファイル保存→パス1が読み込んで
LLMプロンプトに注入する、という人力入力の運用にした。

持ち物・特性・技構成はこの画面には表示されない（本家VGCの選出画面と同様）ため
不明。種族名のみを扱う。

2026-12-10: 戦況DB（matches）の選出前の6匹への反映を追加。自分の6匹が空でも、
ランチャーで入力した構築名（match_info.json）がプリセットにあればそこから補う。

2026-12-10: 自分の構築の型（すがた・持ち物・特性・メガシンカ後の特性・技4つ）を追加。
プリセット（own_team_presets.json の "sets"）と選出入力（team_preview.json の "own_sets"）に
持たせ、戦況DBの match_team_sets に1匹1行で写す。選出入力に型があればそちらを優先する
（その試合だけ型を変えた場合）。メガシンカ後の特性はメガストーンから自動で決める。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

TEAM_PREVIEW_FILENAME = "team_preview.json"

# 自分の構築プリセット（同じ構築を複数戦で使い回すことが多いため、GUIで名前を
# 付けて保存・再利用できるようにする）。ユーザー固有データのため.gitignore対象。
OWN_TEAM_PRESETS_PATH = Path("data/own_team_presets.json")


SET_KEYS = ("pokemon", "form", "item", "ability", "mega_ability", "moves")


def normalize_set(entry: dict | None, pokemon: str | None = None) -> dict:
    """型の1匹分を {"pokemon", "form", "item", "ability", "mega_ability", "moves"} にそろえる。
    form はすがた（ヒスイ 等・基本のすがたなら空）。ポケモン名は基本の名前のまま
    （バトル中のメッセージが基本の名前で出るため）。
    メガシンカ後の特性が空で、持ち物がそのポケモンのメガストーンなら自動で入れる。"""
    from src.pokedb.mega_forms import find_mega_form
    entry = entry or {}
    out = {
        "pokemon": str(pokemon or entry.get("pokemon") or "").strip(),
        "form": str(entry.get("form") or "").strip(),
        "item": str(entry.get("item") or "").strip(),
        "ability": str(entry.get("ability") or "").strip(),
        "mega_ability": str(entry.get("mega_ability") or "").strip(),
        "moves": [str(m).strip() for m in (entry.get("moves") or []) if m and str(m).strip()][:4],
    }
    if not out["mega_ability"] and out["item"] and out["pokemon"]:
        form = find_mega_form(out["pokemon"], stone=out["item"])
        if form and form.get("stone") and _same_stone(form["stone"], out["item"]):
            out["mega_ability"] = form["ability"] or ""
    return out


def _same_stone(a: str, b: str) -> bool:
    import unicodedata
    return unicodedata.normalize("NFKC", a) == unicodedata.normalize("NFKC", b)


def set_has_content(entry: dict) -> bool:
    """ポケモン名以外に何か入っているか（空の型を書かないため）。"""
    return any(entry.get(k) for k in ("form", "item", "ability", "mega_ability", "moves"))


def save_team_preview(render_dir: Path | str, own_team: list[str],
                       opponent_team: list[str], own_sets: list[dict] | None = None,
                       opponent_sets: list[dict] | None = None) -> Path:
    """render_dir配下にteam_preview.jsonを書き込む（render_dirが無ければ作成）。
    own_sets（自分の型）・opponent_sets（相手のすがた・相手は持ち物・技が分からないので
    すがただけ使う）は2026-12-10追加。中身のある分だけ書く。

    戻り値: 書き込んだファイルのパス。
    """
    render_dir = Path(render_dir)
    render_dir.mkdir(parents=True, exist_ok=True)
    path = render_dir / TEAM_PREVIEW_FILENAME
    data = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "own_team": [n for n in own_team if n],
        "opponent_team": [n for n in opponent_team if n],
    }
    sets = [normalize_set(e) for e in (own_sets or [])]
    sets = [e for e in sets if e["pokemon"] and set_has_content(e)]
    if sets:
        data["own_sets"] = sets
    opp = [{"pokemon": e["pokemon"], "form": e["form"]}
           for e in (normalize_set(x) for x in (opponent_sets or [])) if e["pokemon"] and e["form"]]
    if opp:
        data["opponent_sets"] = opp
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_team_preview(render_dir: Path | str) -> dict | None:
    """render_dir配下のteam_preview.jsonを読み込む。無ければNone。"""
    path = Path(render_dir) / TEAM_PREVIEW_FILENAME
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(data, dict):
        return None
    return {
        "own_team": list(data.get("own_team") or []),
        "opponent_team": list(data.get("opponent_team") or []),
        "own_sets": [normalize_set(e) for e in (data.get("own_sets") or []) if isinstance(e, dict)],
        "opponent_sets": [normalize_set(e) for e in (data.get("opponent_sets") or []) if isinstance(e, dict)],
    }


def _with_forms(team: list[str], sets: list[dict] | None) -> list[str]:
    """すがたを登録したポケモンは「バクフーン(ヒスイ)」の形にする（2026-12-10）。"""
    forms = {e.get("pokemon"): e.get("form") for e in sets or [] if e.get("form")}
    return [f"{n}({forms[n]})" if n in forms else n for n in team]


def format_team_preview_hint(data: dict) -> str:
    """team_preview辞書からプロンプト注入用の1行ヒントを組み立てる。
    どちらも空なら空文字を返す（呼び出し側で注入をスキップする判定に使う）。
    """
    own = _with_forms(data.get("own_team") or [], data.get("own_sets"))
    opponent = _with_forms(data.get("opponent_team") or [], data.get("opponent_sets"))
    parts = []
    if own:
        parts.append(f"自分の構築（選出前・種族のみ）: {' / '.join(own)}")
    if opponent:
        parts.append(f"相手の構築（選出前・種族のみ）: {' / '.join(opponent)}")
    return " ／ ".join(parts)


def load_own_team_presets(path: Path | str = OWN_TEAM_PRESETS_PATH) -> dict[str, list[str]]:
    """保存済みの自分の構築プリセット一覧を返す（{プリセット名: [種族名x6]}）。
    ファイルが無ければ空辞書。"""
    path = Path(path)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    presets = data.get("presets") if isinstance(data, dict) else None
    if not isinstance(presets, dict):
        return {}
    return {str(name): list(team) for name, team in presets.items()}


def _read_presets_file(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def load_own_team_sets(name: str, path: Path | str = OWN_TEAM_PRESETS_PATH) -> list[dict]:
    """構築プリセットの型を、プリセットの6匹の順に返す（2026-12-10）。
    型が登録されていないポケモンも、ポケモン名だけの空の型で返す。プリセットが無ければ空。"""
    path = Path(path)
    team = load_own_team_presets(path).get(name)
    if not team:
        return []
    sets = _read_presets_file(path).get("sets")
    build_sets = sets.get(name) if isinstance(sets, dict) else None
    build_sets = build_sets if isinstance(build_sets, dict) else {}
    return [normalize_set(build_sets.get(p) if isinstance(build_sets.get(p), dict) else None, pokemon=p)
            for p in team]


def save_own_team_preset(name: str, team: list[str], sets: list[dict] | None = None,
                          path: Path | str = OWN_TEAM_PRESETS_PATH) -> None:
    """自分の構築プリセットを1件追加・上書き保存する。sets（型・2026-12-10）を渡すと
    その構築の型も置き換える。ほかの構築の型はそのまま残す。"""
    path = Path(path)
    data = _read_presets_file(path)
    presets = load_own_team_presets(path)
    presets[name] = [n for n in team if n]
    all_sets = data.get("sets") if isinstance(data.get("sets"), dict) else {}
    if sets is not None:
        build_sets = {}
        for e in (normalize_set(x) for x in sets):
            if e["pokemon"] and set_has_content(e):
                build_sets[e["pokemon"]] = {k: e[k] for k in SET_KEYS if k != "pokemon"}
        if build_sets:
            all_sets[name] = build_sets
        else:
            all_sets.pop(name, None)
    out: dict = {"presets": presets}
    if all_sets:
        out["sets"] = all_sets
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


def team_sets_for_match(preview: dict | None, build_name: str | None = None,
                        presets_path: Path | str = OWN_TEAM_PRESETS_PATH) -> list[dict]:
    """その試合の自分の型（中身のある分だけ）。選出入力の型を優先し、無ければ構築名の
    プリセットの型を使う。"""
    sets = [e for e in (preview or {}).get("own_sets") or [] if set_has_content(e)]
    if not sets and build_name:
        sets = [e for e in load_own_team_sets(build_name, presets_path) if set_has_content(e)]
    return sets


def opponent_sets_for_match(preview: dict | None) -> list[dict]:
    """その試合の相手のすがた（選出入力で入れた分）。"""
    return [e for e in (preview or {}).get("opponent_sets") or [] if e.get("form")]


def apply_team_sets_to_db(match_id: str, preview: dict | None, build_name: str | None,
                          db_path: Path | str | None = None,
                          presets_path: Path | str = OWN_TEAM_PRESETS_PATH) -> int | None:
    """自分の型と相手のすがたを戦況DBの match_team_sets に写し、自分側の持ち物の発動の
    使い手を埋める（2026-12-10）。
    Returns: 使い手を埋めた件数。自分の型も相手のすがたも無ければ何もせず None。"""
    from src.analytics.situation_warehouse import DEFAULT_DB_PATH, replace_team_sets
    db = Path(db_path) if db_path else DEFAULT_DB_PATH
    sets = team_sets_for_match(preview, build_name, presets_path)
    opponent = opponent_sets_for_match(preview)
    if not sets and not opponent:
        return None
    if opponent:
        replace_team_sets(match_id, "相手", opponent, db_path=db)
    return replace_team_sets(match_id, "自分", sets, db_path=db) if sets else 0


def match_info_for_db(preview: dict | None, build_name: str | None = None,
                      presets_path: Path | str = OWN_TEAM_PRESETS_PATH) -> dict:
    """選出前の6匹を戦況DB（matches）の列に変換する（2026-12-10）。

    自分の6匹が空で、構築名がプリセットにあればプリセットの6匹を使う。
    分からない項目はキーごと含めない（DBの既存値を消さないため）。
    """
    info: dict = {}
    own = list((preview or {}).get("own_team") or [])
    if not own and build_name:
        own = load_own_team_presets(presets_path).get(build_name, [])
    if own:
        info["player_preview"] = " / ".join(own)
    if (preview or {}).get("opponent_team"):
        info["opponent_preview"] = " / ".join(preview["opponent_team"])
    return info


def match_id_for_dir(render_dir: Path | str) -> str:
    """出力フォルダの試合ID（戦況DBの match_id）を返す。match_id は元動画のファイル名
    （拡張子なし）なので render_info.json の video から取る。無ければフォルダ名。"""
    render_dir = Path(render_dir)
    try:
        info = json.loads((render_dir / "render_info.json").read_text(encoding="utf-8"))
        if info.get("video"):
            return Path(str(info["video"]).replace("\\", "/")).stem
    except (OSError, ValueError):
        pass
    return render_dir.name


def link_build_name(render_dir: Path | str, build_name: str,
                    record_root: Path | str | None = None) -> tuple[str, bool]:
    """選出入力で読み込んだプリセットの名前を、その試合の構築名にする（2026-12-10）。
    試合ランチャーで付けるのと同じ match_info.json（解析用フォルダ）に書く。
    ランチャー等で別の構築名が付いていれば上書きしない。
    Returns: (その試合の構築名, 今回書いたか)
    """
    from src.analytics.match_info import RECORD_ONLY_DIR, find_match_info, save_match_info
    match_id = match_id_for_dir(render_dir)
    record_dir = Path(record_root or RECORD_ONLY_DIR) / match_id
    current = find_match_info(match_id, render_dir, record_dir).get("build_name")
    if current:
        return current, False
    save_match_info(record_dir, {"build_name": build_name})
    return build_name, True


def apply_team_preview_to_db(render_dir: Path | str, db_path: Path | str | None = None) -> str | None:
    """render_dir の team_preview.json の6匹を戦況DBの matches に反映する（2026-12-10）。
    スキャンした後に入力しても、スキャンし直さずに済むようにするため。
    Returns: 反映した match_id。team_preview.json が無い・DBにその試合が無ければ None。
    """
    from src.analytics.match_info import find_match_info
    from src.analytics.situation_warehouse import DEFAULT_DB_PATH, update_match_info
    preview = load_team_preview(render_dir)
    if preview is None:
        return None
    match_id = match_id_for_dir(render_dir)
    manual = find_match_info(match_id, render_dir)
    build_name = manual.get("build_name")
    info = match_info_for_db(preview, build_name)
    # 構築名・レギュレーション（選出入力の保存で付けた分も・2026-12-10）
    info.update({k: manual[k] for k in ("build_name", "regulation") if manual.get(k)})
    ok = update_match_info(match_id, info, db_path=Path(db_path) if db_path else DEFAULT_DB_PATH)
    if ok:
        apply_team_sets_to_db(match_id, preview, build_name, db_path=db_path)
    return match_id if ok else None
