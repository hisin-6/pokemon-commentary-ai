"""選出前チームプレビュー（自分・相手それぞれ6匹の種族名）を手入力してファイル保存するGUI。

背景: `docs`/メモリ参照。「対戦準備中」画面は両陣営6匹の構築をスプライトで表示するが
テキスト名が無く、既存のOCR+PokeClassifierパイプラインでは自動取得できない
（2026-08-24フレーム確認で判明）。スプライト認識の新規実装はコストが高いと判断し、
ユーザーが画面を目視してこのGUIから手入力する運用にした。保存されたJSONは
パス1（`src/pipeline.py`）が`--render-out`の直下から自動で読み込み、実況プロンプトに
「自分の構築（選出前・種族のみ）」「相手の構築（選出前・種族のみ）」として注入する。

追加インストール不要（tkinterはPython標準ライブラリ）。

使い方:
    venv\\Scripts\\python.exe scripts\\team_preview_gui.py
    venv\\Scripts\\python.exe scripts\\team_preview_gui.py --render-dir renders\\2026-08-24_20-00-00

画面の使い方:
  - 保存先フォルダ: パス1で使う`--render-out`と同じフォルダを指定する（「参照」で
    フォルダ選択、または直接入力）。まだ存在しなくてもよい（保存時に自動作成）
  - 自分の構築: 6匹分のコンボボックス。入力するとチャンピオンズ収録ポケモンの中から
    前方一致・部分一致で候補を絞り込む。同じ構築を繰り返し使う場合は「プリセット」欄で
    名前を付けて保存し、次回以降はドロップダウンから選んで「プリセットを読込」で一括反映できる
  - 相手の構築: 6匹分のコンボボックス。試合ごとに「対戦準備中」画面を見ながら入力する
  - 「保存」ボタンで`<保存先フォルダ>/team_preview.json`に書き込む。空欄のまま保存すると
    そのポケモンは構築リストから除外される（6匹揃っていなくても保存できる・見切れて
    確認できなかった場合等を許容）
  - 2026-12-10: `--record-only` 等でスキャン済みの試合（renders/_record_only/<動画名>）に保存すると、
    戦況DB（matches）の選出前の6匹にもその場で反映する（スキャンし直し不要）。保存先に
    team_preview.json が既にあれば、開いたとき・フォルダを選んだときに読み込む。
    構築名・レギュレーションは試合ランチャー（match_launcher_gui.py）で入力する。
    2026-12-10〜: プリセットを読み込んで「保存」すると（自分の6匹がプリセットと同じなら）
    プリセット名がその試合の構築名になる（ランチャーで別の名前を付けてあれば変えない）
  - 2026-12-10: 自分の6匹それぞれにすがた・持ち物・特性・メガ後特性・技4つの欄。
    すがたはすがた違いがあるポケモン（バクフーン→ヒスイ 等）のときだけ選べる（空欄＝基本の
    すがた。ポケモン名は基本の名前のまま）。相手の6匹にもすがたの欄がある（相手のヒスイバクフーン等）。特性と技はそのポケモン（すがた）が持てる特性・
    覚える技を候補に出す。持ち物にそのポケモンのメガストーンを
    入れるとメガ後特性が自動で入る（X/Y/Z はストーンで決まる・手で直すこともできる）。
    型はプリセットの「名前を付けて保存」で構築ごとに保存され、試合ランチャーで構築名を
    付けた試合の戦況DB（match_team_sets）に写る。「保存」でその試合の選出入力にも保存する
    （その試合だけ型を変えたとき用・プリセットより優先）
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.pokedb.canonical_names import canonicalize_set  # noqa: E402
from src.pokedb.forms import forms_for_species, pokemon_options  # noqa: E402
from src.pokedb.mega_forms import find_mega_form, get_mega_by_stone  # noqa: E402
from src.pokedb.mega_stone_data import MEGA_STONES  # noqa: E402
from src.pokedb.team_preview import (  # noqa: E402
    apply_team_preview_to_db,
    link_build_name,
    load_own_team_presets,
    load_own_team_sets,
    load_team_preview,
    save_own_team_preset,
    save_team_preview,
)

_DEFAULT_POKEDB_PATH = Path("data/pokedb.sqlite")


def load_champions_roster(db_path: Path = _DEFAULT_POKEDB_PATH) -> list[str]:
    """champions_pokemonに登録済みのポケモン日本語名を五十音順で返す。
    DBが無い/テーブルが無い場合は空リスト（GUI自体は自由入力可能なので動作は継続する）。
    """
    if not db_path.exists():
        return []
    try:
        conn = sqlite3.connect(str(db_path))
        rows = conn.execute(
            "SELECT p.name_ja FROM pokemon p "
            "INNER JOIN champions_pokemon c ON c.pokemon_id = p.id "
            "ORDER BY p.name_ja"
        ).fetchall()
        conn.close()
        return [r[0] for r in rows]
    except sqlite3.OperationalError:
        return []


def load_item_names(db_path: Path = _DEFAULT_POKEDB_PATH) -> list[str]:
    """持ち物の候補（図鑑DBの持ち物＋メガストーン表）。DBが無ければメガストーンだけ。"""
    names = set(MEGA_STONES)
    if db_path.exists():
        try:
            conn = sqlite3.connect(str(db_path))
            names.update(r[0] for r in conn.execute("SELECT name_ja FROM items") if r[0])
            conn.close()
        except sqlite3.OperationalError:
            pass
    return sorted(names)


def _same_sets(a: list[dict], b: list[dict]) -> bool:
    """型の中身（ポケモンごと）が同じか。空の型は無いものとして比べる。"""
    from src.pokedb.team_preview import normalize_set, set_has_content

    def _key(sets):
        out = {}
        for e in (normalize_set(x) for x in sets):
            if e["pokemon"] and set_has_content(e):
                out[e["pokemon"]] = e
        return out
    return _key(a) == _key(b)


class _PokemonCombobox(ttk.Combobox):
    """入力に応じて候補を部分一致で絞り込むコンボボックス。"""

    def __init__(self, master, roster: list[str], **kwargs):
        super().__init__(master, **kwargs)
        self._roster = roster
        self["values"] = roster
        self.bind("<KeyRelease>", self._on_key_release)

    def set_roster(self, roster: list[str]) -> None:
        self._roster = roster
        self["values"] = roster

    def _on_key_release(self, event) -> None:
        if event.keysym in ("Up", "Down", "Left", "Right", "Return", "Tab"):
            return
        text = self.get()
        if not text:
            self["values"] = self._roster
            return
        self["values"] = [n for n in self._roster if text in n]


class TeamPreviewApp:
    def __init__(self, root: tk.Tk, render_dir: str = ""):
        self.root = root
        root.title("選出前チームプレビュー入力")

        self._roster = load_champions_roster()
        if not self._roster:
            messagebox.showwarning(
                "PokeDB未検出",
                f"{_DEFAULT_POKEDB_PATH} が見つからないため候補の絞り込みは効きません"
                "（自由入力は可能）。scripts/build_pokedb.py の実行を確認してください。",
            )

        # ── 保存先フォルダ ──────────────────────────────────────────
        top = ttk.Frame(root, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="保存先フォルダ（renders/<動画名> か renders/_record_only/<動画名>）:").pack(side="left")
        self.render_dir_var = tk.StringVar(value=render_dir)
        ttk.Entry(top, textvariable=self.render_dir_var, width=50).pack(
            side="left", padx=4, fill="x", expand=True)
        ttk.Button(top, text="参照", command=self._browse_render_dir).pack(side="left")

        # ── 自分/相手の構築 ─────────────────────────────────────────
        body = ttk.Frame(root, padding=8)
        body.pack(fill="both", expand=True)

        self._items = load_item_names()
        own_frame = ttk.LabelFrame(body, text="自分の構築（6匹・持ち物/特性/技は空欄でもOK）", padding=8)
        own_frame.grid(row=0, column=0, padx=8, sticky="nw")
        self.own_vars, self.own_set_rows = self._build_own_table(own_frame)

        preset_row = ttk.Frame(own_frame)
        preset_row.grid(row=7, column=0, columnspan=9, pady=(8, 0), sticky="w")
        self.preset_var = tk.StringVar()
        self.preset_combo = ttk.Combobox(
            preset_row, textvariable=self.preset_var, width=20,
            values=list(load_own_team_presets().keys()))
        self.preset_combo.pack(side="left", padx=(0, 4))
        ttk.Button(preset_row, text="読込", command=self._load_preset).pack(side="left")
        ttk.Button(preset_row, text="名前を付けて保存", command=self._save_preset).pack(
            side="left", padx=(4, 0))

        opp_frame = ttk.LabelFrame(body, text="相手の構築（6匹）", padding=8)
        opp_frame.grid(row=1, column=0, padx=8, pady=(8, 0), sticky="nw")
        self.opponent_vars, self.opponent_form_vars = self._build_team_column(opp_frame)

        # ── 保存・ステータス ────────────────────────────────────────
        bottom = ttk.Frame(root, padding=8)
        bottom.pack(fill="x")
        ttk.Button(bottom, text="保存", command=self._save).pack(side="left")
        self.status_var = tk.StringVar(value="")
        ttk.Label(bottom, textvariable=self.status_var).pack(side="left", padx=8)

        if render_dir:
            self._load_existing()

    _SET_HEADERS = ("ポケモン", "すがた", "持ち物", "特性", "メガ後特性", "技1", "技2", "技3", "技4")

    def _build_own_table(self, parent: ttk.LabelFrame) -> tuple[list[tk.StringVar], list[dict]]:
        """自分の6匹＋型の入力欄。Returns: (ポケモン名の変数, 型の行[{item,ability,mega,moves,...}])"""
        for col, text in enumerate(self._SET_HEADERS):
            ttk.Label(parent, text=text).grid(row=0, column=col, padx=2, sticky="w")
        name_vars: list[tk.StringVar] = []
        rows: list[dict] = []
        for i in range(6):
            r = i + 1
            name_var = tk.StringVar()
            _PokemonCombobox(parent, self._roster, textvariable=name_var, width=14).grid(
                row=r, column=0, pady=2, padx=2, sticky="w")
            row = {"form": tk.StringVar(), "item": tk.StringVar(), "ability": tk.StringVar(),
                   "mega": tk.StringVar(), "moves": [tk.StringVar() for _ in range(4)], "mega_auto": ""}
            # すがた: すがた違いがあるポケモンのときだけ選べる（空欄＝基本のすがた）
            row["form_box"] = ttk.Combobox(parent, textvariable=row["form"], width=10,
                                           values=[], state="disabled")
            row["form_box"].grid(row=r, column=1, padx=2, sticky="w")
            _PokemonCombobox(parent, self._items, textvariable=row["item"], width=14).grid(
                row=r, column=2, padx=2, sticky="w")
            row["ability_box"] = _PokemonCombobox(parent, [], textvariable=row["ability"], width=12)
            row["ability_box"].grid(row=r, column=3, padx=2, sticky="w")
            ttk.Entry(parent, textvariable=row["mega"], width=12).grid(row=r, column=4, padx=2, sticky="w")
            row["move_boxes"] = []
            for j, mv in enumerate(row["moves"]):
                box = _PokemonCombobox(parent, [], textvariable=mv, width=12)
                box.grid(row=r, column=5 + j, padx=2, sticky="w")
                row["move_boxes"].append(box)
            name_var.trace_add("write", lambda *_a, n=name_var, rw=row: self._on_pokemon_changed(n, rw))
            row["form"].trace_add("write", lambda *_a, n=name_var, rw=row: self._update_options(n, rw))
            row["item"].trace_add("write", lambda *_a, n=name_var, rw=row: self._on_item_changed(n, rw))
            name_vars.append(name_var)
            rows.append(row)
        return name_vars, rows

    def _on_pokemon_changed(self, name_var: tk.StringVar, row: dict) -> None:
        """ポケモンが決まったら、すがたの選択肢と特性・技の候補をそのポケモンのものにする。"""
        forms = forms_for_species(name_var.get().strip())
        row["form_box"]["values"] = [""] + forms if forms else []
        row["form_box"]["state"] = "readonly" if forms else "disabled"
        if row["form"].get() and row["form"].get() not in forms:
            row["form"].set("")  # ほかのポケモンのすがたは消す（_update_options も呼ばれる）
        else:
            self._update_options(name_var, row)
        self._on_item_changed(name_var, row)

    def _update_options(self, name_var: tk.StringVar, row: dict) -> None:
        """特性・技の候補を、そのポケモン（すがた）が持てる特性・覚える技にする。"""
        abilities, moves = pokemon_options(name_var.get().strip(), row["form"].get().strip())
        row["ability_box"].set_roster(abilities)
        for box in row["move_boxes"]:
            box.set_roster(moves)

    def _on_item_changed(self, name_var: tk.StringVar, row: dict) -> None:
        """持ち物がそのポケモンのメガストーンなら、メガ後特性を自動で入れる。
        自動で入れた値は、ストーンを外したら消す（手で入れた値は残す）。"""
        pokemon = name_var.get().strip()
        item = row["item"].get().strip()
        stone = get_mega_by_stone(item) if item else None
        form = find_mega_form(pokemon, stone=item) if (stone and pokemon) else None
        current = row["mega"].get().strip()
        if form and form["stone"] == stone["stone"]:
            if not current or current == row["mega_auto"]:
                row["mega"].set(form["ability"] or "")
                row["mega_auto"] = form["ability"] or ""
        else:
            if current and current == row["mega_auto"]:
                row["mega"].set("")
            row["mega_auto"] = ""
            if stone and pokemon and stone["base"] != pokemon:
                self.status_var.set(f"⚠️ {item} は {stone['base']} のメガストーンです（{pokemon} はメガシンカできません）")

    def _own_sets(self) -> list[dict]:
        return [{"pokemon": n.get().strip(), "form": r["form"].get().strip(), "item": r["item"].get().strip(),
                 "ability": r["ability"].get().strip(), "mega_ability": r["mega"].get().strip(),
                 "moves": [m.get().strip() for m in r["moves"]]}
                for n, r in zip(self.own_vars, self.own_set_rows)]

    def _checked_own_sets(self) -> list[dict]:
        """保存する前に、持ち物・特性・技を図鑑DBの書き方にそろえて入力欄にも反映する
        （きあいのたすき→きあいのタスキ 等・2026-12-10）。図鑑DBに無い名前・そのポケモンが
        持てない特性・覚えない技があれば警告する（保存はする）。"""
        sets: list[dict] = []
        problems: list[str] = []
        for entry, row in zip(self._own_sets(), self.own_set_rows):
            if not entry["pokemon"]:
                sets.append(entry)
                continue
            fixed, unknown = canonicalize_set(entry)
            row["item"].set(fixed["item"])
            row["ability"].set(fixed["ability"])
            if fixed["mega_ability"] != entry["mega_ability"]:
                row["mega"].set(fixed["mega_ability"])
                row["mega_auto"] = fixed["mega_ability"] if row["mega_auto"] else ""
            for var, mv in zip(row["moves"], fixed["moves"]):
                var.set(mv)
            abilities, moves = pokemon_options(entry["pokemon"], entry["form"])
            label = entry["pokemon"] + (f"({entry['form']})" if entry["form"] else "")
            problems += [f"{label}: {u} が図鑑DBに無い" for u in unknown]
            if fixed["ability"] and abilities and fixed["ability"] not in abilities:
                problems.append(f"{label}: 特性「{fixed['ability']}」を持てない")
            problems += [f"{label}: 技「{m}」を覚えない" for m in fixed["moves"]
                         if m and moves and m not in moves and f"技「{m}」" not in unknown]
            sets.append(fixed)
        if problems:
            messagebox.showwarning(
                "入力の確認", "このまま保存します。次の名前を確認してください（直したらもう一度保存）:\n" + "\n".join(problems))
        return sets

    def _fill_own(self, team: list[str], sets: list[dict]) -> None:
        """自分の6匹と型を入力欄に入れる（型はポケモン名で対応させる）。"""
        by_name = {e.get("pokemon"): e for e in sets}
        for i, (name_var, row) in enumerate(zip(self.own_vars, self.own_set_rows)):
            name = team[i] if i < len(team) else ""
            row["mega_auto"] = ""
            name_var.set(name)
            e = by_name.get(name) or {}
            row["form"].set(e.get("form") or "")
            row["item"].set(e.get("item") or "")
            row["ability"].set(e.get("ability") or "")
            row["mega"].set(e.get("mega_ability") or "")
            row["mega_auto"] = e.get("mega_ability") or ""
            moves = list(e.get("moves") or [])
            for j, mv in enumerate(row["moves"]):
                mv.set(moves[j] if j < len(moves) else "")

    def _build_team_column(self, parent: ttk.LabelFrame) -> tuple[list[tk.StringVar], list[tk.StringVar]]:
        """相手の6匹＋すがた（2026-12-10。相手は持ち物・技が分からないのですがただけ）。"""
        ttk.Label(parent, text="ポケモン").grid(row=0, column=0, padx=2, sticky="w")
        ttk.Label(parent, text="すがた").grid(row=0, column=1, padx=2, sticky="w")
        vars_: list[tk.StringVar] = []
        form_vars: list[tk.StringVar] = []
        for i in range(6):
            var = tk.StringVar()
            form_var = tk.StringVar()
            combo = _PokemonCombobox(parent, self._roster, textvariable=var, width=18)
            combo.grid(row=i + 1, column=0, pady=2, padx=2, sticky="w")
            form_box = ttk.Combobox(parent, textvariable=form_var, width=10, values=[], state="disabled")
            form_box.grid(row=i + 1, column=1, padx=2, sticky="w")
            var.trace_add("write", lambda *_a, v=var, fv=form_var, fb=form_box: self._update_form_choices(v, fv, fb))
            vars_.append(var)
            form_vars.append(form_var)
        return vars_, form_vars

    @staticmethod
    def _update_form_choices(name_var: tk.StringVar, form_var: tk.StringVar, form_box: ttk.Combobox) -> None:
        """すがた違いがあるポケモンのときだけすがたを選べるようにする。"""
        forms = forms_for_species(name_var.get().strip())
        form_box["values"] = [""] + forms if forms else []
        form_box["state"] = "readonly" if forms else "disabled"
        if form_var.get() and form_var.get() not in forms:
            form_var.set("")

    def _opponent_sets(self) -> list[dict]:
        return [{"pokemon": v.get().strip(), "form": f.get().strip()}
                for v, f in zip(self.opponent_vars, self.opponent_form_vars)]

    def _browse_render_dir(self) -> None:
        path = filedialog.askdirectory(title="保存先フォルダを選択（新規フォルダ名も入力可）")
        if path:
            self.render_dir_var.set(path)
            self._load_existing()

    def _load_existing(self) -> None:
        """保存先に team_preview.json があれば入力欄に読み込む（後から直すとき用）。"""
        render_dir = self.render_dir_var.get().strip()
        preview = load_team_preview(render_dir) if render_dir else None
        if not preview:
            return
        self._fill_own(preview["own_team"], preview.get("own_sets") or [])
        team = preview["opponent_team"]
        forms = {e["pokemon"]: e["form"] for e in preview.get("opponent_sets") or []}
        for i, (var, form_var) in enumerate(zip(self.opponent_vars, self.opponent_form_vars)):
            var.set(team[i] if i < len(team) else "")
            form_var.set(forms.get(var.get(), ""))
        self.status_var.set("保存済みの内容を読み込みました")

    def _load_preset(self) -> None:
        presets = load_own_team_presets()
        name = self.preset_var.get()
        team = presets.get(name)
        if not team:
            messagebox.showinfo("プリセット", "プリセットが選択されていません")
            return
        self._fill_own(team, load_own_team_sets(name))

    def _save_preset(self) -> None:
        name = simpledialog.askstring("プリセット保存", "プリセット名を入力してください")
        if not name:
            return
        team = [v.get() for v in self.own_vars]
        save_own_team_preset(name, team, sets=self._checked_own_sets())
        self.preset_combo["values"] = list(load_own_team_presets().keys())
        self.preset_var.set(name)
        self.status_var.set(f"プリセット「{name}」を保存しました")

    def _save(self) -> None:
        render_dir = self.render_dir_var.get().strip()
        if not render_dir:
            messagebox.showerror("エラー", "保存先フォルダを指定してください")
            return
        own = [v.get().strip() for v in self.own_vars]
        opponent = [v.get().strip() for v in self.opponent_vars]
        # 型がプリセットと同じなら試合側には書かない（後でプリセットを直したとき、
        # 構築名からプリセットの新しい型が写るようにするため）
        own_sets = self._checked_own_sets()
        preset_name = self.preset_var.get().strip()
        if preset_name and _same_sets(own_sets, load_own_team_sets(preset_name)):
            own_sets = []
        path = save_team_preview(render_dir, own, opponent, own_sets=own_sets,
                                 opponent_sets=self._opponent_sets())
        build_note = self._link_build_name(render_dir, preset_name, own)
        match_id = apply_team_preview_to_db(render_dir)
        db_note = f"（戦況DBにも反映: {match_id}）" if match_id else ""
        self.status_var.set(f"保存しました: {path}{build_note}{db_note}")

    def _link_build_name(self, render_dir: str, preset_name: str, own: list[str]) -> str:
        """読み込んだプリセットの名前をその試合の構築名にする（2026-12-10）。自分の6匹が
        プリセットと同じときだけ（違う構築を入力したのに付けてしまわないよう）。"""
        team = load_own_team_presets().get(preset_name) if preset_name else None
        if not team or {n for n in own if n} != set(team):
            return ""
        name, written = link_build_name(render_dir, preset_name)
        if written:
            return f"・構築名「{name}」"
        if name != preset_name:
            return f"・⚠️構築名は「{name}」のまま（ランチャーで変更できます）"
        return ""


def main() -> int:
    parser = argparse.ArgumentParser(description="選出前チームプレビュー入力GUI")
    parser.add_argument("--render-dir", default="",
                        help="保存先フォルダの初期値（renders/<動画名>）。省略可・後から入力欄で変更可")
    args = parser.parse_args()

    root = tk.Tk()
    TeamPreviewApp(root, render_dir=args.render_dir)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
