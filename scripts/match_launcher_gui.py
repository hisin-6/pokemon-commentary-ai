"""試合ランチャー（2026-12-10・1段目）。録画した試合の一覧から、戦況DBへの記録・
選出とレートの入力・動画化（パス1）をボタンで実行する。

使い方（Windows）:
    venv\\Scripts\\python.exe scripts\\match_launcher_gui.py

- 一覧: 動画フォルダの動画を新しい順に表示し、試合ごとの進み具合を出す
    DB記録: 済＝戦況DBに記録済み（--from-scan で動画化できる）／済（要再スキャン）＝
            スキャン結果（scan_cache.json）が無い古い記録／済（スキャンが古い）＝
            スキャンの後に src/ のコードを直した（読み方の修正はスキャンし直さないと出ない）
    構築: 構築名 / レギュレーション（ランチャーで入力）
    レート: 試合前→試合後（増減）。録画の最後の結果画面から読み取る
    選出: 選出前の6匹（team_preview.json）を入力したか
    動画化: renders/<動画名> で済んだ工程（パス1済・フィラー済・合成済）
- DB記録: 選んだ動画（複数可）を順番に --record-only で回す（1本約20分・レートも読む）
- 構築・レギュレーション: 選んだ試合（複数可）にまとめて入力する（戦況DBにすぐ反映）
- レート読み取り: 選んだ試合の録画の最後だけを読んでレートを入れる（1本1分ほど・GPUは使わない）
- 選出入力: 選んだ試合で team_preview_gui.py を開く
- 試合の中身: 選んだ試合の戦況DBの記録（まとめ・ターンごとの行動・技の結果）を見る。一覧の行をダブルクリックでも開く
- 動画化: 選んだ試合の状態でボタンの名前と動きが変わる（2026-12-13）
    動画化（パス1）＝スキャン済み → --from-scan で実況生成する（スキャンは省略）
    動画化（スキャンから）＝スキャン結果が無い → DB記録→パス1を続けて予約する
    動画化（要再スキャン）＝スキャンがコードより古い → スキャンし直すか、そのまま作るか選ぶ
    （DB記録が失敗したら、続けて予約したパス1は動かさない）
- パス1.2（音声）（2026-12-17）: 音声エンジン gsv で作ったパス1の実況を GPT-SoVITS でまとめて合成する
    （synthesize_tts.py）。先に「GSV起動」でサーバーを立ち上げておく。一覧の「動画化」欄に
    「音声待ち（N件）」が出ている間は、フィラー作成・合成（パス2）に進めない
- SBV2起動／GSV起動: 音声合成サーバーを別ウィンドウで起動する（止めるときはそのウィンドウを閉じる）。
    gsv のパス1はサーバー不要（VRAM対策）。パス1が終わってから GSV起動 を押す
- フィラー試し／フィラー作成（パス1.5・2026-12-14）: 選んだ試合の無言区間を埋めるフィラーを作る。
    試し＝文面をログに出すだけ（fillers.jsonl も音声も作らない）／作成＝本番（音声も作る）。
    Bedrockは毎回ちがう文面になるので、試しで見た文面と本番は別物。作ったら必ずネタバレ検査
- ネタバレ検査／合成（パス2）（2026-12-14）: WSL の python3 で check_spoilers.py ／
    render_commentary_video.py --layout biim を動かす（ffmpeg と字幕フォントが WSL 前提のため wsl.exe 経由）。
    合成はネタバレ検査を先に回し、先読み疑いが出たら合成しない
- 止める: 実行中の処理を子プロセスごと止め、待ち行列も空にする
- 設定（動画フォルダ・EC2のURL・音声合成エンジン）はユーザーのホームの
  .aituber_match_launcher.json に保存する（リポジトリには置かない）

追加インストール不要（tkinter は標準ライブラリ）。WSL には tkinter が無いので Windows で起動する。
"""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

sys.path.insert(0, str(Path(__file__).resolve().parent))
import launcher_core as core  # noqa: E402

_MAX_LOG_LINES = 3000
_CREATE_NEW_PROCESS_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_CREATE_NEW_CONSOLE = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)


class MatchLauncherApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("試合ランチャー")
        root.geometry("1100x720")
        self.settings = core.load_settings()
        self.statuses: dict[str, core.MatchStatus] = {}
        # 待ち行列 (表示名, コマンド, 直前の処理が成功したときだけ動かすか)
        self.jobs: list[tuple[str, list[str], bool]] = []
        self.proc: subprocess.Popen | None = None
        self.current_job: str | None = None
        self.job_started = 0.0
        self.log_queue: queue.Queue[str] = queue.Queue()
        self.preview_procs: list[subprocess.Popen] = []

        self._build_settings_row()
        self._build_table()
        self._build_buttons()
        self._build_log()

        self.refresh()
        self._poll()
        self._check_servers()
        root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ── 画面 ────────────────────────────────────────────────────
    def _build_settings_row(self) -> None:
        row = ttk.Frame(self.root, padding=(8, 8, 8, 0))
        row.pack(fill="x")
        ttk.Label(row, text="動画フォルダ").pack(side="left")
        self.video_dir_var = tk.StringVar(value=self.settings["video_dir"])
        ttk.Entry(row, textvariable=self.video_dir_var, width=36).pack(side="left", padx=4)
        ttk.Button(row, text="参照", command=self._browse_video_dir).pack(side="left")
        ttk.Button(row, text="再読込", command=self.refresh).pack(side="left", padx=(4, 12))

        ttk.Label(row, text="EC2のURL").pack(side="left")
        self.ec2_var = tk.StringVar(value=self.settings["ec2_url"])
        ttk.Entry(row, textvariable=self.ec2_var, width=26).pack(side="left", padx=4)

        ttk.Label(row, text="音声").pack(side="left", padx=(8, 0))
        self.tts_var = tk.StringVar(value=self.settings["tts"])
        ttk.Combobox(row, textvariable=self.tts_var, values=core.TTS_ENGINES,
                     width=9, state="readonly").pack(side="left", padx=4)

        self.sbv2_var = tk.StringVar(value="SBV2: 確認中")
        ttk.Label(row, textvariable=self.sbv2_var).pack(side="left", padx=(12, 4))
        ttk.Button(row, text="SBV2起動", command=self._start_sbv2).pack(side="left")

        self.gsv_var = tk.StringVar(value="GSV: 確認中")
        ttk.Label(row, textvariable=self.gsv_var).pack(side="left", padx=(12, 4))
        ttk.Button(row, text="GSV起動", command=self._start_gsv).pack(side="left")

    def _build_table(self) -> None:
        frame = ttk.Frame(self.root, padding=8)
        frame.pack(fill="both", expand=True)
        columns = ("outcome", "record", "build", "rating", "preview", "render")
        self.tree = ttk.Treeview(frame, columns=columns, selectmode="extended", height=14)
        self.tree.heading("#0", text="動画")
        self.tree.column("#0", width=260)
        for col, label, width in (("outcome", "勝敗", 50), ("record", "DB記録", 120),
                                  ("build", "構築", 140), ("rating", "レート", 210),
                                  ("preview", "選出", 60), ("render", "動画化", 140)):
            self.tree.heading(col, text=label)
            self.tree.column(col, width=width, anchor="w")
        scroll = ttk.Scrollbar(frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="left", fill="y")
        self.tree.bind("<Double-1>", lambda _e: self._show_detail())
        self.tree.bind("<<TreeviewSelect>>", lambda _e: self._update_render_button())

    def _build_buttons(self) -> None:
        row = ttk.Frame(self.root, padding=(8, 0))
        row.pack(fill="x")
        ttk.Button(row, text="DB記録（選んだ動画）", command=self._record_selected).pack(side="left")
        ttk.Button(row, text="構築・レギュレーション", command=self._edit_build).pack(side="left", padx=(4, 0))
        ttk.Button(row, text="レート読み取り", command=self._read_ratings).pack(side="left", padx=4)
        ttk.Button(row, text="選出入力", command=self._open_preview).pack(side="left")
        ttk.Button(row, text="試合の中身", command=self._show_detail).pack(side="left", padx=(4, 0))
        ttk.Button(row, text="フォルダを開く", command=self._open_folder).pack(side="left", padx=4)
        ttk.Button(row, text="止める", command=self._stop).pack(side="right")
        self.job_var = tk.StringVar(value="待機中")
        ttk.Label(row, textvariable=self.job_var).pack(side="right", padx=8)

        # 動画化の工程は2段目に置く（1段だと「止める」と実行状況が窓の右にはみ出す）
        row = ttk.Frame(self.root, padding=(8, 4, 8, 0))
        row.pack(fill="x")
        self.render_btn_var = tk.StringVar(value="動画化（パス1）")
        ttk.Button(row, textvariable=self.render_btn_var, width=22,
                   command=self._render_selected).pack(side="left")
        ttk.Button(row, text="パス1.2（音声）", command=self._synthesize_selected).pack(side="left", padx=(4, 0))
        ttk.Button(row, text="フィラー試し", command=lambda: self._gap_selected(dry_run=True)).pack(side="left", padx=(4, 0))
        ttk.Button(row, text="フィラー作成", command=lambda: self._gap_selected(dry_run=False)).pack(side="left", padx=(4, 0))
        ttk.Button(row, text="ネタバレ検査", command=self._spoiler_selected).pack(side="left", padx=(4, 0))
        ttk.Button(row, text="合成（パス2）", command=self._compose_selected).pack(side="left", padx=(4, 0))

    def _build_log(self) -> None:
        frame = ttk.Frame(self.root, padding=8)
        frame.pack(fill="both", expand=True)
        top = ttk.Frame(frame)
        top.pack(fill="x")
        ttk.Label(top, text="ログ").pack(side="left")
        self.verbose_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="詳しいログ（OCR結果も全部出す）",
                        variable=self.verbose_var).pack(side="left", padx=8)
        ttk.Button(top, text="消去", command=lambda: self.log.delete("1.0", "end")).pack(side="right")
        self.log = tk.Text(frame, height=12, wrap="none")
        scroll = ttk.Scrollbar(frame, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        self.log.pack(side="left", fill="both", expand=True)
        scroll.pack(side="left", fill="y")

    # ── 一覧 ────────────────────────────────────────────────────
    def refresh(self) -> None:
        self._save_settings()
        videos = core.list_videos(self.video_dir_var.get())
        statuses = core.collect_status(videos, core.load_db_matches(core.PROJECT_ROOT / core.SITUATION_DB))
        selected = set(self.tree.selection())
        self.tree.delete(*self.tree.get_children())
        self.statuses = {s.stem: s for s in statuses}
        for s in statuses:
            self.tree.insert("", "end", iid=s.stem, text=s.stem,
                             values=(s.outcome or "－", s.record_label, s.build_label, s.rating_label,
                                     s.preview_label, s.render_label))
        for iid in selected & set(self.statuses):
            self.tree.selection_add(iid)
        self._update_render_button()
        if not videos:
            self._append_log(f"[ランチャー] 動画が見つかりません: {self.video_dir_var.get()}")

    def _update_render_button(self) -> None:
        if hasattr(self, "render_btn_var"):
            self.render_btn_var.set(core.render_button_label(self._selected()))

    def _selected(self) -> list[core.MatchStatus]:
        return [self.statuses[i] for i in self.tree.selection() if i in self.statuses]

    def _browse_video_dir(self) -> None:
        path = filedialog.askdirectory(title="動画フォルダを選択", initialdir=self.video_dir_var.get())
        if path:
            self.video_dir_var.set(path)
            self.refresh()

    def _save_settings(self) -> None:
        self.settings.update(video_dir=self.video_dir_var.get().strip(),
                             ec2_url=self.ec2_var.get().strip(), tts=self.tts_var.get())
        try:
            core.save_settings(self.settings)
        except OSError as e:
            self._append_log(f"[ランチャー] 設定の保存に失敗: {e}")

    # ── 操作 ────────────────────────────────────────────────────
    def _record_selected(self) -> None:
        targets = self._selected()
        if not targets:
            messagebox.showinfo("DB記録", "動画を選んでください（Ctrl/Shiftで複数選べます）")
            return
        redo = [s.stem for s in targets if s.recorded and s.scanned]
        if redo and not messagebox.askyesno(
                "DB記録", "記録済みの試合があります。記録し直しますか？\n" + "\n".join(redo)):
            return
        for s in targets:
            self._enqueue(f"DB記録 {s.stem}", core.record_only_cmd(sys.executable, s.video, self.settings))

    def _render_selected(self) -> None:
        targets = self._selected()
        if len(targets) != 1:
            messagebox.showinfo("動画化", "動画化する試合を1つ選んでください")
            return
        s = targets[0]
        self._save_settings()
        if s.render_steps and not messagebox.askyesno(
                "動画化", f"renders/{s.stem} には作った素材があります（{s.render_label}）。\n"
                "パス1をやり直すと実況とフィラーが消えます。続けますか？"):
            return
        tts = self.settings["tts"]
        if tts == "sbv2" and not core.sbv2_running():
            messagebox.showwarning("動画化", "SBV2サーバーが起動していません。「SBV2起動」を押して、"
                                   "起動を待ってからもう一度押してください。")
            return
        if not self.settings["ec2_url"] and not messagebox.askyesno(
                "動画化", "EC2のURLが空です。Bedrockを使わずローカルLLMで実況を作りますか？"):
            return
        rescan = False
        if s.render_mode == "scan_first":
            if not messagebox.askyesno(
                    "動画化", f"{s.stem} はまだスキャンしていません。\n"
                    "DB記録（スキャン・約20分）→パス1を続けて予約します。よろしいですか？"):
                return
            rescan = True
        elif s.render_mode == "stale":
            answer = messagebox.askyesnocancel(
                "動画化", f"{s.stem} のスキャン結果は、そのあと直したコードより古いです。\n"
                "HPやターンの読み方を直したなら、スキャンし直さないと結果に出ません。\n\n"
                "はい＝スキャンし直してから作る（約20分＋パス1・戦況DBも書き直します）\n"
                "いいえ＝今のスキャン結果のまま作る（実況の文の作り方だけ直したとき）\n"
                "キャンセル＝やめる")
            if answer is None:
                return
            rescan = answer
        if rescan:
            self._enqueue(f"DB記録 {s.stem}", core.record_only_cmd(sys.executable, s.video, self.settings))
        self._enqueue(f"動画化 {s.stem}", core.from_scan_cmd(sys.executable, s.stem, self.settings),
                      needs_prev=rescan)
        if tts == "gsv":
            self._append_log("[ランチャー] gsv のパス1は音声を作りません。終わったら「GSV起動」→"
                             "「パス1.2（音声）」の順に押してください")

    def _gap_selected(self, dry_run: bool) -> None:
        """パス1.5（フィラー生成・2026-12-14）。試し＝文面をログに出すだけ（fillers.jsonl を書かない）。"""
        title = "フィラー試し" if dry_run else "フィラー作成"
        targets = self._selected()
        if len(targets) != 1:
            messagebox.showinfo(title, "試合を1つ選んでください")
            return
        s = targets[0]
        self._save_settings()
        render_dir = core.find_render_dir(s.stem)
        if not (render_dir / "manifest.jsonl").exists():
            messagebox.showwarning(title, f"{s.stem} はまだパス1をしていません。先に動画化（パス1）を回してください。")
            return
        if not self.settings["ec2_url"]:
            messagebox.showwarning(title, "EC2のURLが空です。フィラーはBedrockで作るのでURLを入れてください。")
            return
        if not dry_run:
            engine = core.render_tts_engine(render_dir)
            if engine == "sbv2" and not core.sbv2_running():
                messagebox.showwarning(title, "パス1はSBV2の声で作っています。「SBV2起動」を押して、"
                                       "起動を待ってからもう一度押してください。")
                return
            if engine == "gsv":
                pending = core.pending_tts_count(render_dir)
                if pending:
                    messagebox.showwarning(title, f"音声合成待ちの実況が {pending} 件あります。"
                                           "先に「パス1.2（音声）」を回してください。")
                    return
                if not core.gsv_running():
                    messagebox.showwarning(title, "パス1はGPT-SoVITSの声で作っています。「GSV起動」を押して、"
                                           "起動を待ってからもう一度押してください。")
                    return
            elif engine != "sbv2" and not messagebox.askyesno(
                    title, f"パス1の音声合成エンジンは {engine} です。そのサーバーは起動していますか？"):
                return
            if (render_dir / "fillers.jsonl").exists() and not messagebox.askyesno(
                    title, "フィラーはもう作ってあります。作り直すと今のフィラーは消えます"
                    "（Bedrockは毎回ちがう文面になります）。続けますか？"):
                return
        self._enqueue(f"{title} {s.stem}", core.gap_commentary_cmd(sys.executable, render_dir, self.settings, dry_run))
        if not dry_run:
            self._append_log("[ランチャー] フィラーができたら、パス2の前に必ずネタバレ検査（check_spoilers.py）をしてください")

    def _one_rendered(self, title: str) -> Path | None:
        targets = self._selected()
        if len(targets) != 1:
            messagebox.showinfo(title, "試合を1つ選んでください")
            return None
        render_dir = core.find_render_dir(targets[0].stem)
        if not (render_dir / "manifest.jsonl").exists():
            messagebox.showwarning(title, f"{targets[0].stem} はまだパス1をしていません。")
            return None
        return render_dir

    def _spoiler_selected(self) -> None:
        """ネタバレ検査（2026-12-14）。WSLで check_spoilers.py を動かし、タイムラインをログに出す。"""
        render_dir = self._one_rendered("ネタバレ検査")
        if render_dir is None:
            return
        self._enqueue(f"ネタバレ検査 {render_dir.name}", core.spoiler_check_cmd(render_dir))
        self._append_log("[ランチャー] 技名の先読みは自動で見ます。気絶・勝敗の先取りはログのタイムラインを目で確認してください")

    def _compose_selected(self) -> None:
        """パス2（biim風合成・2026-12-14）。ネタバレ検査を先に回し、通ったときだけ合成する。"""
        title = "合成（パス2）"
        render_dir = self._one_rendered(title)
        if render_dir is None:
            return
        pending = core.pending_tts_count(render_dir)
        if pending:
            messagebox.showwarning(title, f"音声合成待ちの実況が {pending} 件あります。"
                                   "先に「パス1.2（音声）」を回してください。")
            return
        if not (render_dir / "fillers.jsonl").exists() and not messagebox.askyesno(
                title, "フィラー（パス1.5）がまだです。フィラー無しで合成しますか？"):
            return
        if any(render_dir.glob("*_commentary_biim.mp4")) and not messagebox.askyesno(
                title, "合成した動画がもうあります。作り直しますか？（上書きします・5分ほど）"):
            return
        if (render_dir / "fillers.jsonl").exists():
            self._enqueue(f"ネタバレ検査 {render_dir.name}", core.spoiler_check_cmd(render_dir))
            self._enqueue(f"合成 {render_dir.name}", core.compose_cmd(render_dir), needs_prev=True)
        else:
            self._enqueue(f"合成 {render_dir.name}", core.compose_cmd(render_dir))

    def _synthesize_selected(self) -> None:
        """パス1.2（2026-12-17）。gsv で作ったパス1の実況を GPT-SoVITS でまとめて合成する。"""
        title = "パス1.2（音声）"
        render_dir = self._one_rendered(title)
        if render_dir is None:
            return
        engine = core.render_tts_engine(render_dir)
        if engine != "gsv":
            messagebox.showinfo(title, f"この試合のパス1は {engine} で作ったので、音声はもうできています"
                                "（パス1.2は gsv のときだけ）。")
            return
        if not core.gsv_running():
            messagebox.showwarning(title, "GPT-SoVITSサーバーが起動していません。「GSV起動」を押して、"
                                   "「GSV: 起動中 ✅」になってからもう一度押してください。")
            return
        force = False
        pending = core.pending_tts_count(render_dir)
        if pending == 0:
            if not messagebox.askyesno(
                    title, "音声はもう全部できています。全部作り直しますか？（--force・数分かかります）"):
                return
            force = True
        self._enqueue(f"パス1.2 {render_dir.name}",
                      core.synthesize_tts_cmd(sys.executable, render_dir, force=force))
        self._append_log("[ランチャー] 1文につき声の長さと同じくらいかかります（約46文で5分ほど）。"
                         "途中で止めても、もう一度押せば残りだけ合成します")

    def _read_ratings(self) -> None:
        targets = self._selected()
        if not targets:
            messagebox.showinfo("レート読み取り", "試合を選んでください（複数可）")
            return
        not_recorded = [s.stem for s in targets if not s.recorded]
        if not_recorded:
            messagebox.showwarning("レート読み取り", "戦況DBに無い試合があります。先に「DB記録」を回してください。\n"
                                   + "\n".join(not_recorded))
            return
        # スキャンと取り合わないようにGPUは使わない（小さい範囲だけ読むので十分速い）
        self._enqueue(f"レート読み取り {len(targets)}件",
                      core.read_ratings_cmd(sys.executable, [s.video for s in targets]) + ["--cpu"])

    def _edit_build(self) -> None:
        targets = self._selected()
        if not targets:
            messagebox.showinfo("構築・レギュレーション", "試合を選んでください（複数可）")
            return
        first = targets[0]
        dialog = tk.Toplevel(self.root)
        dialog.title("構築・レギュレーション")
        dialog.transient(self.root)
        dialog.grab_set()
        frame = ttk.Frame(dialog, padding=12)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text=f"対象: {len(targets)}試合（{first.stem} など）").grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))
        ttk.Label(frame, text="構築名").grid(row=1, column=0, sticky="w")
        build_var = tk.StringVar(value=first.build_name or "")
        ttk.Combobox(frame, textvariable=build_var, values=core.load_build_names(),
                     width=24).grid(row=1, column=1, pady=2)
        ttk.Label(frame, text="レギュレーション").grid(row=2, column=0, sticky="w")
        reg_var = tk.StringVar(value=first.regulation or self.settings.get("last_regulation", ""))
        ttk.Entry(frame, textvariable=reg_var, width=26).grid(row=2, column=1, pady=2)
        ttk.Label(frame, text="※構築名は選出入力のプリセット名。自分の6匹が未入力なら\n"
                              "　プリセットの6匹を選出前の6匹として記録します",
                  foreground="gray").grid(row=3, column=0, columnspan=2, sticky="w", pady=(6, 0))

        def save():
            build, regulation = build_var.get().strip(), reg_var.get().strip()
            missing = []
            for s in targets:
                if not core.apply_build_info(s.stem, build, regulation):
                    missing.append(s.stem)
            self.settings["last_regulation"] = regulation
            self._save_settings()
            self._append_log(f"[ランチャー] 構築・レギュレーションを保存: {build or '（空）'} / "
                             f"{regulation or '（空）'}（{len(targets)}試合）")
            if missing:
                self._append_log("[ランチャー] 戦況DBに無い試合はファイルにだけ保存しました"
                                 "（DB記録のときに反映されます）: " + "、".join(missing))
            dialog.destroy()
            self.refresh()

        buttons = ttk.Frame(frame)
        buttons.grid(row=4, column=0, columnspan=2, pady=(10, 0))
        ttk.Button(buttons, text="保存", command=save).pack(side="left", padx=4)
        ttk.Button(buttons, text="キャンセル", command=dialog.destroy).pack(side="left")

    def _show_detail(self) -> None:
        targets = self._selected()
        if len(targets) != 1:
            messagebox.showinfo("試合の中身", "試合を1つ選んでください")
            return
        stem = targets[0].stem
        detail = core.load_match_detail(stem, core.PROJECT_ROOT / core.SITUATION_DB)
        if detail is None:
            messagebox.showinfo("試合の中身", f"戦況DBにまだ記録がありません: {stem}\n先に「DB記録」を回してください")
            return
        win = tk.Toplevel(self.root)
        win.title(f"試合の中身 - {stem}")
        win.geometry("1000x640")
        head = ttk.Frame(win, padding=8)
        head.pack(fill="x")
        for line in core.match_summary_lines(detail["match"]):
            ttk.Label(head, text=line).pack(anchor="w")
        # 構築の型（持ち物・特性・技。選出入力か構築名のプリセットに登録した分・2026-12-10）
        for line in core.team_set_lines(detail.get("team_sets") or []):
            ttk.Label(head, text=line).pack(anchor="w")

        filters = ttk.Frame(win, padding=(8, 0))
        filters.pack(fill="x")
        ttk.Label(filters, text="表示:").pack(side="left")
        side_var = tk.StringVar(value="両方")
        ttk.Combobox(filters, textvariable=side_var, values=("両方", "自分", "相手"),
                     state="readonly", width=6).pack(side="left", padx=4)
        moves_only = tk.BooleanVar(value=False)
        ttk.Checkbutton(filters, text="技と気絶だけ", variable=moves_only).pack(side="left", padx=8)
        count_var = tk.StringVar()
        ttk.Label(filters, textvariable=count_var).pack(side="right")

        body = ttk.Frame(win, padding=8)
        body.pack(fill="both", expand=True)
        cols = ("turn", "time", "side", "pokemon", "text")
        tree = ttk.Treeview(body, columns=cols, show="headings")
        for col, label, width, anchor in (("turn", "ターン", 50, "center"), ("time", "時刻", 80, "e"),
                                          ("side", "陣営", 50, "center"), ("pokemon", "ポケモン", 130, "w"),
                                          ("text", "出来事", 660, "w")):
            tree.heading(col, text=label)
            tree.column(col, width=width, anchor=anchor, stretch=(col == "text"))
        tree.tag_configure("自分", background="#eaf2ff")
        tree.tag_configure("相手", background="#ffefef")
        scroll = ttk.Scrollbar(body, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="left", fill="y")

        def fill(*_args):
            tree.delete(*tree.get_children())
            shown = 0
            for row in detail["rows"]:
                if side_var.get() != "両方" and row["side"] != side_var.get():
                    continue
                if moves_only.get() and row["kind"] not in ("move", "faint"):
                    continue
                tree.insert("", "end", values=(row["turn"], row["time"], row["side"], row["pokemon"],
                                               row["text"]), tags=(row["side"],) if row["side"] else ())
                shown += 1
            count_var.set(f"{shown} / {len(detail['rows'])}件")

        side_var.trace_add("write", fill)
        moves_only.trace_add("write", fill)
        fill()
        ttk.Button(win, text="閉じる", command=win.destroy).pack(pady=(0, 8))

    def _open_preview(self) -> None:
        targets = self._selected()
        if len(targets) != 1:
            messagebox.showinfo("選出入力", "試合を1つ選んでください")
            return
        cmd = core.team_preview_cmd(sys.executable, targets[0])
        self._append_log("[ランチャー] 選出入力を開きます: " + " ".join(cmd[2:]))
        self.preview_procs.append(subprocess.Popen(cmd, cwd=core.PROJECT_ROOT))

    def _open_folder(self) -> None:
        targets = self._selected()
        if len(targets) != 1:
            messagebox.showinfo("フォルダを開く", "試合を1つ選んでください")
            return
        s = targets[0]
        render_dir = core.find_render_dir(s.stem)
        folder = render_dir if render_dir.exists() else core.PROJECT_ROOT / core.RECORD_ONLY_DIR / s.stem
        if not folder.exists():
            messagebox.showinfo("フォルダを開く", "まだフォルダがありません")
            return
        os.startfile(folder)  # type: ignore[attr-defined]  # Windows専用

    def _start_sbv2(self) -> None:
        if core.sbv2_running():
            messagebox.showinfo("SBV2", "SBV2サーバーはもう起動しています")
            return
        cmd = core.sbv2_server_cmd(self.settings)
        if not Path(cmd[0]).exists():
            messagebox.showerror("SBV2", f"SBV2のPythonが見つかりません: {cmd[0]}")
            return
        # 起動に時間がかかり、止めるときは自分で閉じたいので別のウィンドウで開く
        subprocess.Popen(cmd, cwd=core.PROJECT_ROOT, creationflags=_CREATE_NEW_CONSOLE)
        self.sbv2_var.set("SBV2: 起動中…")
        self._append_log("[ランチャー] SBV2サーバーを別ウィンドウで起動しました（準備に1分ほどかかります）")

    def _start_gsv(self) -> None:
        """GPT-SoVITSサーバー（2026-12-17）。待機約2.6GB・合成中ピーク約4.2GBのVRAMを使う。"""
        if core.gsv_running():
            messagebox.showinfo("GSV", "GPT-SoVITSサーバーはもう起動しています")
            return
        if self.current_job and self.current_job.startswith(("動画化", "DB記録")) and not messagebox.askyesno(
                "GSV", f"いま「{self.current_job}」が動いています。GPT-SoVITSを一緒に載せると"
                "VRAMが足りなくなるかもしれません。それでも起動しますか？"):
            return
        cmd = core.gsv_server_cmd(self.settings)
        if not Path(cmd[0]).exists():
            messagebox.showerror("GSV", f"GPT-SoVITSのPythonが見つかりません: {cmd[0]}")
            return
        subprocess.Popen(cmd, cwd=core.PROJECT_ROOT, creationflags=_CREATE_NEW_CONSOLE)
        self.gsv_var.set("GSV: 起動中…")
        self._append_log("[ランチャー] GPT-SoVITSサーバーを別ウィンドウで起動しました"
                         "（モデルの読み込みに少しかかります。止めるときはそのウィンドウを閉じてください）")

    def _check_servers(self) -> None:
        def worker():
            sbv2 = core.sbv2_running()
            gsv = core.gsv_running()
            def apply():
                self.sbv2_var.set("SBV2: 起動中 ✅" if sbv2 else "SBV2: 停止")
                self.gsv_var.set("GSV: 起動中 ✅" if gsv else "GSV: 停止")
            self.root.after(0, apply)
        threading.Thread(target=worker, daemon=True).start()
        self.root.after(5000, self._check_servers)

    # ── 実行 ────────────────────────────────────────────────────
    def _enqueue(self, label: str, cmd: list[str], needs_prev: bool = False) -> None:
        self.jobs.append((label, cmd, needs_prev))
        self._append_log(f"[ランチャー] 予約: {label}")
        if self.proc is None:
            self._start_next()
        self._update_job_label()

    def _start_next(self) -> None:
        if not self.jobs:
            self.current_job = None
            self._update_job_label()
            return
        label, cmd, _needs_prev = self.jobs.pop(0)
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        self._append_log(f"[ランチャー] 開始: {label}")
        self.proc = subprocess.Popen(
            cmd, cwd=core.PROJECT_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            env=env, creationflags=_CREATE_NEW_PROCESS_GROUP | _CREATE_NO_WINDOW)
        self.current_job = label
        self.job_started = time.time()
        threading.Thread(target=self._read_output, args=(self.proc,), daemon=True).start()
        self._update_job_label()

    def _read_output(self, proc: subprocess.Popen) -> None:
        for raw in proc.stdout:  # type: ignore[union-attr]
            self.log_queue.put(raw.decode("utf-8", errors="replace").rstrip())
        proc.wait()
        self.log_queue.put(f"\0done:{proc.returncode}")

    def _stop(self) -> None:
        self.jobs.clear()
        if self.proc is None:
            self._update_job_label()
            return
        # venv の python は本体の python を子プロセスとして起動するので、子ごと止める
        subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"],
                       capture_output=True, creationflags=_CREATE_NO_WINDOW)
        self._append_log(f"[ランチャー] 止めました: {self.current_job}"
                         "（DB記録は途中で止めると戦況DBを書き換えません）")

    def _poll(self) -> None:
        verbose = self.verbose_var.get()
        try:
            while True:
                line = self.log_queue.get_nowait()
                if line.startswith("\0done:"):
                    code = line.split(":", 1)[1]
                    elapsed = int(time.time() - self.job_started)
                    result = "完了" if code == "0" else f"終了（コード {code}）"
                    self._append_log(f"[ランチャー] {result}: {self.current_job}"
                                     f"（{elapsed // 60}分{elapsed % 60}秒）")
                    self.proc = None
                    # 失敗したら、それが成功する前提で続けて予約した処理は動かさない
                    while code != "0" and self.jobs and self.jobs[0][2]:
                        skipped = self.jobs.pop(0)[0]
                        self._append_log(f"[ランチャー] 取りやめ: {skipped}（直前の処理が失敗したため）")
                    self.refresh()
                    self._start_next()
                elif verbose or core.is_summary_line(line):
                    self._append_log(line)
        except queue.Empty:
            pass
        # 選出・レート入力の画面を閉じたら一覧を更新する
        closed = [p for p in self.preview_procs if p.poll() is not None]
        if closed:
            self.preview_procs = [p for p in self.preview_procs if p.poll() is None]
            self.refresh()
        if self.proc is not None:
            self._update_job_label()
        self.root.after(200, self._poll)

    def _update_job_label(self) -> None:
        if self.current_job is None:
            self.job_var.set("待機中")
            return
        elapsed = int(time.time() - self.job_started)
        waiting = f"・待ち{len(self.jobs)}件" if self.jobs else ""
        self.job_var.set(f"実行中: {self.current_job}（{elapsed // 60}分{elapsed % 60:02d}秒）{waiting}")

    def _append_log(self, line: str) -> None:
        self.log.insert("end", line + "\n")
        if int(self.log.index("end-1c").split(".")[0]) > _MAX_LOG_LINES:
            self.log.delete("1.0", "500.0")
        self.log.see("end")

    def _on_close(self) -> None:
        if self.proc is not None and not messagebox.askyesno(
                "終了", f"実行中の処理があります（{self.current_job}）。止めて終了しますか？"):
            return
        self._stop()
        self._save_settings()
        self.root.destroy()


def main() -> int:
    root = tk.Tk()
    MatchLauncherApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
