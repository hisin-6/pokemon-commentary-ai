# 実況動画づくり クイックスタート（人間向け・コピペ手順）

録画1本を実況付きBiim風動画にする5ステップ（＋任意の下準備ステップ①'）。
詳しい仕組み・地雷・調整方法は `.claude/skills/video-commentary/SKILL.md` を参照。

> `<動画名>` は `16-14-39` のような録画の識別名。以下すべて同じ名前で揃えること。

## ①' パス0: 選出前チームプレビュー入力（任意・Windows・パス1より前！）

「対戦準備中」画面（両陣営6匹の構築がスプライトで表示される。テキスト名は無いので
OCRでは取れない）を録画から目視して、種族名だけをGUIに手入力する。

```powershell
venv\Scripts\python.exe scripts\team_preview_gui.py --render-dir renders\<動画名>
```

⚠️ **必ずパス1より先に実行すること**（パス1起動直後に1回だけ読み込む仕様。後から
置いても反映されない。パス1を再実行してもteam_preview.jsonは消えないので、
やり忘れた場合はパス0→パス1再実行の順でやり直せばよい）。

やらなくても①以降は通常通り進められる（完全に任意ステップ）。

`--record-only` でスキャン済みの試合は `--render-dir renders\_record_only\<動画名>` で保存すると
戦況DBにすぐ反映され、`--from-scan` でも使われる（この場合はスキャンの後に入力してOK）。

**ボタンでやりたいとき**は試合ランチャーを使う（2026-12-10〜）:
`venv\Scripts\python.exe scripts\match_launcher_gui.py`
（DB記録・構築とレギュレーション・レート読み取り・選出入力・動画化のパス1をボタンで実行できる）

## ① パス1: 解析＋実況素材（Windows PowerShell・約20分）

**先に別のPowerShellでSBV2サーバーを起動して、そのままにしておく**（2026-11-30〜・既定の声＝くれぴ）。

```powershell
C:\Users\rotat\Style-Bert-VITS2\venv\Scripts\python.exe scripts\sbv2_server.py
```

`SBV2サーバー起動: http://127.0.0.1:5100` と出たら準備OK。起動し忘れるとパス1がすぐエラーで止まる
（Bedrock代はかからない）。VOICEVOX（四国めたん）で作りたいときは、VOICEVOXを起動して
下のコマンドに `--tts voicevox` を付ける。②以降はパス1と同じエンジンが自動で使われる。

**GPT-SoVITS（`--tts gsv`・2026-12-07〜・ADR-011）で作るとき**は、パス1ではTTSサーバーを
**起動しない**（パス1は実況文とタイミングだけを記録する）。下のコマンドに `--tts gsv` を付けて実行し、
終わったら次の「①.2 パス1.2」で音声を合成する。

```powershell
venv\Scripts\python.exe src/pipeline.py --input "D:\ゲーム録画\<録画ファイル名>.mp4" --end-model runs/detect/train_end_screen2/weights/best.pt --ec2-url http://<EC2のIP>:5000 --conf 0.3 --render-out renders/<動画名> --debug-prompts
```

✅ ログ末尾が `[レンダ] 素材出力完了: N 件`（N≧5くらい）ならOK。0件なら音声合成エンジン（VOICEVOX）かBedrockの設定を確認。

※ `--debug-prompts` は LLM に実際に送ったプロンプト全文を `logs/pipeline_*.log` に出す
デバッグ用オプション（2026-08-21新設・当面は付けたままでOK）。Phi-3ローカルフォールバック分
のみカバーし、実況の主経路であるBedrock（EC2側）のプロンプトはこのフラグでは出ない。
EC2側で見たい場合はサーバー起動環境の環境変数 `DEBUG_PROMPTS=1` を別途設定すること。

### スキャン済みの試合から作るとき（`--from-scan`・2026-12-10〜・スキャンの約20分を省ける）

`--record-only`（戦況DBへの記録だけ）で回した試合は `renders/_record_only/<動画名>/scan_cache.json`
が残っている。上のコマンドの代わりに、これを使って実況生成だけを行える（音声合成エンジンの起動は同じく必要）。

```powershell
venv\Scripts\python.exe src/pipeline.py --from-scan renders/_record_only/<動画名> --render-out renders/<動画名> --ec2-url http://<EC2のIP>:5000 --game-mode champions --debug-prompts
```

- `--render-out` は `--from-scan` と別のフォルダにする（同じだとエラーで止まる）
- ①'（team_preview.json）はこのコマンドの前なら、スキャンの後にやってもOK
- 解析側（OCR・技ログなど）のコードを直したあとは、スキャンからやり直す

## ①.2 パス1.2: 音声合成（`--tts gsv` のときだけ・Windows・約5分）

パス1が終わってから、別のPowerShellでGPT-SoVITSサーバーを起動して、そのままにしておく
（②・②.5もこのサーバーを使う）:

```powershell
C:\Users\rotat\GPT-SoVITS\GPT-SoVITS-v2pro-20250604\runtime\python.exe scripts\gsv_server.py
```

`GPT-SoVITSサーバー起動: http://127.0.0.1:5200` が出たら:

```powershell
venv\Scripts\python.exe scripts\synthesize_tts.py renders\<動画名>
```

✅ `パス1.2 完了: N件を合成` が出ればOK。話す速さはイベントごとに自動で変わる
（盛り上がりは速く・ピンチはゆっくり・次の実況に収まらない文は自動で早口）。
途中で止まっても、もう一度実行すれば残りだけ合成する。
※ これをやらずに②や④を実行すると「音声合成待ちの実況が N 件あります」で止まる。

## ② パス1.5: フィラー生成（Windows・SBV2サーバー/GPT-SoVITSサーバー/VOICEVOXはそのまま）

```powershell
venv\Scripts\python.exe scripts\generate_gap_commentary.py renders\<動画名> --ec2-url http://<EC2のIP>:5000
```

✅ `フィラー素材出力完了: N 件 → renders\<動画名>\fillers.jsonl` が出ればOK。
※ `--dry-run` を付けると文面確認だけできる（**ファイルは書かれない**ので、最後は必ず付けずに実行）。

## ③ ネタバレ検査（WSL・省略禁止！）

```bash
python3 scripts/check_spoilers.py renders/<動画名>
```

- **「技名の先読みなし✅」→ ④へ**
- **⚠️が出たら**: 該当フィラーが「まだ画面に映っていない技」を喋っている。
  `renders/<動画名>/fillers.jsonl` を開き、該当行（event_timeで探す）を
  **消す**か、**event_timeをその技の📺時刻より後の空き時間に書き換える**
  （テキストの書き換えは音声と合わなくなるので不可）→ もう一度③を実行
- 表示されるタイムラインもざっと見て、気絶・勝敗の先取りがないか確認
  （★Fの内容が「それより上の行の情報だけ」で書けているかを見る）

## ④ パス2: 合成（WSL・数分）

```bash
python3 scripts/render_commentary_video.py renders/<動画名> --layout biim
```

✅ `合成完了: renders/<動画名>/<動画名>_commentary_biim.mp4`

## ⑤ 仕上げ確認

- 出来上がったmp4を通しで視聴（字幕・パネル・実況タイミング）
- 気になる箇所は③のfillers.jsonl修正→④のやり直しだけで直せる（課金なし）

## （任意）アバター付きにする

VMCの3Dモデルをワイプ合成できる（詳細: `docs/design/v2c-avatar-design.md`）:

1. ④実行後にできる `renders/<動画名>/commentary_track.wav` を用意
2. VMC＋モデル起動（背景グリーン）・VB-CableでWAVをリップシンク入力へ
3. **OBS録画を開始→WAVを再生**（録画開始から再生開始までの秒数をメモ）
4. ```bash
   python3 scripts/render_commentary_video.py renders/<動画名> --layout biim --avatar-video <録画.mp4> --avatar-offset <メモした秒数>
   ```

## よくあるトラブル

| 症状 | 原因 | 対処 |
|------|------|------|
| ①や②で素材/フィラーが0件 | VOICEVOX未起動（`--tts voicevox`時） | 起動して再実行 |
| ①が「SBV2サーバーが起動していません」で止まる | SBV2サーバー未起動 | `scripts\sbv2_server.py` を起動して再実行 |
| ②や④が「音声合成待ちの実況が N 件あります」で止まる | `--tts gsv` で①.2を飛ばした | ①.2（`synthesize_tts.py`）を実行してから再実行 |
| ①.2が「GPT-SoVITSサーバーが起動していません」で止まる | GPT-SoVITSサーバー未起動 | `scripts\gsv_server.py` を起動して再実行 |
| ②で 404 | EC2のserver.pyが古い | WinSCPで転送→`sudo systemctl restart pokemon-api` |
| ②で 504 | Bedrock応答待ちタイムアウト | 再実行。続くならSKILL.mdの地雷リスト参照 |
| ④でパネルが出ない | states.jsonlが無い（古い素材） | ①からやり直し |
| フィラーを作り直した | — | **必ず③からやり直す**（検査済みが無効になる） |
| ①'で保存したteam_preview.jsonが実況に反映されない | ①（パス1）より後に①'をやってしまった | 順番の問題なので入力し直しは不要。①'→①の順で①だけ再実行すればよい（team_preview.jsonは①の再実行で消えない） |
