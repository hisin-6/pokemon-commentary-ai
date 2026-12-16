# 実況動画合成（Biim風）スキル

録画したポケモン対戦動画に、AI実況音声＋Biim風レイアウト（枠・字幕・戦況パネル）を
合成するワークフローの完全手順。正式設計: `docs/adr/ADR-009-video-first-commentary.md`。
**このスキルの手順・地雷リストに従えば、実装の内部理解なしでも安全に動画を量産できる。**

## 全体像（3パス構成）

```
パス0   [Windows]  scripts/team_preview_gui.py（任意・2026-08-24新設・パス1より前！）
        「対戦準備中」画面（両陣営6匹・スプライトのみでテキスト名は無い）を
        ユーザーが目視して手入力し、選出前チームプレビューを保存する
  ↓ renders/<名前>/team_preview.json
パス1   [Windows]  src/pipeline.py --render-out
        動画を解析し実況素材を出力（Bedrock代 約10〜15円/本・約20分/6分動画）
  ↓ renders/<名前>/ … manifest.jsonl（イベント実況+WAV）・timeline.jsonl（技の瞬間ログ）
                     ・states.jsonl（戦況スナップショット）・render_info.json
パス1.2 [Windows]  scripts/synthesize_tts.py（`--tts gsv` のときだけ・2026-12-07新設・ADR-011）
        パス1は実況文とタイミングだけを記録（tts_pending）。パイプライン終了後に
        GPT-SoVITSでまとめて合成する（VRAM対策）。話す速さをイベントごとに変え、
        次の実況に収まらない文は上限1.45倍まで自動で早口にする
  ↓ manifest.jsonl の duration・wav/ が埋まる
パス1.5 [Windows]  scripts/generate_gap_commentary.py
        無言区間を埋めるライブ風フィラーを生成（無言区間ごとに個別にBedrock呼び出し・
        2026-07-22〜: ネタバレ防止のため区間より未来の情報は
        プロンプトに含めない設計に変更・区間数だけ呼び出し回数が増える。
        **2026-08-21: 対象閾値を20秒→6秒に下げたため区間数が増え、費用も
        「1試合あたり数円程度」から目安1本あたり数倍〜10円程度に増加**）
  ↓ fillers.jsonl ＋ wav/fNNNN_filler.wav
パス1.6 [Windows]  scripts/generate_predictions.py（2026-08-21新設・任意）
        「予測→回収」実況を生成。2系統が独立して動く:
        ①条件系（自分側/相手側それぞれ最大1件・最大2組。場のコンディションを
          確立した技＝おいかぜ/壁/天候等を検出時刻とし、試合最後のfaint
          （無ければbattle_end）で回収）
        ②選出予想（2026-08-24新設・パス0でteam_preview.jsonがある試合のみ。
          相手のリード[先頭2匹]を試合開始直前に予想し、battle_startで回収）
        的中/外れの判定はどちらもPython側が機械的に確定・LLMには演技だけさせる
  ↓ predictions.jsonl ＋ wav/pNNNN_*.wav（対象なしなら空ファイル）
パス1.7 [WSL+Windows]  実況内容の重複確認・改善（任意・2026-09-06新設）
        manifest.jsonl／fillers.jsonl／predictions.jsonlを時刻順にマージして目視し、
        フィラーが直前の本編実況を言い直していないか確認する。見つかったら
        「まだ言ってない角度」に文言を書き換え、scripts/resynthesize_fillers.pyで
        対応するWAVをVOICEVOXに再合成させる（Bedrock不要＝追加課金なし）
  ↓ fillers.jsonl（該当行のcommentary/duration/wavだけ更新）
パス2   [WSL]      scripts/render_commentary_video.py --layout biim
        枠・字幕・戦況パネル・音声を一発合成（課金なし・何度でもやり直し可）。
        fillers.jsonl/predictions.jsonlは両方とも「あれば自動マージ」方式
  ↓ renders/<名前>/<名前>_commentary_biim.mp4
```

- 合成のやり直し（パス2）にBedrock/VOICEVOXは不要。レイアウト変更はパス2の再実行だけ
- フィラーの作り直しはパス1.5の再実行だけ（約1円）。パス1のやり直しが必要なのは
  「解析自体の改善」か「states/timeline形式の変更」のときだけ
- パス1.6（予測→回収）は任意ステップ。`predictions.jsonl`が無ければパス2は
  何も変わらず動く（fillers.jsonlと同じ「無ければ何も起きない」自動検出方式）
- パス0（選出前チームプレビュー）も任意ステップだが、**他の任意ステップと違い
  パス1より必ず先に実行する必要がある**（`team_preview.json`はパス1起動直後の
  `Pipeline.__init__`で1回だけ読み込まれる。パス1実行後に置いても・パス1実行中に
  置いても反映されない）。例外: `--from-scan`（スキャン済みの試合から実況生成だけ・2026-12-10）
  のときは、`--from-scan` の実行前に置けばスキャンの後でも反映される
- パス1.7（重複確認）はパス1.6までの素材が出揃った後・ネタバレ検査より前に行うのが効率的
  （文言を直したらそのままネタバレ検査に持ち込める。fillers.jsonlの`commentary`だけを
  テキストエディタで直接書き換えないこと＝WAVとズレる。必ず`resynthesize_fillers.py`経由で
  音声も同時に更新すること）

## 工程の分担（どこが機械的で、どこに判断が要るか）

| # | 工程 | 実行場所 | 性質 |
|---|------|---------|------|
| ① | パス1（解析＋素材） | Windows（要SBV2サーバー or VOICEVOX。`--tts gsv`はTTSサーバー不要） | **機械的**（コマンド1つ） |
| ①.2 | パス1.2（音声合成・`--tts gsv`のときだけ） | Windows（要GPT-SoVITSサーバー） | **機械的**（コマンド1つ） |
| ② | パス1.5（フィラー生成） | Windows（要SBV2サーバー or VOICEVOX・EC2） | **機械的**（コマンド1つ） |
| ②.5 | パス1.6（予測→回収・任意） | Windows（要SBV2サーバー or VOICEVOX・EC2） | **機械的**（コマンド1つ・材料が無ければ0件で正常終了） |
| ②.7 | パス1.7（重複確認・改善・任意） | WSL（目視）＋Windows（音声再合成） | **半自動**: 3つのjsonlを時刻順にマージして目視、フィラーが直前の本編実況を言い直していないか確認。見つかったら文言を書き換えて`resynthesize_fillers.py`で音声を合わせる |
| ③ | ネタバレ検査 | WSL | **半自動**: `check_spoilers.py`が技名先読みを自動検出（実測されたネタバレの全パターン）。＋タイムラインの目視で勝敗・気絶の先取りを確認。predictions.jsonlも②.5実行時は③の前に生成しておき、回収文が未来情報を含んでいないか目視確認に含めること（当落判定自体はPython側の確定事実だが、③のスクリプト対応状況は実装時に要確認）。**②.7で文言を直した場合は必ずこの③をやり直すこと**（文言が変わっているため） |
| ④ | パス2（合成） | WSL | **機械的**（コマンド1つ） |
| ⑤ | 仕上げ確認 | どちらでも | **目視**: フレーム抽出2〜3枚＋通し視聴 |

⚠️ **③は省略禁止**。フィラーのネタバレ発生率は実測で1〜2割あり、プロンプト側の
抑制だけでは防ぎきれない（2026-07-14に検査スキップした生成分から1件が動画まで
到達した実例あり）。**フィラーを再生成したら必ず③からやり直す**こと。

## persona（キャラクター設定）

- `--persona kurepi`（デフォルト）＝花圓くれぴの名前・口調（語尾♪・タメ口・テンション高め）。
  `--persona neutral`＝名乗り・一人称のキャラ付けを外した中立実況（3Dモデル一時差し替え
  検証用・2026-08-14新設）
- **⚠️2026-08-15〜当面は`--persona neutral`で運用**（3Dモデル外注完成までのつなぎで
  四国めたん公式VRMを試用中のため。VRM自体はVMC側で手動差し替え・コード変更不要）
- **パス1・パス1.5の両方に必ず同じ値を指定すること**（パス1で決まった口調にパス1.5の
  フィラーが合わせる設計のため。片方だけ付け忘れてkurepi口調のまま混在した実例あり
  ＝`manifest.jsonl`の実況文に「♪」等が残っていないか要確認）

## 実況の口調（2026-08-21更新: 事実＋意見）

「事実の説明だけの実況」から「事実＋意見」への改善（出力ルールへの追加のみ・コード
アーキテクチャは無変更）。`kurepi_persona.OUTPUT_RULES_LINES`／`server.py`側の対応箇所に
「驚き・期待・不安等の感情、次の一手への短い予想を一言添えてよい」というルールを追加した。
既存の断定禁止ルール（技の対象・タイプ相性・場のコンディション等の事実に関するもの）は
無変更で、感情・予想はそれとは別枠として明示的に許可している。試合をまたぐ長期の
「予測→回収」演出は別パス（上記パス1.6・`scripts/generate_predictions.py`）が担当する。
詳細な設計判断の経緯: `docs/design/prediction-payoff-commentary-idea.md`。

**2026-12-14更新（neutral）**: 「実況が硬い」fbで、neutralの口調を「友達と観戦しているような
話し言葉＋気持ち・反応多め・ですます調なし（冒頭の挨拶だけ例外）」に変更。口調の指示は
`server.py`の`_NEUTRAL_CHARACTER_INTRO_LINES`1か所に集約し、本編・フィラー・予測・回収の全プロンプトが
これを使う（以前はコピペで、フィラーだけ指示が古くですます調になっていた）。Phi-3用は
`kurepi_persona.NEUTRAL_CHARACTER_INTRO`と手動同期。反応語（うわっ・よしっ等）は「毎回は入れず・
同じ語を続けない」制約付き（過去の「あ、あ」fbの再発防止）

**2026-12-16更新（全ペルソナ）**: 12-14版でも「まだ硬い」fb。原因は①仕組み側の言葉（「画面が更新待ちか」）
②戦況データの丸写し（「ドラゴン / ひこう」）③決まり文句の使い回し（「数的有利」）④書き言葉（「両体」
「最小限に抑えられた」）。`server.py`の`_SPOKEN_WORDING_LINES`を本編・フィラー両方のプロンプトに入れ、
本編には直前の実況を3件見せる（以前は1件）。返ってきた文は`_tidy_spoken_text`で単語間の「/」→「・」、
「両体」→「両方」に機械的に直す（数字どうしの「/」は触らない）。新しい硬い言い回しを見つけたら
`_SPOKEN_WORDING_LINES`の言い換え例に足すこと。同日、①まもるで防がれただけで実況を省いた技は、
`RenderSink.annotate_moment`で`timeline.jsonl`の瞬間ログに`result`（「〜が守る技で防いだ」）を書き足し、
フィラーのプロンプトに「→ 結果: …」として見せる（技名だけだとフィラーが当たった相手を推測した）
②`_DOUBLES_TACTICS_LINES`に「チャンピオンズで使えるギミックはメガシンカだけ（ダイマックス・テラスタル・
Zワザは話題にしない）」を追加。**新ギミックが解禁されたらこの1行を直すこと**

## プロンプトのデバッグログ（2026-08-21新設）

RAGヒント（`move_effect_hint`/`move_target_hint`/`condition_hint`等）が実際にLLMへ
どう組み込まれたか確認したい時のためのオプション。**当面は付けたままでOK**（不要になったら
外してよい）。

- パス1（`pipeline.py`）: `--debug-prompts` を付けると、Phi-3ローカルフォールバックに
  送った実際のプロンプト全文が `logs/pipeline_*.log` に出る（`src.commentary.phi3_client`
  ロガーだけDEBUGに上げる仕組み・他モジュールのdebugログは混ざらない）
- パス1.5・パス1本体のBedrock経路（実況の主経路）: `pipeline.py`側のフラグでは出ない。
  EC2の`server.py`起動環境で環境変数 `DEBUG_PROMPTS=1` を設定して`sudo systemctl restart
  pokemon-api`（EC2側のログ確認が必要。恒常化するならsystemdユニットに
  `Environment=DEBUG_PROMPTS=1`を追加）

## 実行手順

### パス0（Windows・任意・2026-08-24新設・必ずパス1より前に実行）

```
venv\Scripts\python.exe scripts\team_preview_gui.py --render-dir renders\<動画名>
```

- 「対戦準備中」画面（自分・相手それぞれ6匹の構築がスプライトで表示される画面。
  テキスト名は無いのでOCRでは自動取得できない）を録画から目視し、自分・相手それぞれ
  6匹（種族名のみ・持ち物や特性はこの画面には出ないので入力不要）をGUIに入力して保存する
- 自分の構築は同じ構築を繰り返し使うことが多いので、「プリセット」欄で名前を付けて保存し
  次回以降はドロップダウンから一括読込できる
- 保存すると `renders/<動画名>/team_preview.json` ができる。**この後にパス1を実行**すると
  実況プロンプトに「選出前チームプレビュー」として自動で注入される
  （`_build_vision_prompt`/`_build_script_prompt`両方・持ち物/特性/技構成は不明なので
  断定しないよう指示付き）
- 相手の構築を入力しておくと、パス1.6（`generate_predictions.py`）が
  「選出予想→battle_startで回収」も自動生成するようになる（2026-08-24新設。
  下記パス1.6を参照）
- ⚠️ WSLには`tkinter`が入っていないため起動確認はWindows側でのみ可能（`pose_tuner_gui.py`と同じ制約）
- 2026-12-10〜: `--record-only` でスキャン済みの試合は `--render-dir renders\_record_only\<動画名>`
  を指定して保存すると、戦況DB（matches）の選出前の6匹にその場で反映される（スキャンし直し不要）。
  そのフォルダの team_preview.json は `--from-scan` でも自動で使われる。試合ランチャー
  （`scripts/match_launcher_gui.py`）の「選出入力」ボタンからも開ける
- 構築名・レギュレーションは試合ランチャーで入力する（`match_info.json`）。レートは録画の最後の
  結果画面から自動で読み取る（下記「試合ランチャー」参照）
- 2026-12-10〜: 自分の6匹それぞれに**持ち物・特性・メガ後特性・技4つ**の欄（空欄でもOK）。
  特性と技はそのポケモンが持てるもの・覚えるものが候補に出る。持ち物にメガストーンを入れると
  **メガ後特性が自動で入る**（リザードン/ライチュウのX・Y、ルカリオ/ガブリアス/アブソルのZは
  ストーンで決まる。表は `src/pokedb/mega_stone_data.py`・手で直さず
  `scripts/update_champions_roster.py --megas` で作り直す。レギュレーション更新時に実行）
  - **すがた**欄: すがた違いがあるポケモン（バクフーン→ヒスイ、ロトム→ウォッシュ 等）のときだけ選べる。
    ポケモン名は基本の名前のまま（バトル中のメッセージが「バクフーン」で出るので行動ログとそろえるため）。
    特性・技の候補はそのすがたのもの。データは `pokedb.sqlite` の `pokemon_forms` / `pokemon_form_moves`
    （`scripts/update_champions_roster.py --forms`・レギュレーション更新時に実行）。表が無ければ欄は選べないだけ
  - **実況のタイプ相性**は、自分のポケモンなら登録したすがた（ヒスイバクフーン＝ほのお/ゴースト）で計算する。
    メガシンカの姿は「メッセージに出た姿の名前 → 登録したメガストーン → 1種類しか無ければそれ」の順で決める
    （X/Y を決められなければ元のタイプのまま）。
  - **相手の6匹にもすがた欄**（持ち物・技は無し）。「対戦準備中」画面でヒスイバクフーン等を見たら選ぶ。
    `team_preview.json` の `opponent_sets` に保存→相手のタイプ相性・実況プロンプトの「相手の構築」
    （「バクフーン(ヒスイ)」）・戦況DBの `match_team_sets`（side=相手）に反映。未入力なら基本のすがた
    型はパス1の最初に読む（選出入力の own_sets → 無ければ match_info.json の構築名のプリセット）。
    ⚠️ 型や構築名を入れたのがパス1の後なら、パス1（`--from-scan` でよい）をやり直すと実況に反映される
  - 型はプリセットの「名前を付けて保存」で構築ごとに保存（`own_team_presets.json` の `sets`）。
    試合ランチャーで構築名を付けた試合は、戦況DBの `match_team_sets`（1匹1行）に写る
  - **試合ごとの手順は「プリセットを読込 → 相手を入力 → 保存」だけ**。自分の6匹がプリセットと同じなら
    プリセット名がその試合の構築名になり（`renders/_record_only/<動画名>/match_info.json`）、型もDBに写る。
    ランチャーで別の構築名を付けてあれば変えない。「名前を付けて保存」は型を作った・直したときだけ
  - 保存するとき、持ち物・特性・技は図鑑DBの書き方にそろえる（全角・半角、ひらがな・カタカナの違いだけ。
    きあいのたすき→きあいのタスキ・DDラリアット→ＤＤラリアット）。図鑑DBに無い名前・持てない特性・
    覚えない技は警告が出る（保存はされる・`src/pokedb/canonical_names.py`）
  - 「保存」で型がプリセットと違えば、その試合の `team_preview.json` の `own_sets` にも保存され、
    プリセットより優先される（その試合だけ型を変えたとき用）
  - 型を写すとき、自分側の持ち物の発動で使い手が不明なもの（`actions.kind=item`・pokemon NULL）を
    持ち物の名前から埋める（同じ持ち物は1匹だけ＝アイテムクローズ。試合に出ていない子には付けない）
- パス1の「同じ--render-outへの再実行で前回素材をクリア」対象に`team_preview.json`は
  **含まれない**ため、パス1を何度再実行してもteam_preview.jsonは消えない
  （試行錯誤しながらパス1をやり直しても入力し直す必要はない）

### 試合ランチャー（2026-12-10〜・コマンドの代わりにボタンで実行）

```
venv\Scripts\python.exe scripts\match_launcher_gui.py
```

- 録画フォルダの試合一覧（勝敗・DB記録・構築・レート・選出・動画化の進み具合）から、
  DB記録（`--record-only`）・構築とレギュレーションの入力・レート読み取り・選出入力（パス0）・
  動画化（`--from-scan` のパス1）をボタンで実行する。複数の試合をまとめて予約できる
- レート: 録画の最後の結果画面（試合前→増減→試合後）を `src/analytics/rating_reader.py` が読む。
  DB記録の最後に自動で読み、スキャン済みの試合は「レート読み取り」（`scripts/read_ratings.py`・
  1本1分ほど・GPUを使わない）で後から入れられる。試合前の表示が0.1秒ほどしか出ない試合も
  あるので、パネルが出る直前は1フレームずつ読んでいる
- 構築名は選出入力のプリセット名（`data/own_team_presets.json`）。選出前の自分の6匹が未入力なら
  プリセットの6匹で補う。`renders/_record_only/<動画名>/match_info.json` に保存し、DB記録のたびに読む
- 設定（動画フォルダ・EC2のURL・音声合成エンジン・前回のレギュレーション）は
  `%USERPROFILE%\.aituber_match_launcher.json`（リポジトリの外）
- 構築名を保存すると、その構築の型（持ち物・特性・技）も戦況DBに写る。「試合の中身」の上に
  「自分 リザードン @リザードナイトＹ（もうか→ひでり）: ねっぷう / …」の形で出る
- 「試合の中身」（または一覧の行をダブルクリック）で、戦況DBに記録した試合のまとめ・ターンごとの
  行動・技の結果（例: 「インファイト（バツグン） → 相手セグレイブ 気絶 60%→0%」）を見られる。
  陣営での絞り込み・「技と気絶だけ」の表示切り替えあり
- パス1.5は「フィラー試し」（`--dry-run`・文面をログに出すだけ）と「フィラー作成」（本番）のボタンで
  回せる（2026-12-14）。persona・EC2のURLはランチャーの設定を使う
- 「ネタバレ検査」「合成（パス2）」ボタン（2026-12-14）: wsl.exe 経由で WSL の python3 を動かす
  （ffmpeg・字幕フォントが WSL 前提のため）。合成はネタバレ検査を先に回し、exit 1 なら合成しない。
  パス1.6・パス1.7・アバター合成・サムネイル・チャプターはまだコマンドで

### 音声合成エンジン（2026-11-30〜・ADR-010）

- **既定はStyle-Bert-VITS2（くれぴの声・設定E）**。パス1の前に**別のPowerShellで
  SBV2サーバーを起動したままにしておく**（モデル読み込み約3秒・VRAM約2GB）:
  ```
  C:\Users\rotat\Style-Bert-VITS2\venv\Scripts\python.exe scripts\sbv2_server.py
  ```
  `SBV2サーバー起動: http://127.0.0.1:5100` が出たら準備OK。未起動だとパス1は
  **EasyOCR等の初期化前にエラーで止まる**（途中でVOICEVOXに切り替えて声が混ざる事故を防ぐため、
  黙ってフォールバックしない）
- VOICEVOX（四国めたん）で作りたいときはパス1に `--tts voicevox` を付ける（VOICEVOXを起動）
- **パス1が使ったエンジンは `render_info.json` の `tts_engine` に記録され、パス1.5/1.6/
  `resynthesize_fillers.py` は自動で同じエンジンを使う**（2026-11-30より前の素材は記録が無い＝VOICEVOX扱い）。
  エンジンごとにWAVのサンプリングレートが違う（SBV2=44.1kHz/VOICEVOX=24kHz）ので、
  1本の動画で混ぜるとパス2が「WAVフォーマット不一致」で止まる
- 合成は1文約4秒（声色加工込み）。VOICEVOXより遅いが動画モードでは問題なし
- 声の調整（高さ・声色・話速など）は `sbv2_server.py --help` の起動オプションで変えられる。
  試聴は `scripts/sbv2_step_compare.py`
- サムネイルの「VOICEVOX：四国めたん」表記はVOICEVOX素材のときだけ出る（neutral＋SBV2は表記なし）
- **当面はアバター（四国めたんVRM）と声（くれぴ）が一致しないが了承済み**（2026-11-30・しばらく動画は
  アップロードしない）。アバター無しでパス2まで作っておき、3Dモデル完成後に
  `play_and_animate_avatar.py`で録画→`--avatar-video`付きでパス2だけやり直せばよい

### GPT-SoVITS（`--tts gsv`・2026-12-07〜・ADR-011・既定はまだsbv2）

- SBV2より滑らか（同じ305クリップでv4をLoRA学習）。WORLD後加工をやめてlibrosaで高さを上げるので
  ノイズも少ない。**既定エンジンは動画1本で通し確認するまで`sbv2`のまま**（ユーザー判断）
- **パス1ではTTSサーバーを起動しない**。`--tts gsv`のパス1は実況文とタイミングだけを
  `manifest.jsonl`に書く（`tts_pending: true`・`duration: null`・WAVなし）。OCR/YOLO/ローカルLLMと
  GPT-SoVITSが同時にVRAMに載らないようにするため（gemma2フォールバック発火時の10GB超過対策）
- ライブモード（`--input`/`--render-out`なし）で`--tts gsv`を指定すると初期化時に止まる
- パス1が終わったら、GPT-SoVITSサーバーを起動（待機約2.6GB・合成中ピーク約4.2GB）:
  ```
  C:\Users\rotat\GPT-SoVITS\GPT-SoVITS-v2pro-20250604\runtime\python.exe scripts\gsv_server.py
  ```
  `GPT-SoVITSサーバー起動: http://127.0.0.1:5200` が出たら、パス1.2を実行:
  ```
  venv\Scripts\python.exe scripts\synthesize_tts.py renders\<動画名>
  ```
  - `--dry-run`: 速さの予定だけ表示（サーバー不要）／`--force`: 合成済みも作り直す
  - 1件ごとにmanifestへ書き戻すので、途中で止まっても再実行で残りだけ合成する
  - 1文あたり音声の長さとほぼ同じ時間がかかる（約46文で約5分）
- 話す速さ（`src/output/speech_tempo.py`）: イベント別の基本値（普段1.25・開始1.2・気絶1.35等）＋
  実況文の言葉（「急所」「ばつぐん」「やった」・「！」2個以上→1.45／「ピンチ」「まずい」「……」→1.05）。
  さらに次の実況までの時間（−0.3秒）に収まらない文は上限1.45まで速くして合成し直す。
  結果は`manifest.jsonl`の`tts_speed`に残る
- パス1.5/1.6/`resynthesize_fillers.py`は`render_info.json`の`tts_engine`に従ってGPT-SoVITSを使う
  （フィラーは基本1.2・予測1.2・回収1.3＋言葉の手がかり。**尺合わせの自動早口はパス1.2だけ**）
- 出力は48kHz（SBV2=44.1kHz・VOICEVOX=24kHz）。混ぜるとパス2が止まるのは従来どおり
- 学習済みモデル・お手本・高さ等は`gsv_server.py --help`（既定: SoVITS e8＋GPT e15・
  お手本`レコーディング (28)-11.wav`・高さ×1.15・seed固定1234）
- 単体のWAVを再生機器で聴くと文頭が欠けて聞こえることがある（Bluetooth等の頭切れ）が、
  完成動画では起きない。サーバーは先頭の無音を0.2秒にそろえている
- 今後: 感情別のお手本（`docs/manual/voice-reference-recording-script.md`の録音待ち）・
  ポケモン名のアクセント辞書（OpenJTalkが「ガブリアス」を「ガブリ＋アス」に区切る）

### パス1（Windows PowerShell）

```
# ⚠️ 事前に必ず SBV2サーバー（--tts voicevox 時はVOICEVOX）を起動する（上記「音声合成エンジン」参照）
# ⚠️ 当面 --persona neutral を付ける（上記「persona」参照）
# ⚠️ 当面 --debug-prompts も付ける（下記「プロンプトのデバッグログ」参照）
venv\Scripts\python.exe src/pipeline.py --input "D:\ゲーム録画\<動画>.mp4" ^
  --end-model runs/detect/train_end_screen2/weights/best.pt ^
  --ec2-url http://<EC2のIP>:5000 --conf 0.3 --render-out renders/<動画名> --persona neutral --debug-prompts
```

（`--model`＝状態異常YOLO・`--ball-model`＝ボール数YOLOは2026-07-15より未指定がデフォルト。
状態異常はテキストOCRで代替済み、ボール数は現在パイプライン未使用。学習済みモデル自体・
指定方法は残っているので、必要になれば`--model runs/detect/train4/weights/best.pt`等を
追加するだけで復活できる）

成功確認: ログ末尾に `[レンダ] 素材出力完了: N 件`（0件なら失敗＝音声合成エンジンかBedrockの設定を確認）。
`renders/<動画名>/` に manifest.jsonl・timeline.jsonl・states.jsonl・wav/ ができる。

⚠️ **同じ--render-outへの再実行は前回素材（manifest/wav/timeline/states/fillers/scan_cache）を
自動クリアして作り直す**（RenderSinkの仕様・追記による新旧混在事故の再発防止）。

### パス1（スキャン済みの試合から・`--from-scan`・2026-12-10新設）

`--record-only`（戦況DBへの記録だけ）や通常のパス1は、出力フォルダに `scan_cache.json`
（スキャン結果）を残す。動画にしたい試合だけ、これを使ってスキャン（約20分）を飛ばして
実況生成から始められる。

```
# 解析用にまとめて回しておく（Bedrock・音声合成なし）
venv\Scripts\python.exe src/pipeline.py --input "D:\ゲーム録画\<動画>.mp4" ^
  --end-model runs/detect/train_end_screen2/weights/best.pt --conf 0.3 --game-mode champions --record-only
#   → renders/_record_only/<動画名>/ に scan_cache.json ができる

# 動画にしたい試合だけ（音声合成エンジンの起動・--ec2-url はいつものパス1と同じく必要）
venv\Scripts\python.exe src/pipeline.py --from-scan renders/_record_only/<動画名> ^
  --render-out renders/<動画名> --ec2-url http://<EC2のIP>:5000 --game-mode champions --persona neutral --debug-prompts
```

- 動画は読まない（EasyOCR/YOLOも載せない）。元動画のパスとサンプリング間隔はスキャン側の
  `render_info.json` から引き継ぐ。timeline.jsonl・states.jsonl はスキャン側からコピーされる
- `--render-out` は `--from-scan` と**別のフォルダ**にする（同じだと起動時のクリアでスキャン結果が
  消えるのでエラーで止める）
- 戦況DBは書き換えない（スキャンした時点で記録済み）
- **パス0（team_preview.json）は `--from-scan` の前ならいつでもよい**（スキャンの後でも反映される。
  `renders/<動画名>/team_preview.json` に置く）
- ⚠️ スキャン結果は**スキャンした時点のコード**の解析結果。OCR・技ログ・ターン検出など解析側を
  直したときは、スキャンからやり直す（`--record-only` か通常のパス1）
- 途中で止めたスキャンは `scan_cache.json` を残さない（不完全な結果で動画を作らない）
- 成功確認は通常のパス1と同じ（`[レンダ] 素材出力完了: N 件`）。以降のパス1.2/1.5/1.6/2も同じ

### パス1.5（Windows・パス1と同じ音声合成エンジンを起動しておく）

```
# ⚠️ --persona はパス1と必ず同じ値にする（当面 neutral）
# まず --dry-run でフィラー文面を確認（VOICEVOX不要・fillers.jsonlは書かれない）
venv\Scripts\python.exe scripts\generate_gap_commentary.py renders\<動画名> --ec2-url http://<EC2のIP>:5000 --persona neutral --dry-run
# 文面OKなら --dry-run を外して本実行（これでfillers.jsonlが書かれる）
venv\Scripts\python.exe scripts\generate_gap_commentary.py renders\<動画名> --ec2-url http://<EC2のIP>:5000 --persona neutral
```

⚠️ dry-runは**ファイルに書き込まない**。「実行した」と思ってもfillers.jsonlの
タイムスタンプが古いままなら、それはdry-runだった可能性が高い。
⚠️ Bedrock生成は毎回ガチャ。dry-runで見た文面と本実行の文面は別物になる。

### パス1.6（予測→回収・Windows・パス1と同じ音声合成エンジンを起動しておく・任意・2026-08-21新設）

```
# まず --dry-run で予測・回収の文面を確認（VOICEVOX不要・predictions.jsonlは書かれない）
venv\Scripts\python.exe scripts\generate_predictions.py renders\<動画名> --ec2-url http://<EC2のIP>:5000 --persona neutral --dry-run
# 文面OKなら --dry-run を外して本実行
venv\Scripts\python.exe scripts\generate_predictions.py renders\<動画名> --ec2-url http://<EC2のIP>:5000 --persona neutral
```

- 材料（場のコンディションを確立した技）が無い試合は「予測ポイントなし」で0件のまま
  正常終了する（空の`predictions.jsonl`が書かれる）。毎回何かが生成されるとは限らない
- **選出予想（2026-08-24新設）**: パス0で`team_preview.json`（相手の構築）を保存済みなら、
  条件系予測とは無関係に「相手のリード予想→battle_startで回収」も自動生成される
  （相手の構築が無ければこちらは0件のまま・条件系予測には影響しない）
- `--persona`はパス1・パス1.5と同じ値にすること
- 未実行でも`predictions.jsonl`が存在しなければパス2は従来通り動く（省略可能な機能）

### パス1.7（実況内容の重複確認・改善・任意・WSL+Windows・2026-09-06新設）

専用の自動検出スクリプトは無い。manifest.jsonl／fillers.jsonl／predictions.jsonlを
時刻順にマージして目視し、フィラーが直前の本編実況（数十秒以内）を同じ出来事の
言い直しになっていないか確認するステップ。

```bash
# WSL: 3つのjsonlを時刻順にマージして表示
python3 - <<'EOF'
import json
from pathlib import Path

rd = Path("renders/<動画名>")

def load(name, kind):
    p = rd / name
    rows = []
    if not p.exists():
        return rows
    with p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            t = d.get("event_time", d.get("time"))
            text = d.get("commentary") or d.get("text") or ""
            rows.append((t, kind, d.get("event_type", ""), text))
    return rows

all_rows = load("manifest.jsonl", "本編") + load("fillers.jsonl", "フィラー") + load("predictions.jsonl", "予測")
all_rows = [r for r in all_rows if r[0] is not None]
all_rows.sort(key=lambda r: r[0])

for t, kind, etype, text in all_rows:
    m, s = divmod(int(t), 60)
    print(f"{m:02d}分{s:02d}秒 [{kind}/{etype}] {text}")
EOF
```

- 目安: 30秒以内・同じ技名/状態への言及が本編とフィラーで重なっていないか目視
- 見つかったら、フィラーの文言を「起きた出来事の再説明」から「そこまでの展開の解釈・
  今後への期待・感情」に寄せて書き換える（断定禁止ルールは無変更）
- 書き換えた文言は`scripts/resynthesize_fillers.py`（2026-09-06新設）でVOICEVOXに
  再投入し、WAVも同時に更新する。Bedrockは呼ばないので追加課金なし:
  ```powershell
  # Windows PowerShell・VOICEVOX起動必須（1行で書くのが確実。複数行にする場合は
  # 継続記号がバッククォート` （cmdの^ではない）で、行末に余計な空白を入れないこと）
  venv\Scripts\python.exe scripts\resynthesize_fillers.py renders\<動画名> --edit "SEQ=新しい文言" --edit "SEQ=新しい文言"
  ```
- ⚠️ **fillers.jsonlの`commentary`だけをテキストエディタで直接書き換えないこと**。
  字幕は`commentary`フィールドをそのまま使う（`render_commentary_video.py`のASS生成）
  ため、対応するWAVの音声内容とズレる。必ず`resynthesize_fillers.py`で音声も同時に
  更新すること
- 文言を直したら**ネタバレ検査（次項）を必ずやり直す**こと

### ネタバレ検査（WSL・パス2の前に必ず実行）

```
python3 scripts/check_spoilers.py renders/<動画名>
```

- **exit 0＝技名先読みなし** / **exit 1＝要確認フラグあり**（⚠️付きで該当フィラーと
  「画面に映る時刻」が表示される）
- フラグが出たら目視確認のうえ fillers.jsonl を修正（下記「ネタバレの直し方」）→再度実行
- あわせて表示されるタイムラインを流し読みし、技名以外の先取り
  （気絶・勝敗・登場していないポケモンへの言及）がないか目視する

### パス2（WSL）

```
python3 scripts/render_commentary_video.py renders/<動画名> --dry-run   # スケジュール確認のみ
python3 scripts/render_commentary_video.py renders/<動画名> --layout biim  # Biim風合成（推奨）
python3 scripts/render_commentary_video.py renders/<動画名>              # 音声のみ合成（plain・映像再エンコなし）
```

### アバター合成（v2c・方式A=VMC録画ワイプ・任意）

0. **【初回のみ】音声ルーティングを一度だけ設定**: wav再生専用のアプリを1つ決めて、
   Windowsの音量ミキサー（アプリごとの出力先）でそのアプリの出力を「CABLE Input」に
   設定する。**この設定はアプリ単位で記憶される**ため、動画ごとにフォルダが変わっても
   毎回の切り替え・戻し作業は不要（普段使いの他アプリは既定デバイスのまま触らない）
1. パス2を一度実行して `renders/<動画名>/commentary_track.wav` を得る
2. Windows: VMC＋3Dモデルを起動（背景グリーン単色）。リップシンク入力はCABLE Output
   （手順0で設定した仮想ケーブルの出口）を選択
3. **OBS録画を先に開始→`scripts\play_commentary_track.bat <動画名>` でWAVを頭から再生**
   （録画開始から再生開始までの秒数をメモ=offset。バッチはrenders配下の同名ファイルを
   毎回自動解決するので手でフォルダを探さなくてよい）
   - **【任意・実験的】表情連動させる場合**（改善ロードマップ③）: 上記バッチの代わりに
     `venv\Scripts\python.exe scripts\play_and_animate_avatar.py <動画名> --osc-port 39540`
     を使う（`pip install python-osc`が事前に必要）。WAV再生に合わせてVMCへOSCで表情
     ブレンドシェイプを送る（faint=自分が倒れたら哀しい/相手を倒したら嬉しい・
     battle_end=勝敗で喜び/哀しみ・battle_start=楽しそう。⚠️2026-07-30に発見した
     faint統合バグ（faintイベントが次のmove_usedに統合される際にfaint_sideが
     manifest.jsonlへ引き継がれず表情が発火しなかった）は同日中に修正済み）。
     **2026-08-01追加**: move_single/move_used/switchも実況テキストのキーワードから
     Fun/Sorrowを推定して反応するようになった（技1つ1つに表情がつく）。
     **2026-08-01モーション拡張**（実機未検証・角度は次回録画で調整予定）: 待機モーションは
     Spine単発のスウェイから、Spine+Chestの2ボーン×主周期/副周期を重ねたレイヤードサイン
     （呼吸っぽい揺れ・`--no-sway`で無効化可）に拡張。加えてHeadへ数秒〜十数秒おきに
     ランダムな軽い仕草（首かしげ等）を挟み、長い無反応区間の単調さを崩す
     （`--no-idle-gestures`で無効化可）。
     **2026-08-03ポーズ統合 → 場面別ポーズ分岐 2026-08-15**: 表情が変わった瞬間の
     リアクションは、`explore_avatar_poses.py`（＋`pose_tuner_gui.py`）で実機検証済みの
     ポーズへSLERP遷移→保持→idle_downへ戻す動作に統合。同じ表情でも発生場面
     （`_pose_variant_key`）でポーズを変える設計に拡張済み: Joy=`victory_arms_up`
     （battle_end＝試合の勝敗が決まった瞬間のみ）/`fist_pump_right`（faint＝1匹倒す度の
     軽いガッツポーズ）・Sorrow=`bow_apologetic`（自分が倒された時）/`thinking_chin`
     （sentiment＝ピンチ等の実況キーワード反応）・Fun=`head_tilt_curious`（sentiment）/
     `lean_back_confident`（battle_start＝対戦開始の意気込み）。これで元々未使用だった
     `fist_pump_right`/`thinking_chin`/`lean_back_confident`の3ポーズも全て稼働＋
     腕を大きく振り上げる`victory_arms_up`の発火頻度も下がる（`--avatar-crop`から
     はみ出しやすい問題の緩和にもなる。上記地雷リスト参照）。マッピング外の表情は
     Neckの標準うなずきにフォールバック。ポーズ再生中は該当ボーンを常時スウェイ/
     ランダム仕草から一時除外（`_suspend_bones`/`_resume_bones`）して競合を防ぐ。
     **事前にVMCの設定画面でReceiver（39540 or 39541）の「有効化」チェックボックスを
     ONにしておくこと**（デフォルトOFF・OFFのままだと表情が一切変わらない＝実機で
     確認済みの地雷）。schedule.jsonが必要なので先に`render_commentary_video.py <動画名>
     --dry-run`を実行しておく。表情マッピングは`scripts/play_and_animate_avatar.py`の
     `_EVENT_EXPRESSION`/`_FAINT_EXPRESSION`/`_BATTLE_RESULT_EXPRESSION`/
     `_POSITIVE_KEYWORDS`/`_NEGATIVE_KEYWORDS`/`_POSE_VARIANTS`/`_pose_variant_key`を、
     モーションは`_IDLE_BONES`/`_NOD_*`/`_GESTURE_*`/`play_pose_reaction`を参照。
     - **手順は「スクリプト起動→OBS録画→Enter」の順**（2026-07-30変更・T-pose対策後）:
       ①スクリプトを起動すると即座に腕を下ろした初期姿勢をOSC送信→
       ②「録画が始まったらEnterを押してください」の表示を待ってここでOBS録画を開始→
       ③録画開始後にEnterを押す（この瞬間からWAV再生・表情連動が始まる）。
       録画開始前にTポーズが解消されるため、**録画にTポーズが一切映り込まない**
       （旧手順「録画→スクリプト実行」だと録画開始直後の一瞬Tポーズが映っていた）。
       この順序なら録画開始がWAV再生開始より確実に先になるので、下記
       `--avatar-offset`は0固定でよい（目視で秒数を計る必要がなくなった）
4. 合成: `python3 scripts/render_commentary_video.py renders/<動画名> --layout biim --avatar-video <録画mp4> --avatar-offset <秒> --avatar-crop <w:h:x:y> --avatar-width <px> --avatar-x-shift <px> --avatar-y-shift <px>`
   - 右下344px幅にクロマキー合成（`--avatar-width`/`--avatar-chroma`で調整可）
   - `--avatar-crop`（任意）: 全身録画から上半身だけを切り出してから拡大する
     （例 `"300:480:810:230"`＝顔・肩まわり）。全身のまま縮小すると人物が極小になるため、
     バストアップで見せたい場合は指定推奨
   - `--avatar-x-shift`/`--avatar-y-shift`（2026-08-15新設・既定0）: 右下固定位置からの
     追加オフセット（x正=右へ・y正=下へ、画面外にはみ出た分は見えなくなる）。
     `--avatar-width`を大きくすると右下固定のままでは戦況パネルの大部分が隠れるため、
     人物の下半身側を画面外に追い出してパネルを見せる範囲を調整する用途
   - **2026-08-15実績値（四国めたん公式VRM・1920x1080）**: `--avatar-crop "663:765:631:314"
     --avatar-width 700 --avatar-x-shift 80 --avatar-y-shift 250`。相手の場は完全に見え、
     自分の場の2匹目（下側）のHP/技だけ隠れる状態で確定（ユーザー承認・支障が出たら再調整）
   - クロマキーは類似度0.25＋`despill`（緑かぶり除去）がデフォルト。それでも縁が残る場合は
     `--avatar-chroma`と合わせて類似度をさらに上げる
   - アバター録画が動画より短い場合は最終フレームで静止（正常動作）
   - **offsetは0以上のみ**（録画を先に始める運用で統一）。詳細: `docs/design/v2c-avatar-design.md`

### サムネイル自動生成（改善ロードマップ⑥・任意・WSL）

パス1の素材（manifest.jsonl・states.jsonl）から「盛り上がった瞬間」
（battle_end > faint(KO) > HP急変の優先度・battle_endは既定で結果ネタバレ防止のため
除外）を機械的に選び、元動画の該当フレームにテキストを焼き込んだサムネイルPNGを
出力する。パス2とは独立（動画本体の合成をやり直さなくてもサムネイルだけ再生成できる）。

**2026-08-15確定運用**: オプション無指定（`--avatar-video`だけ指定）で
固定タイトルロゴ「ポケモンダブルバトル／AI自動実況」・アバターは上半身まで大きく
（scale 0.62）・persona=neutralがデフォルトになる
（`main()`のargparse既定値として組み込み済み。ユーザー承認済みの標準仕様）。

**⚠️2026-09-07訂正**: 上記に「構築アイコン無しがデフォルト」と書いていたが誤り。
`--no-roster-icons`は`action="store_true"`（指定しない限りアイコン**あり**）が
実装の既定値で、2026-08-26のteam_previewロスターアイコン機能追加時にこの本文の
更新が漏れていたと判明。オプション無指定なら**構築アイコンは表示される**のが
現在の実際の挙動（`renders/2026-09-06_21-31-02/thumbnail.png`で実機確認・
ユーザーがこのアイコンあり仕様を再承認済み）。アイコン無しにしたい場合のみ
`--no-roster-icons`を明示的に付けること。

```
# 標準運用（2026-08-15〜）: --avatar-videoだけ指定すればOK
python3 scripts/generate_thumbnail.py renders/<動画名> --avatar-video "<録画mp4>"

# 自動選択された実況テキストを使いたい場合（旧来の挙動）は--labelを未指定にせず
# 明示的にNone相当を指定できないため、選ばれたテキストを目視で確認して--labelに渡す
python3 scripts/generate_thumbnail.py renders/<動画名> --time 230.5 --label "きめ台詞！"  # 手動指定
```

- 出力: `renders/<動画名>/thumbnail.png`（`--out`で変更可）
- 元動画パスは`render_info.json`から自動解決（D:\...→/mnt/d/...変換込み）。`--video`で上書き可
- HP急変の検出閾値（既定30pt）は`--hp-swing-threshold`で調整可
- 自動選択が微妙な場合は`--time`/`--label`で手動指定するのが手っ取り早い
- `--big-logo-text`に改行(`\n`)を含めると、その位置で必ず折り返される
  （英数字混じりの短いテキストだと自動折り返しが"AI"のような単語の途中で
  割れることがあるため。既定値`$'ポケモンダブルバトル\nAI自動実況'`もこの対策込み）
- `--avatar-crop`/`--avatar-face-scale`（既定`"663:765:631:314"`/`0.62`）はアバター顔用の
  クロップ・拡大率。動画合成（`render_commentary_video.py --avatar-crop`）と同じ実績値を
  流用しているが、こちらは体まで大きく見せる用途なのでscaleは合成側より大きめ。
  モデルが変わったら合成側と同様に再計測すること

## YouTubeチャプター自動生成（2026-08-16新設・任意・WSL）

パス1の素材（manifest.jsonl）からターンの切り替わり・試合開始・決着のタイミングを拾い、
YouTube概要欄にそのまま貼れるチャプターリストをテキスト出力する。動画本体には無関係
（読み取り専用）なので、パス2より後ならいつでも実行できる。

```
python3 scripts/generate_chapters.py renders/<動画名>
```

- 出力: `renders/<動画名>/chapters.txt`（`--out`で変更可）。標準出力にも表示
- ラベルは「オープニング／試合開始／ターンN／決着」のみで**内容（誰が倒れた・勝敗）は
  含めない**（チャプターは視聴前の概要欄で見えてしまうため、これ以上書くと本編以上の
  ネタバレになる）
- チャプター間隔はYouTube仕様の最低10秒を既定にしている（`--min-gap`で調整可）。
  最低3チャプター無いとYouTube側でチャプター機能が有効化されない点に注意

## プレイヤーの吹き出し（v2d・2026-08-16新設・任意・WSL）

AIの実況ミス（NG）をそのまま茶番のネタにする演出。プレイヤー本人（文字のみ出演）が
「それ違うよ〜」のようにツッコむ吹き出しを画面に焼き込む。ボイロ実況的な「掛け合い」を
台本無しで実現する方向性の一部（[[project_video_first_policy]]参照）。LLMには**書かせない**
（本人の生の言葉としての強みを残すため）。

1. NGチェック（`review_checklist.md`）で見つけた間違いのうち、面白い/分かりやすいものを
   厳選し、`renders/<動画名>/bubbles.jsonl` に1行1件で書く:
   ```
   {"time": 275.8, "text": "あれ、それペリッパーじゃなくてブリジュラス狙ってたんじゃ…？"}
   ```
   `duration`（省略可・既定4.5秒）で表示秒数を調整できる。全部のNGに付けると煩いので
   **厳選する**こと
2. パス2（`render_commentary_video.py`）を通常どおり実行するだけ。`bubbles.jsonl`が
   あれば**自動で検出・合成**される（fillers.jsonlと同じ「無ければ何も起きない」方式・
   専用CLIフラグは無い）
3. 見た目は`scripts/render_bubble_overlay.py`の`draw_speech_bubble`が描画（暖色クリーム地＋
   オレンジ枠の吹き出し・「トレーナー」ラベル・左上配置）。ゲーム画面の寒色（シアン枠）・
   戦況パネルとはっきり区別し「AIとは別の声が割り込んでいる」印象を狙った配色。
   絵文字は字幕と同じフォント（meiryo太字）で豆腐化するので本文に使わないこと
4. 単体で見た目だけ試したい場合:
   ```
   python3 scripts/render_bubble_overlay.py --frame <1920x1080のPNG> --text "好きな文言" --out preview.png
   ```

## 合成後の検証チェックリスト（必ずやる）

1. **スケジュール確認**: `renders/<動画名>/schedule.json` の `scheduled` を時刻順に見る。
   `fillers_dropped` は正常動作（収まらないフィラーの安全破棄）なので気にしない
2. **フレーム目視**: `ffmpeg -y -ss <秒> -i <出力mp4> -frames:v 1 frame.png` で
   字幕表示中・パネル更新後のフレームを2〜3枚抽出し、Readで目視
   （字幕のはみ出し・パネルのHP/技がゲーム画面内の表示と一致するか）
3. **音声配置の確認（任意）**: `ffmpeg -ss <秒> -t 4 -i <mp4> -map 0:a -af volumedetect -f null -`
   で実況区間（-25dB前後）と無言区間（元動画が無音なら-91dB）を比較

品質目安: 発話カバレッジ40〜50%・最長無言60秒未満・ネタバレゼロ・字幕はみ出しゼロ。

## ネタバレが見つかったときの直し方

fillers.jsonl を直接編集してパス2を再実行する（音声再合成は不要）:
- **時刻をずらす**: 該当行の `event_time` を、言及している出来事より後のギャップ内へ移動
- **消す**: 行ごと削除（内容が事実誤りの場合はこれ。テキスト編集はWAVと不一致になるので不可）
- ずらした先でイベント実況と物理的にかぶる場合、fit_fillersが自動破棄する（それでOK）

多層防御が入っているので手修正が必要なのは稀:
①ギャップを📺時刻で分割（区間内先読みの構造対策）②プロンプトの時系列交互形式
③fit_fillersの12秒超シフト破棄（先読みフィラーはイベントと衝突しやすく自動で落ちる）

## 地雷リスト（全部実際に踏んだもの・回避必須）

| 地雷 | 症状 | 回避/対処 |
|------|------|-----------|
| `--tts gsv`でパス1.2を飛ばした | パス1.5/1.6/パス2が「音声合成待ちの実況が N 件あります」で止まる（2026-12-07〜） | `synthesize_tts.py`を実行してから再実行（`render_commentary_video.load_manifest`が`tts_pending`を検出して止める＝音声の長さが無いとフィラー配置も合成もできないため） |
| VOICEVOX未起動でパス1/1.5 | 素材0件（Bedrock代だけ消える） | 実行前に必ず起動。パス1はログ末尾のレンダサマリーで検知。SBV2（既定）は未起動ならパス1が初期化時点でエラー停止する（2026-11-30〜） |
| server.py変更後の未デプロイ/未再起動 | `/api/script` 404 | WinSCPで転送→`sudo systemctl restart pokemon-api`（gunicornは自動リロードしない） |
| Bedrock read_timeout | `/api/script` 504 | vision=5秒/script=60秒に分離済み（`bedrock_script`）。scriptを重くしたら`BEDROCK_SCRIPT_TIMEOUT_SEC`を見直す。2026-07-22〜: `/api/script`は無言区間1つ分だけを処理する設計になり1リクエストあたりの生成量が減ったため、gunicorn worker timeout（30秒）に抵触するリスクはむしろ下がった |
| ffmpeg 4.2（WSL）のamix | `Option 'normalize' not found` | normalize不使用の互換実装済み（1/2スケールをvolume=2補償＋トラック同尺パディング）。**この構造を変えないこと** |
| ASSの日本語折り返し | 字幕が帯からはみ出す | libassはスペース基準で日本語に効かない→`_wrap_jp`が手動\N挿入（禁則処理付き）。フォントサイズ変更時は`_SUBTITLE_WRAP_CHARS`も連動して変えること |
| 日本語フォント | 字幕が豆腐/英字 | WSLにフォント不要。`fontsdir=/mnt/c/Windows/Fonts`のmeiryoを参照している |
| renders/のcommit | 数GBのmp4がリポジトリに入る | .gitignore済み。**外さないこと** |
| states.jsonlが無い旧素材 | 戦況パネルが出ない | パス1の再実行が必要（timeline/statesは新パス1からのみ生成） |
| モックアップ/日報の実フレーム | 対戦相手のトレーナー名が映る | publicリポジトリに載せてよいかはユーザー判断（2026-07-14に確認済み・現方針は許容）。**YouTube公開動画も同じ方針で画面表示は許容**（2026-08-15確認） |
| 実況テキストが相手トレーナー名をそのまま読み上げる懸念 | 動画は公開されるため、音声で個人特定できる名前を読み上げると画面表示より踏み込んだ形になる | **2026-08-15対策済み**: vision/script両プロンプト（`server.py`）に「トレーナー名（画面のIDやハンドルネーム）をそのまま呼ばない・「相手」「お相手」等でぼかす」指示を追加。画面表示自体は上記行の方針どおり許容、実況の読み上げだけを避ける |
| アバター全身録画をそのまま縮小 | 344px枠内で人物が極小・Tポーズの腕が窮屈 | `--avatar-crop`で上半身だけ切り出してから拡大する。**クロップ範囲の決め方**: 収録した生の録画（グリーンバック）から1フレーム抽出し、Pythonで緑以外のピクセルのbounding boxを検出すると人物の実座標が分かる（`PIL`+`numpy`で`is_green = (g>150)&(r<100)&(b<100)`の否定領域を`np.where`）。2026-07-30収録（`HairSample_Female.vrm`・1920x1080・全身がx760-1161/y273-1079に収まっていた）では`--avatar-crop "300:480:810:230"`（過去動画の実績値）でバストアップになり、これがそのまま流用できることを確認済み。**モデルが変わったら同じ手順で再計測すること**（2026-08-15に四国めたん公式VRMへ切り替え済み・新しい実績値は`--avatar-crop "663:765:631:314"`。[[domain_shikoku_metan_appearance]]参照＝ピンク髪メイド服で合っている） |
| `--avatar-width`を大きくすると戦況パネルが隠れる | 700px等に拡大すると右下固定位置のままでは戦況パネル（HP/技ログ）の大部分がアバターの下に隠れる（2026-08-15実機発見） | `--avatar-x-shift`/`--avatar-y-shift`（2026-08-15新設）で右下固定位置から追加オフセットし、人物の下半身側を画面外に追い出してパネルの見える範囲を確保する。実績値は上記「アバター合成」節を参照 |
| バストアップ用クロップだと`victory_arms_up`（バンザイ）で腕が枠外に見切れる | 静止時のbounding boxだけでクロップを決めると、腕を斜め上55°まで振り上げるポーズ（Joy表情の一部・`play_and_animate_avatar.py`の`_POSE_VARIANTS`参照）で肩から上・左右にはみ出す（2026-08-15発見） | **クロップ計測はidle姿勢の1フレームだけでなく、`explore_avatar_poses.py --pose victory_arms_up`を実機で再生させた状態のフレームでも行い、両方のbounding boxを包含する範囲に広げること**（UIや情報表示に被ってもよい前提で許容）。2026-08-15対応: `victory_arms_up`の発火頻度自体もJoy表情の"default"（battle_end＝試合の勝敗が決まった瞬間のみ）に絞り、1匹倒す度の"faint"variantは腕をあまり広げない`fist_pump_right`に変更済み（クロップを広げる対応との合わせ技） |
| `--device`に数値インデックスを渡してもsounddeviceが認識しない | `play_and_animate_avatar.py --device 7`のように番号を渡すとエラー、または無関係のデバイスが選ばれる | sounddeviceは`device`引数が文字列だと**名前の部分一致検索**になり、数字文字列を渡しても数値インデックスとしては解釈されない。2026-07-30に対策済み: 数字文字列なら自動でintにキャストするよう`play_and_animate_avatar.py`を修正。デバイス一覧は`python -c "import sounddevice as sd; print(sd.query_devices())"`で確認し、CABLE Input側のMME/WASAPI版インデックスを指定する |
| `play_and_animate_avatar.py`実行中にCtrl+Cで中断できない | 再生を途中で止めたくても効かない | `sd.wait()`のブロッキング待ちがWindowsだとシグナルを拾えないことがある。2026-07-30に対策済み: `sd.get_stream().active`をポーリングするループ＋`KeyboardInterrupt`ハンドリングに変更（`sd.stop()`で即座に再生停止） |
| VMCがリップシンク中にフリーズする | 表情もリップシンクも反応しなくなる | 2026-07-30に実機で1回発生・VMC再起動で解消。再現条件は不明のため、フリーズしたらまず再起動を試す |
| ダブルバトルで相手の2匹目が戦況パネルから消える | 一度検出された後、1フレームOCR不検出で即座に場から降ろされ二度と戻らない（`BattleStateTracker`の`quick_threshold=1`が原因） | **2026-07-30時点で未修正**（緩めると「交代直後に旧ポケモンが残り続ける」という別の既知バグが再発するリスクがあり慎重な調整が必要）。当面は戦況パネルの2匹目表示が抜けることがあると認識し、実況（manifest.jsonl）自体はボール数ロジックで気絶を把握できているので実況内容への影響は限定的 |
| VMCがトラッキングデバイス無しでT-poseのまま | 腕を横に伸ばした初期姿勢で録画されてしまう | **2026-07-30に対策済み**: `/VMC/Ext/Bone/Pos`でLeftUpperArm/RightUpperArmにZ軸回転（80°・右は符号反転）を送ると腕が下がることを実機確認（`scripts/test_vmc_pose.py`で角度検証）。`play_and_animate_avatar.py`が再生開始前に自動送信する（`send_idle_pose`）。指先が服にわずかに埋まるが上半身のみ表示のため実害なしと判断。モデルが変わったら角度の再検証が必要な可能性あり（`_IDLE_POSE_DEG`/`_IDLE_POSE_AXIS`） |
| クロマキーのデフォルト設定（類似度0.15） | 輪郭に緑フリンジが残る | 類似度0.25＋`despill`をデフォルト化済み（2026-07-15）。まだ残るなら類似度をさらに上げる |
| 音声ルーティングを毎回手動切替 | 録画前後の切替が面倒・戻し忘れ | wav再生専用アプリを1つ決めて出力先を一度だけCABLE Inputに設定（アプリ単位で記憶される）。`scripts/play_commentary_track.bat <動画名>`でフォルダ解決も自動化 |
| 実況文中の絵文字（💦💕等の絵文字ブロック文字） | 字幕が豆腐（□）化。ffmpegログに`Glyph 0x1F4A6 not found`等が出る | Meiryoに絵文字グリフが無いのが原因。♪♡等の記号（Miscellaneous Symbolsブロック・U+2600-27BF）は問題なし。**fillers.jsonlだけでなくmanifest.jsonl（通常のイベント実況）にも出る**（2026-07-29確認）。パス1無課金検証（サンプリング25本）で83件と想定より頻発すると判明したため、**2026-08-12に生成時点での自動除去に対策済み**: `pipeline.py`の`_clean_commentary`が正規表現`[\U0001F300-\U0001FAFF]`で全commentary（Bedrock/Phi-3どちらの経路も）から自動除去する。以降は基本的に手動除去は不要のはずだが、仕上げ確認のフレーム目視は念のため継続すること（`_clean_commentary`を通らない経路や新しい絵文字レンジが漏れる可能性に備える） |
| 実況文中の生コード片・HTMLタグ漏れ（\`\`\`python...\`\`\`・`</span>`等） | 字幕・音声にコードやマークアップがそのまま混入。VOICEVOXが記号ごと読み上げる形になる | Phi-3が稀にプロンプト内の説明例（コードブロック）やHTML風タグをそのまま出力することがある（パス1無課金検証で発見・2026-08-12確認）。**2026-08-12に生成時点での自動除去に対策済み**: `_clean_commentary`が`\`\`\``以降を切り捨て＋正規表現`<[^>]*>`でHTMLタグ風の文字列を除去する。絵文字対策と同じ関数内の処理なので経路も同じ |
| 末尾実況の映像はみ出し（battle_endが動画終端間際に発火） | 締めの実況が映像なし（黒画面/プレイヤー依存）で流れる（20-14-17で6.6秒・08-15-22で2.4秒実発生） | **biimは2026-07-30から自動対応**: 実況トラックが動画長を超えると最終フレーム静止で映像を延長（`tpad=stop_mode=clone`・字幕描画の前段なので延長区間でも字幕は時刻通り）。plainは映像コピーのため非対応（警告のみ） |
| Bedrockの保留・困惑応答（「データが矛盾していて実況できません」等） | 言い訳文がそのまま実況としてmanifest.jsonlに入り合成される（07-00-19で2件・08-15-22で4件実発生。原因はロスターバグ・同名ミラー混乱・試合間空データ等ケースごとにバラバラ） | **2026-07-30に恒久対策済み**: `pipeline.py`の`_replace_glitch_commentary`がVOICEVOX合成前にキーワード検出（矛盾・ちぐはぐ・モヤモヤ等=`_GLITCH_CAUSE_KEYWORDS`）し、くれぴ口調の「AIグリッチ」定型文（`_GLITCH_TEMPLATES`3種×原因4種）に差し替える。manifest.jsonlに問題テキストは書き込まれない。**新しい言い回しの保留応答を見つけたら`_GLITCH_CAUSE_KEYWORDS`にキーワードを追加すること**（仕上げ確認でmanifest/fillersのcommentaryを目視） |
| バトル開始前（「対戦準備中」画面）でmove_usedが誤発火し技/ポケモン名を捏造 | ロスター未確定（情報収集中）の空contextでLLMが辻褄合わせの技名・ポケモン名を作文する（パス1無課金検証で3件実発生・2026-08-12発見） | **2026-08-12に恒久対策済み**: 「対戦準備中」画面の各プレイヤー準備完了ステータス「待機中」が`BattlePhaseClassifier._COMM_RE`の`^待機中$`枝（本来「通信待機中」のOCR誤読対策）に誤一致→communicationフェーズ誤判定→入場演出への遷移でmove_usedが誤発火していたと実OCRで特定。`elif prev == "communication" and curr not in (...)`に`self._battle_started`ガードを追加し、battle_start（初回command_select）より前の誤発火のみをピンポイントで抑制（試合中の正当な発火には無影響） |
| VMCのOSC表情操作（`play_and_animate_avatar.py`）が無反応 | OSCメッセージを送っても表情が一切変わらない | VMCの設定画面でReceiver（39540/39541）のポート番号は入っていても、**「有効化」チェックボックスがデフォルトOFFだと外部OSC入力が反映されない**（2026-07-30に実機で確認・チェックを入れたら即動作した）。必ずONにしてから実行すること |
| switch/move_used実況のタイミングずれ（1テンポ前の交代を今起きたかのように実況） | 「ブリジュラスへの交代だ！」（実際はペリッパー再登場）等、直前の別の交代・技を現在形で実況する（実機2026-08-14_20-46-44の#11/#14/#18） | **2026-08-15に恒久対策済み（後付け生成モードのみ＋プロンプト改善は両モード）**: 原因は2つ。①switchイベントは faint→switch_select 遷移＝**交代選択画面の時点**で発火し、「ゆけっ!」メッセージ（実際の交代先）は数秒後に出るため、LLMが直前の交代で穴埋めしていた。②move_usedは通信終了＝**ターン冒頭（技がまだ出ていない時点）**で発火するのに、event_hintが「今ターンで使われた技を実況」だったため前ターンの技ログを現在形で語っていた。対策=(a)後付け生成時に繰り出しメッセージ履歴（`_sendout_history`・`_note_sendout`で全動画分蓄積）から実際の交代先を逆引きし`switch_focus`として注入（switchはevent_hint差し替え・move_usedは状況行）(b)move_usedのevent_hintを「新しいターンの攻防が始まる場面・戦況全体を実況・過去の技や交代を実況し直さない」に変更。**server.py変更を含むためEC2再デプロイが必要**。manifest.jsonlのcontextに`switch_focus`が出ていれば動作している |
| 気絶イベントの実況未検出（トラッカーは把握しているのに実況されない） | 「たおれた」メッセージやHP0を正しく検出しているのに、faint実況が生成されない（実機2026-08-14_20-46-44で4件: ライチュウ/メタグロス/コノヨザル/ペリッパー。ミロカロスだけ実況された） | **2026-08-15に恒久対策済み**。原因は4系統の複合: ①faintイベント時に`_track_new_faints`が現在の全気絶を「実況済み」登録→未実況の気絶が封印（ライチュウ）②保留faint（move_used統合待ち）が75秒タイムアウト前のturn_startで持ち越され、次ターンのmove_usedに統合されて47秒遅れ＋交代と混同（メタグロス=#14の混乱実況）③連続faintで保留が上書き消滅（コノヨザル）④battle_end時に保留が未フラッシュのまま消滅（ペリッパー）。対策: 実況済み登録をdiff限定化＋turn_start/battle_end/新faint検知時に保留を必ずフラッシュ（event_time=検知時刻なので配置は正確）＋合成faintを自分側にも拡張（従来は相手側のみ）。pipeline.py側のみ=EC2デプロイ不要（faint_focus文言の微修正のみserver.py） |
| move_singleの技の対象（方向）誤認 | 「インファイトがオオニューラへ！」等、実際と違うポケモンを対象として実況する（実機2026-08-14_20-46-44で7件・最頻NG） | **2026-08-15に恒久対策済み（後付け生成モードのみ）**: move_singleは技テキスト検出の瞬間に発火するが、対象の証拠（HP減少・状態異常メッセージ・まもる成功）は数秒〜20秒後に出るため、LLMが場のポケモンから対象を推測して外していた。後付け生成時に「技の直後〜次イベントまでの観測」（`_panel_state_history`のHP/状態異常差分＋`_protect_history`のまもる成功メッセージ）から対象を逆引きし、`move_target_hint`としてプロンプト注入する（観測に厳密に従う指示付き・観測ゼロなら従来の「断定しない」安全策に委ねる）。**server.py変更を含むためEC2再デプロイが必要**。manifest.jsonlのcontextに`move_target_hint`が出ていれば動作している。実データドライランでNG7件中3件を確実修正・残りは断定回避へ倒れることを確認済み。**2026-08-16追加**: 上記は「技の直後の事後観測」のみに頼っており、つるぎのまい等の自分対象の変化技・範囲技（相手全体対象）は観測が原理的に薄い/存在しないため誤爆が残っていた。`moves`テーブルに`target`列（PokeAPI由来・`fetch_move_targets`でbackfill）を追加し、「技そのものの対象範囲」（自分自身/相手全体/自分の場等）という事後観測と独立した事実を`move_range_hint`として`_dispatch_move_commentary`/`_process_event`の両方でbattle_contextに配線→`_compute_move_target_hint`が観測より最優先で合流させる。単体対象（相手単体等）は既存の断定回避指示と同義のためあえて文言を足さない。manifest.jsonlのcontextに`move_range_hint`が出ていれば配線されている（プロンプト自体は`move_target_hint`に統合済みなのでserver.py/phi3_client.py側の新規キーは無し・文言修正のみでEC2再デプロイ必要） |
| 降参で終わった試合のbattle_end実況が気絶・全滅を捏造 | 「〜が落ちた、これで全滅です」等、実際は降参なのに倒れた描写で締める（実機2026-08-14_20-46-44で実発生）。battle_resultも未検出になりがち | **2026-08-15に恒久対策済み**: battle_endの発火経路は「YOLO終了画面」「フェーズ遷移（`_END_KW`の「降参が選ばれ」）」の2つあり、降参のWIN/LOSE待機（2026-08-14実装）はYOLO経路のみ対応でフェーズ遷移経路が先に即発行していた。フェーズ遷移経路にも同じ待機を追加し、`_battle_surrendered`フラグを新設してプロンプト（server.py/phi3両方）に「降参による決着・倒れた描写をしない」を注入する。**server.py変更を含むためEC2再デプロイが必要**。manifest.jsonlのcontextに`battle_surrendered: true`が出ていれば動作している |
| パス0（team_preview_gui.py）をパス1の後に実行してしまう | `team_preview.json`を保存してもプロンプトに一切反映されない | `_team_preview_hint`はパス1起動直後（`Pipeline.__init__`）で1回だけ読み込む設計のため、**パス1より必ず先に**保存する必要がある。既にパス1を実行済みでも、パス0→パス1の順で撮り直せばよい（team_preview.jsonは再実行でクリアされないので、パス0だけ先にやってからパス1を再実行すれば反映される） |

## レイアウト調整ポイント（scripts/render_commentary_video.py の定数）

| 定数 | 現在値 | 意味 |
|------|--------|------|
| `_SUBTITLE_FONT_SIZE` / `_SUBTITLE_WRAP_CHARS` | 48 / 37 | 字幕サイズと折り返し文字数（**必ずセットで変更**: wrap≒1824÷フォントpx） |
| `_BIIM_GAME_W/H/X/Y` | 1440×810 (16,12) | ゲーム画面の縮小配置 |
| `_PANEL_TEXT_X` / `_PANEL_BAR_W` | 1496 / 300 | パネル左端・HPバー幅 |
| `_hp_bar_color` | 緑>50/黄>20/赤 | HPバー3色（ゲーム準拠） |
| `_FILLER_MAX_SHIFT_SEC` | 12 | フィラー配置の最大ずれ（大きくするとネタバレ防御が弱まる） |
| `_DEFAULT_GAIN` | 1.4 | 実況音量。ゲーム音とのバランスは`--gain`で上書き可 |
| server.py `_gap_filler_count` | 20秒/件・上限5 | フィラー密度（変更はEC2再デプロイ必要）。18秒/件・上限5→2026-07-30視聴fb「多い」で30秒/件・上限3に減量→「もう少し増やしたい」で25秒/件・上限4に再調整→さらに「あ、あが耳につく・フィラー減らして実況を活かしたい」で40秒/件・上限3に再々調整→**2026-08-15訂正**: 上記「あ、あ」fbは実際には言葉遣い（相槌の書き出し）への指摘で、無言埋め自体の生成頻度を絞る話ではなかったとユーザーから訂正。相槌対策は下記「書き出しバリエーション指示」で別途対応済みのため、無言埋めは20秒/件・上限5へ積極的に戻した |
| generate_gap_commentary.py `_DEFAULT_MIN_GAP_SEC` | **6秒**（`--min-gap`で上書き可） | フィラー対象とする最小無言秒数。25秒→40秒→2026-08-15に20秒へ再訂正→**2026-08-21: 実測で動画の39%が無言（5秒以上＝ラジオの放送事故基準）と判明し6秒へ大幅引き下げ**。下記の可変フィラー長とセットで機能する |
| generate_gap_commentary.py `_INTRO_MIN_GAP_SEC`（新規） | **3秒**（2026-08-21・旧8秒） | 動画冒頭だけに使う特別な閾値（`compute_gaps`）。開始時挨拶を確実に入れるため、通常の`_DEFAULT_MIN_GAP_SEC`より短い基準で対象化し`is_intro: True`を付ける。`_DEFAULT_MIN_GAP_SEC`を6秒へ下げたのに合わせ、冒頭はそれより更に短くした。server.pyの`_build_script_prompt`が`gap.get("is_intro")`を見て「最初のフィラーは視聴者への挨拶から始めること」を必須指示する（2026-08-15新設・EC2再デプロイ必要） |
| server.py `_build_script_prompt`のフィラー目標文字数（新規・2026-08-21） | 無言区間の長さで可変（<10秒=15〜25文字／10〜20秒=40〜60文字／20秒以上=60〜100文字） | 従来60〜100文字（読み上げ10〜18秒）固定で、5〜19秒の無言区間（実測の最多帯）に収まらず`fit_fillers()`で破棄されていた対策。predictモード（予測→回収）は単発発火なので対象外・常に60〜100文字のまま（EC2再デプロイ必要） |
| generate_gap_commentary.py の0件区間再試行（新規・2026-08-21） | 1回だけ再試行 | Bedrockが区間を丸ごと0件で返した場合（ガチャ外れ）、`find_empty_gaps()`で検出しその区間だけ`request_fillers()`を再実行する。無言区間の取りこぼしは実害が大きいため、二重生成のコストより取りこぼし防止を優先 |
| プロンプトの書き出しバリエーション指示 | （新規） | 2026-07-30〜: 「あ、あ」等の相槌の書き出し連発を抑制する指示を`_build_script_prompt`（フィラー用）・`_build_vision_prompt`（実況本編用）の両方に追加済み。片方だけ直しても同じキャラ設定を共有しているためもう片方で再発するので注意 |

パネル下部（y660以降）と画面右下はv2c（アバター）用に空けてある。

## 横展開（新しい動画への適用）

パス1→1.5→2を上から順に実行するだけ。動画ごとに `renders/<動画名>` を分ける。
検証チェックリストは毎回実施（特にネタバレ検査）。書き起こしがある動画なら
パネルのHP値と書き起こしの照合も行うと確実。

**投稿準備の一環として`scripts/generate_chapters.py`も毎回実行する**（2026-08-16〜）。
パス2完了後ならいつでも実行できる（動画本体とは無関係な読み取り専用処理）。
出力される`chapters.txt`をYouTubeの概要欄にそのまま貼り付ける。

**プレイヤーの吹き出し（v2d）も毎回検討する**（2026-08-16〜）。手順:
1. 一度パス2まで通して合成し、通し視聴（検証チェックリスト）でNGを見つける
2. 面白い/分かりやすいNGを厳選して`renders/<動画名>/bubbles.jsonl`に手書きする
   （詳細は「プレイヤーの吹き出し」節参照）
3. パス2を**再実行するだけ**（`bubbles.jsonl`を自動検出・音声もBedrockもVOICEVOXも
   再実行不要・パス2のやり直しと同じ扱い）

## 関連ファイル

- 実装（音声合成・ADR-011）: `scripts/gsv_server.py`・`src/output/gsv_client.py`・`src/output/speech_tempo.py`・`scripts/synthesize_tts.py`（パス1.2）・`src/output/tts_factory.py`（`is_deferred_engine`/`generate_wav_for_event`）。テスト: `tests/test_gsv_tts.py`
- 実装: `src/output/render_sink.py`（パス1素材出力）・`src/pipeline.py`（`_record_panel_state`/`_render_context`/瞬間ログフック/`BattleStateTracker.fainted_names`・`diff_fainted_side`/`_load_team_preview_hint`）・`src/api/server.py`（`/api/script`・プロンプト・`_build_script_prompt`のmode="predict"/`_build_payoff_prompt`）・`scripts/generate_gap_commentary.py`・`scripts/generate_predictions.py`（予測→回収・2026-08-21新設）・`scripts/render_commentary_video.py`（`load_predictions`）・`scripts/generate_thumbnail.py`（サムネイル自動生成）・`scripts/generate_chapters.py`
（YouTubeチャプター自動生成）・`scripts/render_bubble_overlay.py`（プレイヤーの吹き出し・v2d）
・`scripts/play_commentary_track.bat`（アバター録画用wav再生・Windows）・`scripts/play_and_animate_avatar.py`（表情連動版wav再生・Windows・改善ロードマップ③）
・`scripts/team_preview_gui.py`（選出前チームプレビュー入力GUI・パス0・2026-08-24新設）
・`src/pokedb/team_preview.py`（保存/読込/整形ロジック・自分の構築プリセット）
- テスト: `tests/test_render_sink.py`・`tests/test_render_video.py`・`tests/test_gap_commentary.py`・`tests/test_generate_predictions.py`・`tests/test_server.py`（TestScript系・TestBuildScriptPromptPredictMode・TestBuildPayoffPrompt）・`tests/test_play_and_animate_avatar.py`・`tests/test_render_bubble_overlay.py`・`tests/test_generate_chapters.py`・`tests/test_team_preview.py`
- 設計: `docs/adr/ADR-009-video-first-commentary.md`・レイアウト原案 `docs/design/frame-mockups/mockup_A_biim.png`
- 経緯・実測値: `docs/daily/2026-07-14.md`
