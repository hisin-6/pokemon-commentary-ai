# ADR-004: 音声合成にVOICEVOXを使用する

## ステータス
承認済み → 2026-11-29 [ADR-010](ADR-010-style-bert-vits2.md) で既定エンジンとしては置き換え（Style-Bert-VITS2へ移行・VOICEVOXはフォールバックとして存続）

## 日付
2026-02-24

## 文脈

実況には自然な日本語音声が必要。GPU・コスト・品質・ローカル動作の可否を考慮して音声合成ツールを選定する。3DモデルとのリップシンクにはVMC Protocolなどの連携が必要になる。

## 決定

VOICEVOXをローカルで使用する。

## 理由

- 無料で利用できる
- CPU動作のためGPUリソースを消費しない（VRAM節約）
- 日本語の音声品質が高く実況として自然に聞こえる
- ローカルAPIとして動作するためPythonから簡単に呼び出せる
- 複数のキャラクターボイスが用意されており実況キャラに合わせて選択できる

## 却下した選択肢

| 選択肢 | 却下理由 |
|--------|---------|
| Amazon Polly | 費用が発生する・感情表現が弱い・VOICEVOXより不自然 |
| ElevenLabs | 高品質だがコストが高い・外部API依存 |
| Style-BERT-VITS2 | 高品質だがセットアップが複雑 |

## 連携方法

```
実況テキスト生成
　↓
VOICEVOX API（localhost:50021）
　↓ WAVファイル生成
音声再生 ＋ 3Dモデル口パク同期（VMC Protocol等）
```

## 起動・確認方法

### 起動
Windows のスタートメニューから **VOICEVOX** を起動する。
タスクトレイに常駐し、API サーバーが自動で立ち上がる。

### 起動確認
```powershell
# コマンドで確認
curl http://localhost:50021/version
# バージョン番号（例: "0.14.7"）が返ってくれば起動中

# ブラウザで確認（Swagger UI が表示されれば OK）
# http://localhost:50021/docs
```

```python
# Python で確認
import requests
r = requests.get("http://localhost:50021/version")
print(r.text)
```

## 結果

GPU・コストを消費せず高品質な日本語音声を実現できる。Sprint 3でセットアップし3Dモデルとの口パク同期まで実装する。
