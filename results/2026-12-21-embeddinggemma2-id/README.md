# EmbeddingGemma 2 のモデル ID 移行と検証

2026年12月21日 UTC に MCP `0.3.0+local.ed26d6fedc2d`、CPU ワーカー `0.9.0-dev+local.ed26d6fedc2d` を検証した。稼働版のソースは `ed26d6fedc2dc18fb09b9506fd95a132766d1312`。この記録を作成した時点での [MCP 12 ツールの定義](schemas.json) は HTTPS で取得した。利用時は `initialize`、`tools/list`、`list_models` の順で最新版を確認する。

## 呼び出し方

EmbeddingGemma 2 の ID は **`embeddinggemma2`**。旧 `gemma2` は `inspect_input`、`embed`、`embed_batch`、`embed_mask_sweep`、`embed_set`、`submit_embedding_job` の全てで入力エラーになる。他の ID は `e5`、`minilm`、`qwen3`。ローカルのモデル取得グループは `embeddinggemma2` と `embeddinggemma2-media`。モデルの実体・ファイル名は従来通り。モデル本体の SHA-256 は `2188ac1deca4b77dffefd603c2776a9d76d9d74ec01841392982ebb840b09135`。

[サービス README](../../service/README.md) と [設計](../../service/DESIGN.md) に接続方法と制約がある。次の2件は本番 HTTPS でも実行した引数。接続アプリが旧 ID しか受け付けない場合はツール定義を更新する。ホストからは MCP SDK でも直接呼び出せる。

1. `inspect_input` で制御トークンを含めた位置と ID を得る。

```json
{"model":"embeddinggemma2","input":"red apples. The cat sleeps.","include_tokens":true}
```

2. `embed_mask_sweep` で既定の出力と全域アテンション層だけを対角に制限した出力を比較する。

```json
{
  "model": "embeddinggemma2",
  "input": "red apples. The cat sleeps.",
  "masks": [
    {
      "name": "base",
      "mask": {
        "preset": "native"
      }
    },
    {
      "name": "full",
      "mask": {
        "preset": "self_only",
        "layers": [
          5,
          11,
          17,
          23
        ]
      }
    }
  ],
  "pool_span": {
    "start": 1,
    "end": 3
  },
  "return_token_states_span": {
    "start": 1,
    "end": 3
  },
  "attention_stats": true
}
```

この例の範囲 `[1,3)` は `["red"," apples"]`。各条件で 768 次元の埋め込み、投影前の 2 × 512 の隠れ状態、96 行の統計を確認した。`items` の各 `error` も確認する。入力を変えたら位置表も取り直す。

## 回帰テスト

ワークツリーで `service/.venv/bin/python service/verify.py all --items 1000 --out runs/embeddinggemma2-all.json` を実行した。[全測定値](verification.json) に設定と結果を、[テストコード](../../service/experiment_checks.py) に照合条件を記録している。旧版の [固定入力と期待値](../../fixtures/embedding-mcp-v1.json) は当時の表記を保存し、重みのハッシュで照合した。

- 4モデルとも、マスクなしと旧形式の `mask.rules` で従来の float32 ベクトル、`model_sha256`、`layout_id`、`mask_id` が一致。全8プリセットが成功し、`self_only` と全遮断後の対角許可の最大絶対差は全て0。
- EmbeddingGemma 2 で「red apples. The cat sleeps near the window.」の red を blue に置換。B の ID 列を固定し、全層・全ヘッドで B の query `[2,12)` から A の key `[0,2)` への参照だけを遮断した。

| 条件 | B の最終隠れ状態の最大絶対差 | B の `pool_span` ベクトルの最大絶対差 |
|---|---:|---:|
| 既定 | 4.74758148 | 0.01941318 |
| 全層で B → A を遮断 | 0 | 0 |
| 23層目だけ B → A を再開 | 2.94355369 | 0.01706191 |

設定した許容値は `1e-5`。この入力対の遮断結果は公開 HTTPS でも再現した。一般の入力での無漏洩を保証するものではない。全位置を A と B に振り分け、別の位置を介した伝播経路を残さない。

- 隔離環境で旧 ID の拒否を6ツール全てで確認。永続ジョブ1,000件の途中再起動と再開、20分のアイドル設定、空きメモリ不足時の解放と回復後の処理再開も成功。稼働中の設定は300秒、3,072 MiB。
- 専用名前空間で `/data` をアンマウントした状態で Caddy と MCP を2回起動し、既存の TLS と全4モデルを確認。別の一時 systemd ユニットでは `/data` を空の読み取り専用領域にし、強制終了後の自動再起動と同じスイープ結果を確認。ホストの再起動や実際の共有マウントの解除は行っていない。

[0.2.0 の実験記録と変更ファイル](../2026-12-21-embedding-mcp-attention/README.md) の過去の測定値・スキーマは当時の記録として保持した。今回の ID 移行は `assets.lock.json`、`experiments/` のアセット取得と実験、`deploy/rootfs/` のビルドと隔離チェック、`service/` のスキーマ、モデル管理、ツール説明、バージョン、検証コードおよび関連文書に反映した。
