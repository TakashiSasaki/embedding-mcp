# Embedding MCP のテキスト実験と再起動試験

2026年12月21日 UTC に ARM64 Ubuntu 24.04、Neoverse-N1 4コア、メモリ約24 GBで検証した。配備した版は `0.2.0+local.5bde2394257c`、ソースは `5bde2394257c5a4ad1bbd211e53c82c36c73423d`。llama.cpp b12110 に [3つのパッチ](../../service/native/) を適用した。CPU 4スレッド、推論スロット1個、Flash Attention 無効、モデルと投影器は [assets.lock.json](../../assets.lock.json) のまま使用した。学習や重みの変更は行っていない。

[使い方と呼び出し例](../../service/README.md#テキストの観測と摂動) · [計測時の入力スキーマ（0.2.0）](schemas.json) · [自動テストの結果](verification.json) · [所要時間とメモリ](timing.json) · [配備手順](../../deploy/rootfs/README.md)

## EmbeddingGemma 2 の非対称遮断

再現時は EmbeddingGemma 2 のモデル ID に **`embeddinggemma2`** を使う。0.2.0 の測定記録にある旧 ID `gemma2` は 0.3.0 から入力エラーになる。実験に使用した重みは `embeddinggemma-2-Q8_0.gguf` で、GGUF の `general.architecture` は `gemma-embedding2`。

`red apples. The cat sleeps near the window.` と `blue apples. The cat sleeps near the window.` を比較した。両方とも12トークンで、位置1だけが異なる。先頭制御トークンを含む A を `[0, 2)`、末尾制御トークンを含む B を `[2, 12)` とした。各入力固有の `layout_id` で、クエリ B がキー A を参照する辺を閉じた。範囲外に情報を中継するトークンは残していない。

| 条件 | B の最終隠れ状態の最大絶対差 | B の平均を L2 正規化したベクトルの最大絶対差 | B の raw_norm の差 |
|---|---:|---:|---:|
| モデル既定 | 4.74758148 | 0.01941318 | 12.99658481 |
| 24層・全4ヘッドで B → A を遮断 | 0 | 0 | 0 |
| 23層目だけ B → A を再許可 | 2.94355369 | 0.01706191 | 1.79784725 |

合格基準は隠れ状態とプーリング結果でそれぞれ `1e-5` 以下。遮断したまま B の `cat` を `dog` に置き換えると、A の隠れ状態は最大 2.41986847、A の埋め込みは最大 0.03092574 変わった。逆方向の参照は残っている。この組の実測値はローカルと本番 HTTPS で一致した。任意のテキストへの保証には、同じトークン長と B の ID 列を確認した上で個別に再測定が必要になる。

## MCP の変更と制約

- `list_models` に `state_dimension`、`attention_rules.text_presets`、`text_experiments` を追加。EmbeddingGemma 2 は出力射影前の512次元の状態を返し、射影後の768次元でプーリングする。
- `inspect_input(include_tokens=true)` は展開後の `tokens` と `token_ids` を返す。UTF-8 の一部だけを含むトークンはバイト表示にする。
- `embed` と `embed_batch` はテキストの `raw_norm` を返す。`pool_span`、`return_token_states_span`、`attention_stats` は任意。指定範囲は0始まりで終端を含まない。バッチは項目ごとに共通指定を上書きできる。隠れ状態はリトルエンディアン float32 の Base64 で、合計2,048行まで。
- 新しい `embed_mask_sweep(model, input, masks)` は1テキストにつき最大32条件を順に推論する。各項目は `name` と `mask` を持つ。同期要求は待ち時間を含めて80秒まで。条件ごとの `error` も確認する。
- `mask.preset` は `native`、`causal`、`reverse_causal`、`self_only`、`hollow`、`drop_bos`、`drop_eos`、`window`。対象の `layers` と `heads` を選択し、後続の `rules` で上書きできる。`window_size` は対称窓の半径。方向・対角・窓の指定ではモデル既定の閉じた辺も開き得る。境界の除去は先頭・末尾の位置に作用する。永続ジョブ `submit_embedding_job` もこのマスク形式を受け付ける。トークン状態や統計の要求は同期ツールだけで扱う。
- 注意重みは各層の softmax 計算時に平均エントロピー（自然対数）、先頭・末尾・自身への平均重みに集約する。実際の BOS・EOS が境界にないときは対応する `mean_bos`・`mean_eos` を `null` にする。追加マスク領域は256 MiBまで。全行列を返さず、集計時間は系列長の二乗に比例する。

## 互換性と実測

[旧版の記録](../../fixtures/embedding-mcp-v1.json) と同じ入力で4モデルを比較した。マスクなしと既存の位置ルールの両方で、ベクトルの float32 バイト列、モデルハッシュ、位置表、`layout_id` と `mask_id` が一致した。位置を表す ID は旧版の名前空間を維持し、ジョブ復旧と推論履歴は実際のエンジン ID で区別する。

- 全モデルで8プリセットが成功し、`self_only` と全遮断後に対角だけを許可したルールの誤差は全て0。ヘッド限定マスクから全層マスクへの切り替えでも同じ結果を確認した。メモリの再利用による順序依存を防ぐため、実験用グラフごとに領域割り当てを再計画する。
- 短い系列で各モデルの第0層・第0ヘッドの全辺を従来の個別プローブで読み、全8条件の可視性と集計値を照合した。集計値の最大絶対差は `5.56e-17` 未満。指定スパンの平均の再構成誤差は全モデルで `1.35e-8` 未満。EmbeddingGemma 2 は別々に取得した前半・後半の平均とノルムから再構成した。
- 上流の固定バイナリとのテキスト出力の最大絶対差は `1.49e-8` 程度、画像・音声・動画を含む既存の EmbeddingGemma 2 回帰例は0。永続ジョブは途中で強制終了して再開後に1,000件すべてが完了し、確定済みページも一致した。重複依頼、取消、期限切れ、アイドル解放、SIGTERM でのワーカー回収も確認した。

| モデル | 入力トークン数 | 隠れ状態の幅 | 1条件の統計行数 | 32条件の所要秒 |
|---|---:|---:|---:|---:|
| MiniLM | 12 | 384 | 144 | 0.5520 |
| E5 | 12 | 384 | 144 | 0.5158 |
| Qwen3 | 11 | 1,024 | 448 | 2.5610 |
| EmbeddingGemma 2 | 10 | 512 | 96 | 2.8433 |

入力は `query: red apple and 青い空`。隔離した MCP のモデルを事前に読み込み、2プリセット × 4層 × 4ヘッドを1リクエストで測った。各条件で対象は1層・1ヘッド。EmbeddingGemma 2 は層番号 5, 11, 17, 23 を使用した。観測はオフでベクトルは `f32_base64`。全条件でマスク ID が区別でき、直後の既定出力は開始前と一致した。各計測は1回で、自動再試行や速度保証はない。

EmbeddingGemma 2 の長文は `" red"` を繰り返して作った。1,024トークンでは統計なし5.6464秒、統計あり7.1477秒で、ベクトルは一致した。両計測後のワーカーの累積最大 RSS は664.59 MiBだった。これは同一プロセスの `VmHWM` で、個別推論の増分やサービス全体の消費量は測っていない。

## 再起動と運用

配備先のアプリ、仮想環境、GGUF、ワーカー、静的ファイル、SQLite、Caddy 設定はルートファイルシステムに配置した。ワーカーの一時ソケットは `/run/user` 配下。ビルド時と更新時に使うリポジトリとアセットの準備領域は `/data` にある。

- ホストのマウントを変更せず、専用のマウント・ネットワーク名前空間で `/data` を外した。配備前後に [分離試験](../../deploy/rootfs/check-detached) を実行し、さらに一時ログと証明書ストレージのオーバーレイを使って本番 Caddyfile 全体と MCP を2回起動した。既存証明書を検証した HTTPS 経由で12ツールを発見し、どちらも4モデルの実推論が成功した。ホスト自体の再起動、外部 DNS や証明書の自動更新はこの試験の対象外。
- 別の一時 systemd サービスで `/data` を空の読み取り専用領域に置き換え、フロントを強制終了した。自動再起動1回で復旧し、旧ワーカーが消え、EmbeddingGemma 2 の観測付きスイープの結果が再起動前と完全一致した。
- 本番ではユーザーサービスとログイン前起動を有効にし、Caddy のアクセス制限とトンネルの転送先を維持した。切り替え後に公開 HTTPS、ループバック、接続アプリの旧形式の呼び出しを確認した。旧スキーマを保持するクライアントではツール一覧の再取得が必要になる。
- 本番のアイドル解放は既定の300秒で、実際に `last_unload.reason` が `idle` に変わった。`EMBED_MCP_IDLE_SECONDS=1200`、CLI による上書き、範囲外・非数値・非有限の設定値6例の拒否も試験した。空きメモリを 8,192 → 2,048 → 8,192 MiB として模擬し、3,072 MiB の閾値による解放、推論受付制限、ジョブ再開を確認した。
- 一時 DB 上で層・ヘッドを指定した3つのプリセットを永続ジョブに渡し、`raw_norm` を含む同期バッチと全項目が一致した。軸の並べ替えと重複除去後の再送は同じジョブを返し、同じ冪等キーでプリセットを変えると衝突エラーになった。
- 調査時点で共有 Caddy は別サイトの旧ログを `/data` 上で開いていた。現在の有効設定にこのパスはない。ほかのプロセスも同パーティションを使用しているため、ホストでの通常のアンマウントには別途確認が必要。

## 再現

[準備手順](../../service/README.md#準備) で同じ実行物を用意し、ワークツリー直下で実行する。出力先はローカルの `runs/` にする。

```bash
service/.venv/bin/python service/verify.py all --items 1000 --out runs/attention-all.json
service/.venv/bin/python results/2026-12-21-embedding-mcp-attention/measure.py --out runs/attention-measure.json
```

## 変更ファイル

| 対象 | リポジトリ内のファイル |
|---|---|
| 配備と隔離試験 | `deploy/rootfs/README.md`、`build.sh`、`check-detached`、`rollout`、`service.json` |
| 配備テンプレート | `service/deploy/embedding-mcp.service`、`service/deploy/embedding-mcp.caddy` |
| 推論と API | `service/contracts.py`、`service/main.py`、`service/runtime.py`、`service/native/0003-text-attention-experiments.patch` |
| ビルドとバージョン | `service/build_worker.py`、`service/pyproject.toml`、`service/uv.lock` |
| 回帰試験 | `service/verify.py`、`service/experiment_checks.py`、`fixtures/embedding-mcp-v1.json` |
| 操作文書 | `AGENTS.md`、`README.md`、`service/README.md`、`service/DESIGN.md` |
| 記録 | このディレクトリの `README.md`、`schemas.json`、`verification.json`、`measure.py`、`timing.json` |

ホスト側では `~/caddy/Caddyfile`、`~/.config/embedding-mcp/caddy-import.caddy` と `site.caddy`、`~/.config/systemd/user/embedding-mcp.service` と `embedding-mcp.service.d/90-rootfs-release.conf` を更新した。
