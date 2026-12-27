# CPU 埋め込み MCP

[タスク別の類似度比較](#タスク別の類似度比較) では、検索順位、クラスタの分離度や複数次元でのコサインを1回の呼び出しで確認できます。EmbeddingGemma 2 のモデル ID は **`embeddinggemma2`** です。機能は `tools/list` と `list_models` で確認します。

**0.6 の入力形式**　クエリヘッドの指定は `heads`、トークン区間は `[start,end]`、スパン間の集計は独立した `span_pairs` 引数です。`attention_stats` は真偽値です。`query_heads`、タグなしの `{start,end}`、統計オブジェクト内の `span_pairs` は受け付けません。位置とマスクの識別子を更新したので、生の位置を使う実験では `inspect_input` で `layout_id` を取得し直します。

MCP の入口は `127.0.0.1:18765/mcp` の Streamable HTTP です。Python がジョブとメディアを管理し、llama.cpp が埋め込みを計算します。ワーカーとの通信にはサービスユーザー専用の Unix ソケットを使います。

ツールの結果は `POST /mcp` の JSON 応答で返します。独立した SSE 待ち受け用の `GET /mcp` には `405 Method Not Allowed` を返します。

コンポーネントの分担、ワーカーを一つにした理由、再起動時の復旧条件は [設計文書](DESIGN.md) を参照してください。

## 準備

Linux ARM64、Python 3.12、Git、CMake、C/C++ コンパイラ、make、curl、FFmpeg、uv が必要です。リポジトリのルートで実行します。

```bash
python3 experiments/fetch.py e5 minilm qwen3 embeddinggemma2 embeddinggemma2-media tokenizers
uv sync --project service --locked --python /usr/bin/python3
python3 service/build_worker.py
service/.venv/bin/python service/main.py --version
service/.venv/bin/python service/main.py
```

`build_worker.py` は [b12110 の固定ソース](native/upstream.json) を SHA-256 で検証し、[パッチ](native/) を適用して CPU 向けにビルドします。実行ファイルとライブラリのハッシュをリリースに記録し、`.assets/embedding-worker/current` を更新します。実行中のサービスは起動時に選んだリリースを使います。更新はフロントを再起動して反映します。モデルの置き場所には実験と同じ `EMBED_ASSET_CACHE` を指定できます。

別のシェルから MCP SDK で接続を確認できます。以下はモデル一覧を表示します。この呼び出しではモデルのロードは発生しません。

```bash
service/.venv/bin/python - <<'PY'
import asyncio

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client


async def main():
    async with streamable_http_client("http://127.0.0.1:18765/mcp") as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool("list_models", {})
            if result.isError:
                raise RuntimeError(result.content)
            print([model["id"] for model in result.structuredContent["models"]])


asyncio.run(main())
PY
```

`systemd --user` で常駐させる場合は、手動起動を終了し、[ルートファイルシステムへの配備手順](../deploy/rootfs/README.md) に従います。`service/deploy/` はテンプレートです。配備時に `@APP@` がリリースの絶対パスに置き換わります。初回は `release` にステージしたディレクトリを指定します。

```bash
install -Dm644 "$release/embedding-mcp.service" ~/.config/systemd/user/embedding-mcp.service
systemctl --user daemon-reload
systemctl --user enable --now embedding-mcp.service
curl --fail http://127.0.0.1:18765/healthz
```

## ツール

| ツール | 用途 |
|---|---|
| `list_models` | ローカル 4 モデル・OpenAI API 2 モデルの次元数、トークン上限、層数、対応モダリティ、`backend` |
| `runtime_status` | ロード状態、PID、RSS、空きメモリ、最後のアンロード理由、キュー |
| `inspect_input` | 入力を展開した後の位置表と `layout_id`、任意でテキストのトークンと ID |
| `embed` | 1 入力のベクトル。テキストでは正規化前ノルムと任意の観測値も取得可能 |
| `embed_batch` | 同じモデルで最大 16 入力。入力順に結果か項目エラーを返す |
| `compare_texts` | 最大32入力の検索順位・コサイン行列または対称行列とクラスタ分離度を次元別に返す |
| `embed_mask_sweep` | 1 テキストに名前付きマスクを最大 32 件適用する |
| `start_mask_sweep_job` | 同じ引数で最大 128 条件のテキスト掃引をバックグラウンドで開始 |
| `get_mask_sweep_job` | 進捗と完了済みの項目を取得。完了後は既定で 15 分間保持 |
| `embed_set` | 独立に埋め込んだテキストの正規化重心。既定16入力、分割許可時は256入力 |
| `inspect_sequence_set` | 成分列を個別にトークナイズし、位置・親・スパン・予算を検査 |
| `embed_sequence_set` | 複数列の注意範囲を層ごとに切り替え、集合・列・成分を1回で取得 |
| `submit_embedding_job` | 同じモデルで最大 1,000 入力の永続ジョブを登録 |
| `embedding_job_status` | 完了項目数と期限を確認 |
| `embedding_job_results` | 完了済みの結果をカーソルで取得。1 ページ最大 32 項目 |
| `cancel_embedding_job` | 処理中の項目が終わった時点で停止 |
| `register_media` | PNG、JPEG、PCM WAV、H.264 MP4 を登録し、内容の SHA-256 に基づく ID を取得 |
| `list_tokenizers` | 独立トークナイザー 13 種（OpenAI / Qwen3 / DeepSeek / Llama 3 / Gemma 3 / Mistral / XLM-R / BERT / mT5 / LLM-jp-3）の一覧と仕様 |
| `tokenize` | 独立トークナイザーでテキストをトークン化し、ID・表示ピース・オフセット・UTF-8 分断数・往復一致を返す |
| `detokenize` | トークン ID 列からテキストを復元し、任意で各ピースのバイト列・UTF-8 妥当性・特殊トークン判定を返す |
| `compare_tokenizers` | 最大 32 テキスト × 複数（または `"all"`）トークナイザーを一括比較し、トークン数順位・圧縮率・UTF-8 分断数を返す |
| `inspect_vocab` | 語彙を ID・トークン文字列・部分一致/前方一致クエリ（最大 64 件）で探索 |

`inspect_input`、`embed`、`embed_batch`、`compare_texts`、`embed_mask_sweep`、`start_mask_sweep_job`、`embed_set`、`inspect_sequence_set`、`embed_sequence_set`、`submit_embedding_job` は `model` の明示指定が必須です。引数なしの `list_models` でモデル ID と重みの配置状況 (`weights_present`) を確認し、使う ID を指定します。ジョブの状態・結果・取消は `job_id` に紐づく作成時のモデルを参照します。

参照系と同期の入力検査・埋め込みには `readOnlyHint: true` を付けます。同期処理はモデルを一時的にロードし、結果を呼び出し元に返します。永続ジョブの登録・取消とメディア登録は SQLite の保存状態を変更します。`start_mask_sweep_job` はプロセスのメモリにジョブを作成し、再送すると別のジョブになります。

テキストは生文字列またはタスク付きオブジェクトで指定します。順序付き入力は `{"parts":[{"type":"text","text":"赤い画像"},{"type":"image","media_id":"media_…"}]}` です。メディアの `type` は `image`、`audio`、`video` のいずれかです。EmbeddingGemma 2（モデル ID `embeddinggemma2`）がメディアに対応します。登録は 1 件 4 MiB、画像の各辺は 2,048 px、WAV は 16-bit PCM で最長 20 秒、MP4 は最大 1,920×1,080・60 fps・10 秒です。1 入力につき最大 4 パート、計 8 MiB までです。登録内容は再起動をまたいで保持し、合計上限は 512 MiB です。

`embed_batch` と `submit_embedding_job` の `inputs` には文字列、タスク付きテキスト、`parts` オブジェクト、または項目固有のマスクを含む `{"input":…,"mask":…}` を混在できます。ベクトルは `float` または little-endian float32 の `f32_base64` です。モデルのプーリングと L2 正規化を使います。

### タスク別の類似度比較

`compare_texts` は同じモデルに合計32件まで入力し、指定次元ごとのコサイン行列を返します。検索では `queries` と `documents`、対称比較では `texts` を使います。各配列は1件以上です。先頭のリクエストは検索指示を変えずに4種類の次元を比較します。

```json
{
  "model": "embeddinggemma2",
  "queries": [{"text": "東京の桜はいつ咲く？", "task": "search_query"}],
  "documents": [
    {"text": "東京の桜は春に満開になる。", "task": "document", "title": "東京の桜"},
    {"text": "北海道では冬に雪が積もる。", "task": "document"}
  ],
  "output_dims": [768, 512, 256, 128]
}
```

- `results` は次元の指定順です。各要素の `dimension` が比較した幅、`similarity_matrix[i][j]` がクエリ i と文書 j のコサインです。`rankings[i]` は文書番号を降順のスコアに並べた配列です。0始まりで同点は入力順です。`top1_margin[i]` は1位と2位のスコア差、文書が1件なら `null` です。
- 応答の `queries`、`documents` または `texts` は入力順のメタデータです。各行に `raw_norm`、`token_count`、`formatted_text`、`resolved_spans` と要求した観測値が入ります。1件でも失敗すれば比較全体がエラーになります。行を黙って落とすことはありません。
- `return_vectors` は既定で `false` です。`true` にすると `encoding` は `f32_base64` になり、次元ごとの `vectors.queries` と `vectors.documents`、または `vectors.texts` に L2 正規化済みのベクトルが入力順に入ります。
- 各入力に共通の `mask`、`pool_span`、`pooling_override`、`position_ids`、`reset_span_positions`、`pad_gemm_rows`、`attention_stats`、`span_pairs`、`span_pairs_granularity` を設定できます。各項目は `{"input": …, "mask": …}` 形式で任意の設定を上書きできます。共通マスクを外すには項目に `"mask":null` を指定します。

対称比較では `similarity_matrix` が入力順の正方行列になります。任意の `labels` は本文と同数の文字列または整数です。以下は話題別に2群の分離度を測ります。

```json
{
  "model": "embeddinggemma2",
  "texts": [
    {"text": "上野で花見をする。", "task": "clustering"},
    {"text": "桜の名所を巡る。", "task": "clustering"},
    {"text": "普通預金の利率を調べる。", "task": "clustering"},
    {"text": "口座を開設する。", "task": "clustering"}
  ],
  "labels": ["花", "花", "金融", "金融"],
  "output_dims": [768, 128]
}
```

`labels` がある場合の `results[].cluster_stats` は自己対を除き、順序なしの各ペアを1回ずつ数えます。同ラベルの平均が `within_mean`、異ラベルの平均が `between_mean`、前者から後者を引いた値が `separation` です。分母も `within_pairs` と `between_pairs` で返します。該当ペアがない側の平均と分離度は `null` です。

#### タスクとタイトル

`inspect_input`、`embed`、`embed_batch`、`compare_texts`、同期・非同期のマスク掃引とその `reference_texts`、永続ジョブの各テキストに、生文字列または `{"text":"本文","task":"document","title":"題名"}` を指定できます。生文字列と既定の `task:"none"` はそのまま渡します。検索用配列の名前だけでタスクは付与されません。タイトルは `document` で使い、省略・空文字・`null` はタイトルなしとして扱います。UTF-8 の32 KiB上限とモデルのトークン上限は整形後の入力に適用します。

`list_models().models[].text_experiments` の `task_presets` に9種類の実際のテンプレート、`document_with_title` にタイトル付き書式、`local_instructions` にサービス定義の指示を使うタスク名を返します。非対称のクエリには `search_query`、`question_answering`、`fact_checking`、`code_retrieval`、文書には `document` を使います。対称タスクは `classification`、`clustering`、`sentence_similarity` です。

| モデル | タスク別の整形と次元の目安 |
|---|---|
| [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2#1-task-instruction-prefixes) | 公式タスク名でヘッダを作成。無題の文書には `title: none \| text: ` を付与。[MRLの推奨次元](https://huggingface.co/google/embeddinggemma-2#3-matryoshka-dimension-truncation) は 768、512、256、128 |
| [Qwen3](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | クエリと対称タスクは英語の指示と改行の後に `Query:` と本文。検索は Transformers の例に準拠し、残りはサービス側で指示文を選択。文書は無指示。公式対応は32〜1,024次元、一覧には比較用の代表値を掲載 |
| [E5](https://huggingface.co/intfloat/multilingual-e5-small) | 文書は `passage: `、クエリと対称タスクは `query: `。フル384次元 |
| [MiniLM](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) | タスクの指示文は付けない。フル384次元 |

EmbeddingGemma 2 以外では、タイトルを指定した文書はサーバーの規約で本文の前にタイトルと改行を挿入します。E5 ではその前に文書プレフィクスが付きます。独自の指示や書式は生文字列で入力します。

#### 名前付きスパン

各入力の `resolved_spans` に `prefix`（タイトルを含む本文前のヘッダ）、`title`（実際に指定したタイトル）、`body`（本文）を0始まりの半開区間で返します。自動挿入された BOS/EOS は含みません。空白と本文先頭が1トークンなら本文側に割り当て、ヘッダと本文を重複させません。存在しない名前は `null`、その参照は入力エラーです。生文字列はヘッダらしき文字を含めて全体が本文になります。

`pool_span`、`return_token_states_span`、`reset_span_positions`、`span_pairs` の両端、ルールの `query` と `key` で名前を直接使えます。ルールで補集合を指定する場合は `{"name":"body","invert":true}` とします。次の `compare_texts` は同じ文書の本文をプールし、2件目だけ本文からヘッダへの参照を遮断します。本文からタイトルへの重みは `texts[i].attention_stats.mean_all.body_to_title` です。

```json
{
  "model": "embeddinggemma2",
  "texts": [
    {"text": "東京の桜は春に満開になる。", "task": "document", "title": "東京の桜"},
    {
      "input": {"text": "東京の桜は春に満開になる。", "task": "document", "title": "東京の桜"},
      "mask": {"rules": [{"action": "block", "query": "body", "key": "prefix"}]}
    }
  ],
  "pool_span": "body",
  "span_pairs": [{"name": "body_to_title", "query_span": "body", "key_span": "title"}],
  "span_pairs_granularity": "summary"
}
```

#### 出力次元と L2 正規化

`embed`、`embed_batch`、`embed_mask_sweep`、`start_mask_sweep_job` の `output_dim` は1〜モデルの出力幅の整数です。省略・`null` はフル次元。指定時は正規化済みの float32 ベクトルの先頭から切り出し、L2 再正規化します。バッチ内の全項目、掃引の無介入条件と参照文にも同じ幅を適用します。隠れ状態・中間層の幅は維持します。

| フィールド | 意味 |
|---|---|
| `dimension` / `full_dimension` | 返却次元と切り詰め前のモデル次元 |
| `raw_norm` | 元のフル次元を正規化する前のノルム |
| `truncated_norm` | 元の単位ベクトルを切り出した直後、再正規化前のノルム |
| `truncated_raw_norm` | 正規化前のスケールに換算した切り出し部分のノルム。float32 の丸めを含む |

`compare_texts` の `output_dims` は重複なしで最大16件です。複数次元でもフル次元の推論は異なる入力条件ごとに1回です。同じ文字列・境界・マスク・観測条件を持つ重複入力はリクエスト内で共有し、実際の件数を `inference_count` に返します。切り出したベクトルのノルムが0なら計算エラーです。`mrl_supported` と `recommended_mrl_dims` で対応と推奨幅を確認できます。E5・MiniLM の値は `false` と空配列で、切り詰めは実験用です。

### テキスト集合の例

`embed_set` の `inputs` は通常1〜16個の文字列です。`allow_chunking=true` なら重複除去前で256入力まで受け付けます。同じ文字列は1要素として数えます。各要素をモデル既定のプーリングで独立に埋め込み、等しい重みで平均してから L2 正規化します。戻り値の `member_count` は重複をまとめた後の要素数で、`aggregation` は `mean_l2` です。`set_id` は重複を除いて整列した文字列の JSON 配列の SHA-256 で、入力順やモデルに依存しません。文字列の集合が一致するかは `set_id` で、同じモデルを使った集合の類似度は `embedding` で比較できます。要素の埋め込みに失敗した場合は集合全体のエラーを返します。

```json
{"model": "minilm", "inputs": ["白い猫", "黒い犬"]}
```

`input_count` は受信件数、`member_count` は重複除去後の数です。`chunk_count` と `inference_count` も確認できます。分割は16件単位で同期期限を共有し、各単位ベクトルを1回ずつ合計します。最後の短いチャンクや重複による重みの偏りを避けます。

**切り詰めの検出**　`embed_set.expected_input_count`、`mask.expected_rule_count`、`expected_sequence_count` には送信前の件数を指定できます。受信件数との不一致は `count_mismatch`、上限超過は `limit_exceeded` で、推論前に `field`、`count`、`limit` を返します。各マスクの `rules` は最大64件です。`rule_count` は実際の規則数です。旧スキーマを保持する中継では入力が短くなって届く場合があります。予定数なしで旧上限に達した場合は `count_warnings` を確認してください。`tools/list` の配列上限は `not` と `minItems` で表現します。`maxItems` を自動切り詰めに使うクライアントへの対策です。

旧版の `pool_span` 応答を `{start,end}` として読むコードは `[start,end]` の半開区間を読むよう移行してください。文字指定の解決結果は `resolved_spans.pool_span` にも入ります。

### 順序のある列を集合として扱う

`embeddinggemma2` のテキスト専用です。HTTP の `tools/list` で `inspect_sequence_set` と `embed_sequence_set`、`list_models` で `text_experiments.sequence_sets` を確認してください。どちらにも次の引数を渡せます。

```json
{
  "model": "embeddinggemma2",
  "sequences": [
    ["data", "red", "jaguar.txt"],
    ["data", "red", "toyota.txt"],
    ["data", "blue", "cat.txt"]
  ],
  "expected_sequence_count": 3,
  "serialization": "posix_absolute",
  "attention": {"scope": "same_parent", "open_layers_0based": [0, 1, 2, 3, 4, 5]},
  "pooling": ["unit_sequence_mean", "token_mean"],
  "return_sequence_vectors": true,
  "return_component_vectors": "last",
  "probes": [{"sequence": 0, "component": 2, "char_span": [0, 6], "layers_0based": [0, 5, 12, 23]}],
  "encoding": "f32_base64"
}
```

この例では `jaguar` から `toyota.txt` へは層0〜5だけで注意を向けられます。別の親の `cat.txt` は全層で不可視です。層6以降も、前の層で得た情報は残り得ます。

- `sequences` は1〜256列、各列は1〜64成分です。既定の `posix_absolute` は `/` で始まり、成分を `/` でつなぎます。`.`、`..`、スラッシュ、バックスラッシュを含む曖昧な指定を拒否します。ファイルの参照やパス解決は行いません。`words` は空白を含まない語を半角空白1個でつなぎます。双方とも空文字・空白だけの成分と NUL を拒否します。
- `deduplicate="exact_sequence"` で成分列の完全一致だけをまとめます。Unicode の合成・分解、同じ末尾でも親や深さが違う列、成分順の違いは区別します。既定の `canonicalize=true` は列を文字列タプルの辞書順に整列します。`false` は初出順で物理配置を検査できます。キー集計順は常に辞書順です。
- `input_to_sequence[i]` で元の入力番号 `i` を重複除去後の列番号に変換し、その番号で `sequence_ids`、`unit_spans`、`sequence_vectors` を引きます。`sequence_ids` は成分配列、`set_id` は整列後の集合とシリアライズ方式から計算します。外順を変えても集合 ID は同一です。
- 各列を独立にトークナイズして BOS と EOS を付けます。入力中の `<bos>` や `<eos>` は文字列のままです。`position_mode="reset_per_sequence"` で各 BOS の位置を0にします。`inspect_sequence_set` は推論せず、`tokens`、`token_ids`、`position_ids`、各 `units` の制御位置、本文、成分範囲を返します。`component_char_spans` は各整形文字列内の Unicode コードポイント、`component_spans` は全体のトークン座標で、いずれも0始まりの半開区間です。境界をまたぐトークンは両側の範囲に含まれ得ます。整合しない入力はエラーになります。
- `layout_id` はモデルと重み、トークン列、各境界、位置方式、グループ、シリアライズ方式を含みます。`mask_id` はさらに開層を含みます。`attention.open_layers_0based` は重複のない0〜23、既定は空で全閉です。閉層は同じ列の中だけ、開層は `all`（既定）、`same_parent`（末尾を除く全成分が一致）、`shared_prefix`（`prefix_length` 個の先頭成分が一致）の範囲で、全クエリヘッドに適用します。`prefix_length` は全列の長さ以下の正整数です。大域層は5、11、17、23。局所層はさらに仮想位置差の絶対値が512以下の辺だけを許します。
- `embed_sequence_set` は `inference_count=1` です。`pooling.unit_sequence_mean`（既定）は BOS/EOS を含む各列の射影後トークン平均を L2 正規化し、列に等しい重みを与えて再平均・再正規化します。`pooling.token_mean` は全列のトークンを一括平均して正規化します。`raw_norm` は各出力の最後の正規化直前のノルムです。`return_sequence_vectors` は既定 `false` です。
- `return_component_vectors` は `none`（既定）、`last`、`all` です。選んだ文脈内の成分を `contextual_components[].projected` で返します。`probes[].sequence` は**元の入力番号**、`component` はその列内の番号です。両方とも0始まりです。省略可能な `char_span` は成分内のコードポイント半開区間です。自動挿入した制御トークンは対象外です。`projected.embedding` は射影後の平均を正規化した768次元、`block_outputs[].vector` は指定ブロック直後の未正規化平均512次元です。返却符号は既定 `f32_base64`、`float` も選べます。

語列とその独立成分を一緒に測る例です。

```json
{
  "model": "embeddinggemma2",
  "sequences": [["犬", "追う", "猫"], ["猫", "追う", "犬"]],
  "serialization": "words",
  "return_sequence_vectors": true,
  "return_component_vectors": "all",
  "include_independent_components": true
}
```

`include_independent_components=true` は重複を除いた各成分を専用の独立列に追加します。開層でも独立列は個別に閉じ、主集合の平均からは除外します。`component_to_independent[列番号][成分番号]` で `independent_names` と `independent_vectors` を参照できます。`unit_spans` の末尾に同じ順で独立列が入ります。

全体の上限は独立列を含めて512列、整形後の UTF-8 合計32 KiB、BOS/EOS を含む2,048トークン、プローブ32件、異なる層と範囲の組1,024件です。超過時は対象・件数・上限を返し、自動分割しません。永続ジョブでは `model` と `encoding` を `submit_embedding_job` のトップレベルに置き、残りを各 `inputs` 要素に指定します。1ジョブの構造化入力は計8,192列、返却ベクトル計4,096本まで。メディアとの混在は不可です。ジョブは項目の境界から再開し、個々のトークン超過は項目エラーとして返します。結果ページの推定容量は4 MiBを目安に区切り、大きな単一項目は1件返します。常に `next_cursor` を確認してください。

### マスクの例

まず同じ `model` と `input` を `inspect_input` に渡します。取得した `layout_id` を以下の `mask` に入れます。例では 0 層目の 0 番クエリヘッドで、位置 0 から位置 1 への辺を閉じます。

```json
{
  "model": "minilm",
  "input": "埋め込みを比較します",
  "mask": {
    "layout_id": "<inspect_input の layout_id>",
    "rules": [{
      "action": "block",
      "layers": [0],
      "heads": [0],
      "query": {"kind": "range", "start": 0, "end": 1},
      "key": {"kind": "range", "start": 1, "end": 2}
    }]
  }
}
```

- `allow` はモデルが閉じていた辺も開きます。可視性を変更する `allow` と `block` は後勝ちです。プリセットとルールをどちらも省略した場合はモデル既定のマスクを使います。
- テキストでは `{"action":"bias","bias":-2.0}` または `{"bias":3.0}` をルールの操作に指定できます。softmax 直前の可視な辺に有限な float32 の値を加算します。重複時は指定順に加算し、閉じた辺はそのままです。`block` で閉じた後に `allow` で開き直すとバイアスは 0 です。完全遮断には `block` を指定します。
- 層とクエリヘッドは 0 始まりで、一覧または `"all"` を指定します。位置範囲は半開区間で、BOS/EOS などの制御トークンも位置に数えます。生の範囲を使う場合は `layout_id` が必須です。
- 範囲のほかに `{"kind":"all"}`、`{"kind":"modality","modality":"image"}`、`{"kind":"part","part":1}` で指定できます。連続するテキストパートは連結して一度にトークン化し、その範囲に各パート番号を付けます。メディア由来の制御トークンには `control` と元のパート番号を付けます。動画の展開後もフレームを元のパート番号で選択できます。
- マスクはメディア展開後の埋め込みバックボーンに適用します。既定では全てのキーが閉じた行は項目エラーです。範囲外の座標やパディング後に 256 MiB を超える追加マスクも拒否します。

### テキストの観測と摂動

以下のオプションはテキスト専用です。利用できる機能と上限は `list_models` の各モデルの `text_experiments` で確認できます。まず `inspect_input` に `{"model":"embeddinggemma2","input":"red apples. The cat sleeps.","include_tokens":true}` を渡します。`tokens[i]` は実際のトークン ID `token_ids[i]` の表示用文字列です。付加された制御トークンも含み、単独で UTF-8 にならないピースは各バイトを `<0xHH>` で表します。位置の比較には ID を使ってください。`include_tokens` を省略しても、テキストでは位置表、`formatted_text`、`resolved_spans` を返します。

`embed`、`embed_batch`、`embed_mask_sweep`、`start_mask_sweep_job` で以下を使えます。範囲はすべて 0 始まり、終了位置を含まない `[start, end)` です。`embed_batch` は共通の引数に加えて、各 `{"input": ...}` の中で個別に上書きできます。大きな観測値は永続ジョブには保存しません。

| 引数・応答 | 意味 |
|---|---|
| 応答の `raw_norm` | フル次元の L2 正規化直前のノルム。常にテキスト推論で取得 |
| `pool_span` | 指定範囲のトークン出力を等重みで平均してから L2 正規化。省略時は Qwen3 が末尾、ほかはモデル既定の平均 |
| `pooling_override` | `mean`、`last`、`first`、`max` のいずれかで全体または指定範囲をプール。制御トークンも対象。`max` は成分ごとの最大値 |
| `position_ids` | RoPE の位置だけを上書きする非負の int32 配列。長さは BOS/EOS を含む `token_count` と一致させる。EmbeddingGemma 2 と Qwen3 で使用可。絶対位置埋め込みの E5 と MiniLM ではエラー |
| `reset_span_positions` | 1 つのスパン内を 0 から再採番。範囲外は元の位置。`position_ids` と排他。いずれの指定も KV の配置や因果・局所窓の境界を変更しない |
| `layer_probe_layers` | 重複のない層番号。指定順に各ブロック出力のプール結果を `layer_probes` の `layer`、`dimension`、`raw_norm` で返す。モデル末尾の正規化・射影前。`return_layer_vectors: true` で未正規化の `vector`（f32_base64）も追加。トークン行数の枠は消費しない |
| `return_token_states_span` | `token_states` に最終層の正規化後、出力投影前の隠れ状態を返す。全項目の合計で最大 2,048 行 |
| `attention_stats: true` | 層・クエリヘッド順の `attention_stats` 配列。各行は `layer`、`head`、全クエリで平均したエントロピー `mean_entropy`（自然対数）と `mean_first`、`mean_last`、`mean_self` を含む。先頭が BOS、末尾が EOS の場合に限り `mean_bos`、`mean_eos` に該当する重みを返し、該当しない方は `null` |
| `pad_gemm_rows` | EmbeddingGemma 2 のみ。量子化された射影のトークン行数を一時的に4の倍数へ揃え、直後に余分な行を除く。既定は `false` |
| `span_pairs` | 固有名付きの `query_span` と `key_span` を最大 8 組指定。各層・各ヘッドの `attention_stats` に `span_mass` を名前別に返す。キー方向に確率を合計し、クエリ方向に平均。単独指定時は従来の統計を省略し、`attention_stats: true` を併用すると両方返す（既定粒度） |
| `span_pairs_granularity` | 既定は `head`。スパン間の重みだけを層別または全体で平均する場合は `layer` または `summary` を指定 |

`token_states.data` は行ごとに並べた little-endian float32 の Base64 です。`encoding` は `f32_base64`、形状は `[end-start, token_states.dimension]` です。`list_models` の `state_dimension` でも行の幅を確認できます。EmbeddingGemma 2 は 512 次元の隠れ状態を 768 次元に投影してからプーリングします。Qwen3 は 1,024 次元、E5 と MiniLM は 384 次元で隠れ状態と埋め込みの幅が同じです。

```python
import base64
import struct

def token_rows(result):
    state = result["token_states"]
    return list(struct.iter_unpack(f"<{state['dimension']}f", base64.b64decode(state["data"], validate=True)))
```

#### 文字からスパンを指定する

プール、最終隠れ状態、RoPE の再採番、スパン間の集計、ルールの `query` と `key` で同じ指定が使えます。

- `[1,3]` は制御トークンを含むトークン座標です。マスクで範囲を反転するには `{"kind":"range","start":1,"end":3,"invert":true}` を使います。マスクに生の座標があれば必ず `layout_id` を併記します。
- `{"match_text":"川のバンク沿い","occurrence":0}` は `formatted_text` で左から重なりなしに数えた完全一致です。省略時は最初の一致を使います。`{"char_span":[0,7]}` は `formatted_text` の Unicode コードポイント単位です。連続するテキストパートは連結します。
- 指定した文字と重なるトークンを丸ごと含めます。日本語の一部を含む大きなピースや、複数のバイトに分割された文字も対象です。実際の区間は `resolved_spans.pool_span`、`resolved_spans.return_token_states_span`、`resolved_spans.rules`（ルールの `index` 付き）、`resolved_spans.span_pairs` などに配列で返します。正規化後のトークン列を照合できない場合や一致がない場合は入力エラーです。

次の `embed` の例では、2 回目の「バンク」から「川」への参照にだけバイアスを加え、全 96 ヘッドで重みを計測します。

```json
{
  "model": "embeddinggemma2",
  "input": "川のバンク沿いに立つ。バンクに戻る。",
  "pool_span": {"match_text": "バンク", "occurrence": 1},
  "pooling_override": "mean",
  "mask": {"rules": [{
    "bias": -2.0, "layers": [5], "heads": [1],
    "query": {"match_text": "バンク", "occurrence": 1},
    "key": {"char_span": [0, 1]}
  }]},
  "span_pairs": [{
    "name": "bank_to_river",
    "query_span": {"match_text": "バンク", "occurrence": 1},
    "key_span": {"match_text": "川"}
  }],
  "layer_probe_layers": [5, 11, 17, 23]
}
```

この例では各行の `span_mass.bank_to_river` を比較できます。フルの重み行列は返しません。

#### スパン間の重みの集計

`span_pairs_granularity` で `attention_stats` の形が変わります。`layer` と `summary` は `span_pairs` が必須で、`attention_stats: true` と併用してもエントロピーなどは省略します。

| 指定 | 返却内容 |
|---|---|
| `head`（既定） | `[{"layer":0,"head":0,"span_mass":{"pair":0.4}}, ...]` |
| `layer` | `[{"layer":0,"span_mass":{"pair":0.4}}, ...]`。層ごとに全クエリヘッドの算術平均 |
| `summary` | `{"mean_all":{"pair":0.4}}`。全層の全ヘッドを等重みで平均。EmbeddingGemma 2 だけは同じ形式の `mean_full`（層 5, 11, 17, 23）と `mean_sliding`（残りの20層）も返す |

#### ヘッドのゼロ化と対角・補集合の指定

`mask.head_scales` は最大128件です。各要素の `layers` と `heads`はそれぞれ省略時に全層・全クエリヘッドを選びます。同じヘッドへの指定は順に乗算します。`scale` は有限な float32 です。0 は出力をゼロにし、1 はそのまま、2 は2倍です。全クエリで Value の加重和に掛けてから O 射影に渡します。その層の softmax 統計は倍率を掛ける前の値です。後続層の統計は変化し得ます。

以下は `embed_mask_sweep` で L23H1 のゼロ化と BOS だけを参照させた場合を比較する例です。

```json
{
  "model": "embeddinggemma2",
  "input": "東京の桜は春に満開になる。",
  "return_vectors": false,
  "span_pairs": [{"name":"tokyo_to_sakura","query_span":{"match_text":"東京"},"key_span":{"match_text":"桜"}}],
  "span_pairs_granularity": "summary",
  "masks": [
    {"name":"native","mask":{}},
    {"name":"zero","mask":{"head_scales":[{"layers":[23],"heads":[1],"scale":0.0}]}},
    {"name":"bos_only","mask":{"rules":[{"action":"block","layers":[23],"heads":[1],
      "query":{"kind":"all"},"key":{"special":"bos","invert":true}}]}}
  ]
}
```

- 既定の `mask.allow_empty_row: false` では可視キーが0個の行を拒否します。`true` ならその行の全確率と Value の加重和をゼロにします。その行のエントロピー・全キーへの重みも0で、クエリ数で平均するときには行数に含めます。
- `{"action":"block","query":{"kind":"all"},"diagonal":true}` は全対角成分だけを閉じます。`{"bias":-2,"query":{"match_text":"桜"},"diagonal":true}` は「桜」の自己参照だけを弱めます。`key` を併記したときは両範囲の共通部分の対角のみを操作します。
- ルールの `query` と `key` では `{"special":"bos"}`、`{"special":"eos"}` を `layout_id` なしで指定できます。語彙の BOS が先頭、EOS が末尾に実在するときだけ選択します。不在時は入力エラーです。たとえば固定版 Qwen3 の通常のテキスト入力には先頭 BOS がありません。
- ルールのオブジェクト形式のセレクタに `"invert":true` を付けると、制御トークンを含む全実トークンから選択部分を除きます。`resolved_spans.rules` で補集合は `[[0,1],[11,12]]` のような区間配列です。空の補集合や解決不能な指定はエラーです。手動のトークン座標には従来どおり `layout_id` が必要です。

次の `embed` は対象の文字列から外への参照を全層で閉じ、RoPE の位置を揃えます。

```json
{
  "model":"embeddinggemma2",
  "input":"猫。東京の桜は春に満開になる。",
  "mask":{"rules":[{"action":"block","query":{"match_text":"東京の桜は春に満開になる。"},
                    "key":{"match_text":"東京の桜は春に満開になる。","invert":true}}]},
  "pool_span":{"match_text":"東京の桜は春に満開になる。"},
  "reset_span_positions":{"match_text":"東京の桜は春に満開になる。"},
  "pad_gemm_rows":true,
  "layer_probe_layers":[0,7,8,23]
}
```

比較する全入力で `pad_gemm_rows` を同じ値にします。固定した ARM64 の量子化カーネルでは4行単位の処理と端数の処理に丸め差があります。1スレッドでも生じる差です。検証用の行追加はトークン数、位置、マスク、KV 配置に影響しません。あらゆる入力や CPU でのビット一致は保証しません。

#### プリセットとスイープ

`mask` の `preset` は省略時に `native`、`rules` は空配列です。プリセットの `layers` と `heads` はマスク直下に置きます。どちらも省略時は `"all"` です。後から適用する各ルールには独立した `layers` と `heads` を指定できます。例えば EmbeddingGemma 2 の全域アテンション層だけで参照を制限するには、`embed_mask_sweep` を次のように呼びます。

```json
{
  "model": "embeddinggemma2",
  "input": "red apples. The cat sleeps.",
  "masks": [
    {"name": "baseline", "mask": {"preset": "native"}},
    {"name": "full-only", "mask": {"preset": "self_only", "layers": [5, 11, 17, 23]}},
    {"name": "radius-two", "mask": {"preset": "window", "window_size": 2}}
  ],
  "pool_span": [1, 3],
  "return_token_states_span": [1, 3],
  "encoding": "f32_base64"
}
```

| `preset` | 選択した層とヘッドでクエリ位置 q が参照できるキー位置 k |
|---|---|
| `native` | モデル既定。明示的な介入がなければ `mask_id` は `null` |
| `causal` / `reverse_causal` | k ≤ q / k ≥ q |
| `self_only` / `hollow` | k = q / k ≠ q |
| `window` | 距離が `window_size` 以下。半径 0 は対角だけ。半径は 0〜2,048 |
| `drop_bos` / `drop_eos` | 既定のマスクから他の位置が先頭 / 末尾を参照する辺を削除。制御トークンの有無にかかわらず位置で判定 |

方向・対角・窓のプリセットは実トークン間の可視範囲を置き換えます。Qwen3 の未来側や EmbeddingGemma 2 の局所窓の外も開き得ます。パディングは対象外です。最終的に可視キーがない行は既定でエラーです。例として 1 トークンだけの `hollow` が該当します。

同期スイープは固有の名前を持つ最大 32 条件を順番に処理し、`items` に `index`、`name` と結果または `error` を返します。比較時は `mask_id` に加え、位置、プーリング範囲と `engine_id` も記録します。

```json
{
  "model": "embeddinggemma2", "input": "The river bank is a popular spot.",
  "masks": [
    {"name": "native", "mask": {}},
    {"name": "local", "mask": {"preset": "window", "window_size": 2}}
  ],
  "return_vectors": false,
  "reference_texts": ["The river flows.", "I deposited cash at a bank."],
  "time_budget_sec": 20
}
```

- `return_vectors` は既定で `true` です。`false` の場合は埋め込みを省き、識別情報、`raw_norm`、`cos_vs_native`、`cos_vs_refs` と明示した統計・層ノルムを返します。トークン状態や層ベクトルの要求とは併用できません。
- すべての条件に共通の `formatted_text`、`dimension`、整形済みの `reference_texts`（指定時）はトップレベルに1回だけ返します。対象の処理が成功すると `token_count` と名前付きの `resolved_spans` が付き、規則や観測の解決結果は各項目に付きます。非同期では取得時に確認できます。
- `reference_texts` は最大 16 件です。類似度は float32 の返却ベクトルと同じ値から計算します。native は対象と同じ位置・プール設定でマスクだけを外します。参照文は既定ではマスク・位置・スパン指定なしで全文を埋め込み、明示した `pooling_override`、`pad_gemm_rows`、`output_dim` は共通です。`cos_vs_refs` は入力順、参照なしでは空配列です。参照文を指定すると通常のベクトル返却時にも類似度が付きます。
- `apply_mask_to_refs: true` では各条件と同じプリセットとヘッド倍率で各参照文を再計算します。参照文が必要です。`rules` が1件でもあるマスクや `layout_id` は受付時に拒否します。参照文の件数に応じて計算時間が増えるため、多数の比較には非同期掃引を使います。
- `time_budget_sec` は正の秒数です。キュー待ち、モデルのロード、比較用の推論を含みます。同期では設定した同期上限までです。予算を指定した場合、または同期上限に近づいて途中で終了した場合は、`partial`、`completed_count`、`remaining_indices` を返します。項目エラーも完了数に含みます。返却済みの `items` は入力順の先頭部分です。0 件でも正常応答です。未返却分は元の `masks` から該当インデックスを選んで再送できます。期限時点で処理中の 1 件はワーカー側で終了を待つことがあり、返却済みの結果には加えません。

#### 非同期のマスク掃引

`start_mask_sweep_job` は同じ引数で最大 128 条件を受け付けます。上の例で長時間動かす場合は `time_budget_sec` を外します。`get_mask_sweep_job` に `{"job_id":"発行されたID","offset":0,"limit":16}` を渡し、`next_offset` を次の `offset` に使います。通常は1〜32件で、約 4 MiB を目安に区切ります。1 件がこれを超えるときは単独で返します。実行中に未取得の項目がなければ同じ位置で再照会します。`next_offset: null` が終端です。`state` は `queued`、`running`、`completed`、`partial`、`failed` のいずれかです。進捗はジョブ全体に対する値です。失敗時の `error` と項目単位の `error` を確認してください。

開始時に `return_vectors: false` を指定すると、ジョブのトップレベルに `native_summary` が付きます。準備中は `null`、準備後は無介入時の `raw_norm`、`cos_vs_refs`、`layer_probes` です。位置やプール条件は対象文と共通で、参照文もマスクを外します。参照文や層を指定しなかった場合の各配列は空です。

`get_mask_sweep_job` で `include_resolved_spans: false` を指定すると共通部分と各項目の `resolved_spans` を省略します。既定は `true` です。ベクトルなしのジョブに対して位置情報も省略する場合に限り、`{"job_id":"発行されたID","limit":128,"include_resolved_spans":false}` で最大128件を一度に取得できます。サイズ上限と `next_offset` は引き続き確認します。同じジョブを後から位置情報付きで再読できます。

同時実行 1 件、実行中を含め保持 8 件、保存結果は 1 件 24 MiB までです。容量を超えると `result_limit` で終了し、保存済みの項目は取得できます。完了後は既定 900 秒で自動破棄します。再起動すると結果も実行中のジョブも失われます。開始操作は非冪等です。永続ジョブ用の取得・取消ツールとは ID を共有しません。

### ロードとジョブ

フロントの起動時点でワーカーは空です。入力の検査、同期埋め込み、またはジョブの最初の項目を処理するときにモデルをロードします。重みは初回ロード時にハッシュを検証します。ワーカーは 1 プロセス・1 スロット・既定 CPU 4 スレッドで、同じモデルを使う間は再利用します。EmbeddingGemma 2 のテキスト用ワーカーはメディアが必要になると projector 付きに切り替わり、そのワーカーはテキストにも使えます。

アイドル時間は既定 300 秒です。`~/.config/embedding-mcp/service.env` に例えば `EMBED_MCP_IDLE_SECONDS=1200` を指定し、実行・待機中の要求と未完了ジョブがないことを確認してからサービスを再起動すると、20 分まで延長できます。設定範囲は 1〜86,400 秒、優先順位は `--idle-seconds`、環境変数、既定値の順です。`runtime_status.idle_limit_seconds` で有効値を確認できます。

アイドル期限に達するか、ホストの `MemAvailable` が 3 GiB 未満になった場合に、実行中の項目の境界でワーカーを終了します。メモリが回復するとバックグラウンドジョブが再開します。ステータス取得と結果取得はワーカーを起動しません。非同期ジョブ処理中も項目の境界で同期呼び出しを優先します。

同期処理と掃引ジョブの設定は `~/.config/embedding-mcp/service.env` または起動引数で変更できます。起動引数を優先し、再起動後に `runtime_status` で確認します。

| 環境変数 | 起動引数 | 既定値と範囲 | 確認先 |
|---|---|---|---|
| `EMBEDDING_THREADS` | `--threads` | 4、1〜4。単体とバッチ両方に適用 | `threads` |
| `EMBEDDING_SYNC_TIMEOUT_SEC` | `--sync-timeout-sec` | 240 秒、1〜3,600 秒。キュー待ちとロードを含む | `sync_timeout_sec` |
| `EMBEDDING_SWEEP_JOB_TTL_SEC` | `--sweep-ttl-sec` | 900 秒、1〜86,400 秒。掃引終了から計算 | `sweep_jobs.ttl_sec` |

ワーカーの起動後の準備待ちは 60 秒、非同期ジョブは 1 項目につき 180 秒の期限があります。llama.cpp b12110 の HTTP 読み書きは既定 3,600 秒です。Uvicorn の `timeout_graceful_shutdown=8` は終了時だけ適用されます。[Caddy のサイト設定](deploy/embedding-mcp.caddy) に POST 応答期限の明示指定はありません。クライアントや別のプロキシの制限はアプリ側の設定では変わりません。Python MCP SDK 1.30.0 の既定の読み取りは 300 秒です。延長する場合は `streamable_http_client` に `http_client=httpx.AsyncClient(timeout=httpx.Timeout(30, read=420))` のように管理下のクライアントを渡し、セッション・個別の呼び出し期限も確認してください。期限が不明のクライアントでは非同期掃引を使います。

`submit_embedding_job` の永続ジョブは `~/.local/state/embedding-mcp/embeddings.sqlite3` に保存します。同じキーと同じ入力を再送すると同じジョブ ID が返り、異なる入力では競合になります。最大 8 件の未完了ジョブと計 128 件のジョブを保持します。完了・取消・失敗から 24 時間は結果を再取得できます。カーソルは対象ジョブに結び付きます。再起動時は確定済みの結果を保持し、同一のエンジンとモデルで次の未完了項目から進めます。ジョブの途中でエンジンのバイナリや重みの固定情報が変わった場合は、そのジョブを `identity_changed` として終了します。

### OpenAI 埋め込みモデル

ローカル 4 モデルに加えて、`text-embedding-3-small`（1,536 次元 / 8,191 トークン）と `text-embedding-3-large`（3,072 次元 / 8,191 トークン）を利用できます。`~/.config/embedding-mcp/service.env`（権限 `0600`）に `EMBED_MCP_OPENAI_ENV_FILE=/home/ubuntu/.hermes/.env` を指定すると、対象ファイル（`0600` 検証済み）から `OPENAI_API_KEY` のみを読み込みます（他キーは環境へ読み込みません）。

- 対応: `embed`、`embed_batch`、`compare_texts`、`embed_set`、`submit_embedding_job` 系、`inspect_input`（`cl100k_base` で完全オフライン・API 課金なし）。`output_dim` / `output_dims` の切り詰めはローカルで L2 再正規化して行います。
- キャッシュ: OpenAI 呼び出しのフル次元 float32 ベクトルをホット LRU（最大 1,024 件）＋永続 SQLite（`~/.local/state/embedding-mcp/openai_cache.sqlite3`、権限 `0600`）に自動キャッシュします。キャッシュキーは `(schema_version, backend, base_url, api_model, encoding_format, upstream_params, formatted_text)` の正規化 JSON の SHA-256 で、平文入力や API キーは保存しません。`output_dim` / `output_dims`・`encoding`（`float` / `f32_base64`）・全 5 ツール間で共有し、バッチ内重複排除と同時実行の singleflight 合流を行います。エラー応答はキャッシュしません。
- 制御と確認: `embed`、`embed_batch`、`compare_texts`、`embed_set`、`submit_embedding_job` の `use_cache: false` でキャッシュ読取をバイパスして最新ベクトルで上書きします（ローカル CPU モデルでは無視されます）。OpenAI の項目応答に `cached`（真偽値）、`compare_texts` / `embed_set` に `cache_hits` と `api_inference_count`、`runtime_status` に `openai_cache`、`list_models` の `text_experiments` に `cache_enabled` を返します。
- 上限設定（`service.env` / 起動引数、いずれも `0` で該当無効化）: `EMBED_MCP_OPENAI_CACHE_MAX_ENTRIES` / `--openai-cache-max-entries`（既定 `32768`）、`EMBED_MCP_OPENAI_CACHE_MAX_BYTES` / `--openai-cache-max-bytes`（既定 256 MiB）、`EMBED_MCP_OPENAI_CACHE_TTL_SECONDS` / `--openai-cache-ttl-seconds`（既定 `0` = 無期限）。
- 非対応（`unsupported_feature` / `unsupported_modality` で API 呼び出し前に拒否）: アテンションマスク、スパン/層/ヘッド操作、`embed_mask_sweep`、`start_mask_sweep_job`、`inspect_sequence_set`、`embed_sequence_set`、メディア入力。
- `raw_norm` は OpenAI API が返さないため `null` です。

### 独立トークナイザー実験

`list_tokenizers`、`tokenize`、`detokenize`、`compare_tokenizers`、`inspect_vocab` は `llama.cpp` ワーカーや GGUF 重みを使わず、Python フロント内の `tiktoken` / `tokenizers` でオフライン実行します。実行中の埋め込みジョブをブロックせず、ワーカーも起動しません。

対象は [アセットロック](../assets.lock.json) の `tokenizers` グループで SHA-256 固定した 13 種です（`o200k_base`, `cl100k_base`, `gpt2`, `qwen3`, `deepseek_v3`, `llama3`, `gemma3`, `mistral_tekken`, `xlm_roberta`, `bert_base_uncased`, `mbert_cased`, `mt5`, `llm_jp_3`）。既定では `add_special_tokens=false`・`allow_special_tokens_in_text=false` で、入力中の `<|endoftext|>` や `<bos>` は通常テキストとして扱います。単独で UTF-8 にならないバイト断片は `<0xHH>` で表示し、`utf8_split_count` に件数を返します。

### 再検証

`service/.venv/bin/python service/verify.py sequences --out runs/sequences.json` は、実クライアントで件数上限、100列の置換、親内の開閉、成分表現、従来の矩形マスクと仮想窓を検査します。`service` と `all` は構造化ジョブの途中再起動とページ再取得も検査します。

`service/.venv/bin/python service/verify.py tasks --out runs/tasks.json` は全モデルのプレフィクス、名前による位置と手動座標の一致、遮断、2種類の類似度比較、次元別の手計算との一致、同期・非同期の掃引と実際のワーカー推論回数を確認します。

`service/.venv/bin/python service/verify.py heads --out runs/heads.json` は4モデルでヘッドのゼロ化・増幅、空行、集計を確認し、EmbeddingGemma 2 で簡略指定と従来の位置指定の一致、1・4スレッドでの隔離、21条件の応答サイズ、参照文、128条件の1ページ取得、2,047トークンの実行を確認します。数値の再現条件はこのホストの固定した CPU と重みに依存します。

`service/.venv/bin/python -m unittest discover -s service -v` は重みなしで入力検証、文字の対応付け、部分返却、保持上限を確認します。`service/.venv/bin/python service/verify.py mechanisms --out runs/mechanisms.json` は実モデルを使って、バイアスの連続性、スパン間の重み、RoPE、層ごとの観測、各プーリング、コサイン類似度、時間予算、非同期掃引の優先順位と破棄を検証します。

`service/.venv/bin/python service/verify.py experiments --out runs/attention.json` は専用のポートと一時 DB を使い、[旧版の応答記録](../fixtures/embedding-mcp-v1.json) と重み・トークン配置・ベクトルを照合し、現行の位置 ID とマスク ID を検証します。4 モデルのプリセット、スパン平均、トークン状態、アテンション統計、EmbeddingGemma 2 の非対称遮断、32 条件のスイープを検証します。旧版のベクトルのハッシュはこの ARM64 ホストの固定モデルと 4 スレッドで採取した値です。別の CPU やコンパイラでは浮動小数点の最下位ビットに差が出る可能性があります。

`python3 experiments/fetch.py runtime` で比較用の上流実行ファイルを用意します。`service/.venv/bin/python service/verify.py all --out runs/mcp-verification.json` で、固定した 4 モデルの出力比較、マスクの適用、1,000 件の再開、保持期限、アイドルとメモリ閾値を検証します。`native` と `service` で範囲を分けられます。フロントやスケジューラーの変更は、隔離されたポートと状態ディレクトリを使う `service/.venv/bin/python service/verify.py service --items 32` から確認できます。

[初回の検証結果](../results/2026-11-09-embedding-mcp.json) に、配備版の比較と再起動試験、および先行ビルドでの 1,000 件の復旧を記録しています。

### 外部の接続経路

- **Caddy** — `~/caddy/Caddyfile` から `~/.config/embedding-mcp/caddy-import.caddy` を読み込み、同じディレクトリの `site.caddy` に既存の許可リストを渡します。`site.caddy` は [テンプレート](deploy/embedding-mcp.caddy) から生成したリリース内の設定のコピーです。設定変更時は Caddyfile 全体を検証してから reload します。
- **ChatGPT Secure MCP Tunnel** — 専用トンネルの ID を用意します。このホストの既存プロファイルが共有するランタイムキー参照は `file:$HOME/.config/tunnel-client/secrets/runtime-api-key` です。既存の `tunnel-client@.service` を使います。トンネルの転送先は `http://127.0.0.1:18765/mcp` です。インストール済みの CLI では次の形で専用プロファイルを作成できます。

```bash
tunnel-client init --profile embedding-mcp --tunnel-id "$EMBED_MCP_TUNNEL_ID" \
  --mcp-server-url http://127.0.0.1:18765/mcp \
  --control-plane-api-key-ref "$EMBED_MCP_RUNTIME_KEY_REF" \
  --health-listen-addr 127.0.0.1:0
systemctl --user enable --now tunnel-client@embedding-mcp.service
```

トンネル ID の作成に使う管理鍵はランタイムキーと別です。作成後は、ChatGPT のアプリ設定で同じ専用トンネルを選びます。

任意の Bearer 認証を有効にするには、サービスユーザーだけが読めるファイルにトークンを置き、`~/.config/embedding-mcp/service.env` の `EMBED_MCP_BEARER_FILE` に絶対パスを指定します。Caddy 経由のクライアントは `Authorization: Bearer …` を送り、トンネルはランタイムと発見用の両方に同じ Authorization ヘッダーの秘密参照を設定します。トンネル用参照ファイルには `Bearer ` を含む値を入れます。

Caddy の `/mcp` には、Gemini の POST を観測した `66.249.82.128/27` と、HEAD・GET を観測した `108.177.69.32/29` を追加しています。後者は Google が案内する `108.177.64.0/20` の一部です。[Google のフェッチャー IP 範囲](https://developers.google.com/static/crawling/ipranges/user-triggered-fetchers-google.json) · [Connected Apps の接続要件](https://developers.google.com/connected-apps/gpc/prerequisites)

Caddy は公開ルート `/` で [ランディングページ](web/index.html) を配信します。ページを開くと `/models.json` から最新の一覧を取得します。この読み取り専用のルートは MCP の `list_models` と同じ処理を使い、重みが配置されているモデルの表示用情報を返します。ページとアセットは `service/web/` にあり、配信前のビルドは不要です。

Caddy とトンネルの利用者は同じジョブとメディアの保管領域を共有します。

### ツール呼び出しのログ

アプリは `tools/call` ごとに `mcp_tool_call` の JSON を journal に記録します。`request_id` は Caddy 経由ならアクセスログの `uuid` と一致し、直接接続ならアプリが生成します。`is_error` は MCP の `isError` に対応します。バッチとジョブ結果ページは `items` と `item_errors` でも結果を集計します。

`duration_ms` は SDK がツール要求を処理した時間です。同期処理では、最初の項目が実行に入るまでの `queue_wait_ms`、ファイル検証やモデルのロードを含む `worker_prepare_ms`、推論または入力検査を含むワーカーとの往復 `worker_request_ms` を、到達した段階に応じて記録します。

```bash
journalctl --user -u embedding-mcp.service --since '1 hour ago' -o cat \
  | sed -n 's/^INFO __main__ mcp_tool_call //p' | jq -c .
jq -c 'select(.uuid == "<request_id>") | {uuid, status, duration}' ~/caddy/logs/embedding-mcp-access.log
```
