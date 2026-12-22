# CPU テキスト埋め込み推論ベンチマーク 最終正本報告書 (Authoritative Final Report)

**実施日**: 2026-11-09  
**対象リポジトリ**: [TakashiSasaki/embedding-mcp](https://github.com/TakashiSasaki/embedding-mcp) (HEAD コミット: `114a43c09159dffe8e8dd21b01e70acaaae225f0`)  
**配置先ディレクトリ**: `benchmark-results/20261109-text-small/`  
**文書位置づけ**: 本報告書は初報 `REPORT_JA.md`、補遺 `REPORT_JA_ERRATA.md`、および長文初報 `long-context/REPORT_LONG_CONTEXT_JA.md` を全面的に改訂・置換する**正本（Authoritative Report）**です。

---

## 1. エグゼクティブサマリー

本検証では、リポジトリ [TakashiSasaki/embedding-mcp](https://github.com/TakashiSasaki/embedding-mcp) の既存キャッシュ環境およびモデル重みを活用し、CPU 環境（ARM Neoverse-N1 4コア）におけるテキスト専用埋め込み推論のベンチマークを実施しました。独立レビューによる指摘を受け、グラフ軸目盛りの修正、サーバ実測メモリの直接サンプリングと保存範囲の開示、全文入力および全トークン ID の保存、単一の 8,192 トークン追加確認検証、および過大主張の是正を反映しました。

### 主要な検証結果の要約
1. **小型モデル (`multilingual-e5-small`)**:
   - 公式最大長 512 トークン（contracts 上限 511）の範囲内で 24 条件（トークン長 32/128/511、バッチ 1/4、スレッド 1/2）各 5 回反復、計 130 試行を実施。
   - PyTorch（プロセス内 FP32）と llama.cpp（HTTP 経由 GGUF F16）の同一 3 テキストによる数値比較（[numerical_parity_result.json](numerical_parity_result.json)）において、トークン ID 列一致率 100%、コサイン類似度 `0.99928873` 〜 `0.99955920`、最大絶対誤差 `0.00504330` 〜 `0.00701249` を観測。最小コサイン類似度は 0.9993 未満（`0.99928873`）であり、差異は FP16 によるもののみに限定されず、トークナイザ処理系やプーリング積算精度等の差異も含まれます。
   - ベースライン前後ドリフトは `-5.73 ms`（`-5.23%`）。この微小短縮の真因は不明（キャッシュ効果や安定化等の特定要因と断定することは不可）であり、かつ物理温度センサ未取得のためサーマルスロットリングや微小競合の有無は評価対象外（throttling not assessed）として記録。
2. **長文脈モデル (`EmbeddingGemma 2`)**:
   - 公式モデルカード（リビジョン `a40c9cf931b6be49eb2f10b8098c1737bb526ee6`）の上限仕様は **8,192 トークン**（ローカル `contracts.py` では内部制限として 2,048 トークン指定）。
   - GGUF ヘッダメタデータより、全 24 層中 20 層が局所窓アテンション（Sliding Window = 1,024 トークン）、4 層（Layer 5, 11, 17, 23）が全域フルアテンションのハイブリッド構造であることを確認。
   - **本計測シリーズ（Original Series）**: 8,192 トークンは所要時間 **153.40379 秒**（153.40 秒）、スループット **53.4 tokens/s**（n=1、計算バジェット制約による）。
   - **別個の単一確認検証（Separate Confirmation）**: 8,192 トークン順伝播（`-c 8192 -b 8192 -ub 8192 -t 2`）を別途 1 回実施し、所要時間 **154.84 秒**、スループット **52.91 tokens/s**、API 応答の `usage.prompt_tokens = 8192` を確認。これは全トークンが切り捨てなく処理されたことを強く支持（strongly supports no truncation）します。
   - **サーバ実測メモリ**: 別個の確認検証実行中（PID 523443）において、直接サンプリングにより実測ピーク **VmRSS = 1,760.39 MiB / VmHWM = 1,760.39 MiB** を記録（本計測シリーズ時のメモリ値ではなく、別個の確認検証時の実測値）。サンプリングは順伝播中に計 1,544 回実施され、プロファイル JSON には先頭 10 点および末尾 10 点（計 20 点）の抜粋を保存・開示しています。

---

## 2. 実行環境とハードウェア・cgroup 仕様

詳細データ: [environment_corrected.json](environment_corrected.json)

### (1) ハードウェア及び OS
- **CPU**: ARM Neoverse-N1（`lscpu` より確認: Vendor ARM, Architecture aarch64, Model 1, Stepping r3p1）
- **コア数**: 4 物理コア / 4 論理 CPU（1 ソケット、1 スレッド/コア、ハイパースレッディングなし）
- **クロック / BogoMIPS**: 50.00 BogoMIPS
- **RAM 容量**: 24,550 MB（実効物理メモリ 23,974.9 MiB）
- **OS**: Ubuntu 24.04.5 LTS (Noble Numbat), Linux カーネル `6.17.0-1011-oracle` (aarch64)
- **アクセラレータ**: 演算用 GPU は非検出（Compute GPU not observed; `virtio-gpu` ディスプレイコントローラのみ）。

### (2) インストール済み主要ライブラリ・ランタイム実測バージョン
- **Python**: 3.12.3
- **PyTorch**: `2.15.0+cpu`
- **Transformers**: `5.14.0`（初報 `environment.json` の `'transformers'` 文字列誤記を是正）
- **Tokenizers**: `0.22.2`
- **SentencePiece**: `0.2.3`
- **llama-server**: `0.9.0-dev+local.6a9045a9e9b2` (llama.cpp b12110 上流コミット `cd959bae99ff4bed22bef2604f45241c09bbb8c8`)

### (3) cgroup v2 コントローラー階層と制限値（生エビデンス照合）
実行プロセスの cgroup パス:  
`0::/user.slice/user-1001.slice/user@1001.service/app.slice/app-tunnel\x2dclient.slice/tunnel-client@agy.service`

祖先階層のコントローラー制限値の全件照合結果:
- `/sys/fs/cgroup`: `cpu.max = max 100000`, `memory.max = max`
- `/sys/fs/cgroup/user.slice`: `cpu.max = max 100000`, `memory.max = max`
- `/sys/fs/cgroup/user.slice/user-1001.slice`: `cpu.max = max 100000`, `memory.max = max`
- `/sys/fs/cgroup/user.slice/user-1001.slice/user@1001.service`: `cpu.max = max 100000`, `memory.max = max`
- `/sys/fs/cgroup/user.slice/user-1001.slice/user@1001.service/app.slice`: `cpu.max = max 100000`, `memory.max = max`, `cgroup.subtree_control = memory pids`
- `/sys/fs/cgroup/.../app-tunnel\x2dclient.slice`: `memory.max = max`（親 `app.slice` で `cpu` がサブツリー委譲されていないため `cpu.max` ファイルは非存在）
- `/sys/fs/cgroup/.../tunnel-client@agy.service`: `memory.max = max`
- **判定**: 全祖先レベルにおいて CPU クォータおよびメモリ上限はいずれも `max`（無制限設定）であり、明示的な cgroup スロットリングは課されていません。ただし、cgroup が無制限であることは同一ホスト上の他プロセスやバックグラウンド処理による競合（contention）が存在しないことを意味するものではありません。

---

## 3. 小型モデル基準ベンチマーク (`multilingual-e5-small`)

### (1) 計測スコープと留意点（交絡因子の明示）
- **PyTorch 側**: Python プロセス内（In-process）でトークナイズ、モデル順伝播、プーリング、L2正規化を個別計測。
- **llama.cpp 側**: ローカル HTTP サーバ（`llama-server`）に対する `/v1/embeddings` リクエスト。HTTP 通信、JSON シリアライズ/デシリアライズ、サーバ内部トークナイズ、順伝播、プーリング、クライアント応答パースを含むエンドツーエンド計測。
- **非加算性の注意**: llama.cpp 側でトークン数を事前確認するために呼び出した `/tokenize` HTTP プローブは独立した診断用リクエストであり、`/v1/embeddings` の実行時間に含まれる（加算される）ものではありません。
- **交絡因子の注意**: 「PyTorch FP32」と「llama.cpp GGUF F16」の比較は、推論エンジン（PyTorch C++ vs llama.cpp ggml）の違いと、数値精度・データ型（単精度 32-bit vs 半精度 16-bit）の違いが複合した「組み合わせ比較」です。

### (2) 数値等価性の検証結果（正本エビデンス: [numerical_parity_result.json](numerical_parity_result.json)）
同一の 3 種類のテキストを入力した際の埋め込みベクトルの実測値:

| 入力テキスト | トークン数 | トークン列一致 | コサイン類似度 | 最大絶対誤差 | PyTorch L2ノルム | llama.cpp L2ノルム |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| `query: 日本語の埋め込みと自然言語処理の評価` | **17** | **一致 (True)** | **0.99933995** | 0.00561890 | 1.00000003 | 1.00000002 |
| `query: Multilingual semantic search and dense retrieval benchmarks` | **19** | **一致 (True)** | **0.99955920** | 0.00504330 | 0.99999997 | 1.00000001 |
| `passage: 京都の寺院と歴史的建造物を巡る散策コース。` | **20** | **一致 (True)** | **0.99928873** | 0.00701249 | 1.00000001 | 0.99999999 |

- トークン数は `numerical_parity_result.json` の実測通り 17, 19, 20 トークン（初報の誤記 14/21 を是正）。
- 最小コサイン類似度は **`0.99928873`** であり、0.9993 未満の値が含まれます。
- これらの微小差異は単に FP16 量子化によるもののみに帰属させることはできず、内部の積算精度、BLAS 実装、プーリングの実装差異等も寄与し得る観測差です。

### (3) データ整合性監査（エビデンス: [aggregate_verification_report.json](aggregate_verification_report.json)）
- 130 件の [raw_measurements.json](raw_measurements.json) と 26 条件の [aggregate_summary.json](aggregate_summary.json) を全件照合。
- 件数、中央値、最小値、最大値、スプレッドの計算不一致件数は **0 件（100% 正確に一致）**。

### (4) ベースライン反復とドリフト検証
- 条件: PyTorch, Threads=1, Batch=1, Length=128 tokens
- **START（順序 0, 5回計測）**: 中央値 **109.56 ms**（スプレッド 1.34 ms）
- **END（順序 25, 5回計測）**: 中央値 **103.83 ms**（スプレッド 0.96 ms）
- **差分**: `-5.73 ms`（`-5.23%` の短縮）
- **評価**: 初報補遺にあった誤記（13.5 ms）を是正。観測された -5.23% の短縮要因は特定されておらず（キャッシュ効果等の特定要因と断定することは不可）、また直接の温度センサ情報がないため、サーマルスロットリングの有無は評価対象外（throttling not assessed）とします。

### (5) 修正済み可視化グラフ ([benchmark_comparison_corrected.svg](benchmark_comparison_corrected.svg) / [.png](benchmark_comparison_corrected.png))
- **Panel 1（Latency vs Length）**:
  - 実トークン長（32, 128, 511）に対応する線形 X 軸目盛り（128 の位置を線形比率 20.04% である x=192.2 に正確に配置）。
  - Y 軸目盛りを 0, 500, 1000, 1500, 2000, 2500 ms の等間隔に配置。
  - 各プロットに最小値〜最大値のスプレッド（分散）エラーバーを表示。
  - 凡例（Legend）を明確に配置。
- **Panel 2（Throughput）**:
  - Y 軸上限を 2,500 tok/s に拡張し、最大スループット（2060.7 tok/s）がクリップされずに全棒グラフと数値を表示。
  - 各棒グラフに `PT-T1-B1`, `LL-T2-B4` 等のバックエンド・スレッド数・バッチサイズを非曖昧にラベル表示し、凡例を付与。
- **Panel 3（Breakdown）**: PyTorch プロセス内の内訳（モデル単体、トークナイザ、プーリング）を表示。
- **Panel 4（Drift）**: 「throttling not assessed」と明記し、観測ドリフト `-5.23% (-5.73 ms)` を客観表示。

---

## 4. 長文脈ベンチマーク (`EmbeddingGemma 2`)

### (1) モデル同定と公式コンテキスト長・Attention 仕様
- **モデル**: `EmbeddingGemma 2` (GGUF Q8_0, 768 次元埋め込み, `.assets/embeddinggemma-2-Q8_0.gguf`)
- **公式モデルカード**: [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2) (リビジョン `a40c9cf931b6be49eb2f10b8098c1737bb526ee6`)
  - 公式仕様最大文脈長: **8,192 tokens**
- **ローカルリポジトリ契約**: `service/contracts.py` では、メモリ制約と SQLite インデックス保護（`INDEX <= 2048`）のため `max_tokens: 2048` と定義。
- **GGUF ヘッダ仕様と注意点**:
  - GGUF ヘッダの `gemma-embedding2.context_length: 262144` は RoPE スケーリング計算用の定数であり、動作保証値ではありません。
  - 特殊トークン（GGUF ヘッダ直読）: `BOS = 2`, `EOS = 1`, `UNK = 3`, `PAD = 0`, `MASK = 4`。
  - Attention 構造: 全 24 ブロック中、20 層が局所窓（Sliding Window = 1,024 トークン）、4 層（Layer 5, 11, 17, 23）が全域フルアテンション。

### (2) 全文テキスト保存とトークン構成（エビデンス: [long-context/full_input_documents_and_tokens.json](long-context/full_input_documents_and_tokens.json)）
- 512 / 2048 / 4096 / 8192 の全文テキストおよび全トークン ID 列を完全保存。
- **プレフィックスと境界トークン**:
  - 単独プレフィックス `"title: none | text: "`（特殊トークン付与時）のトークン ID 列:  
    `[2, 3250, 236787, 7293, 1109, 1816, 236787, 236743, 1]`（計 9 トークン、BOS=2 および EOS=1 を含む）
  - 連接時の文脈トークン ID 列では 8 番目のトークンが `23253` となり、プレフィックス単独時の `236743` から変化します。文脈依存のトークナイズ境界において境界を跨ぐ結合が生じるため、単独プレフィックスのトークン数を単純に減算して本文トークン数を特定することはできず、文脈全体のトークン ID 列として正確に記録。

### (3) 本計測シリーズと別個の追加確認検証

本検証では、初回長文脈ベンチマーク実行時の一連の計測（Original Series）に加え、検証性確認のための単一 8,192 順伝播確認検証（Separate Confirmation）を実施しました。過去のウォームアップや予備パイロットも存在します。

| 計測区分 | 系列長 | 計測回数 (n) | 所要時間 (Latency) | スループット | 備考 |
|---|:---:|:---:|:---:|:---:|---|
| **本計測シリーズ (Original)** | 512 | 3 | **4.23 秒** (中央値) | 121.0 tok/s | Warmup 1回 + 本計測 3回 (スプレッド 4.57 ms) |
| **本計測シリーズ (Original)** | 2,048 | 3 | **22.66 秒** (中央値) | 90.4 tok/s | Warmup 1回 + 本計測 3回 (スプレッド 15.68 ms) |
| **本計測シリーズ (Original)** | 4,096 | 3 | **55.22 秒** (中央値) | 74.2 tok/s | Warmup 1回 + 本計測 3回 (スプレッド 296.58 ms) |
| **本計測シリーズ (Original)** | **8,192** | **1** | **153.40379 秒** (153.40s) | **53.4 tok/s** | バジェット制約による 1 回計測 |
| **別個の確認検証 (Separate)** | **8,192** | **1** | **154.84 秒** | **52.91 tok/s** | 独立検証 run (`-c 8192 -b 8192 -ub 8192 -t 2`) |

- **切り捨て（Truncation）の評価**:
  - 別個の確認検証における API 応答 JSON（[long-context/verification_8192_response.json](long-context/verification_8192_response.json)）の `usage`:  
    `{"prompt_tokens": 8192, "total_tokens": 8192}`
  - llama.cpp ソースコード（`tools/server/server-task.cpp:1496` および `server-common.cpp:1597`）において、`usage.prompt_tokens` はモデル順伝播で評価されたトークン数（`tokens_evaluated`）を直接反映していることを確認。
  - 評価トークン数（8,192）が入力トークン数（8,192）と一致している事実は、サイレントな切り捨てなく全 8,192 トークンが処理されたことを**強力に支持（strongly supports no truncation）**します。
- **サーバ実測メモリ（直接サンプリング）**:
  - 別個の確認検証実行中（PID 523443）において、サーバプロセスの `/proc/PID/status` を 100ms 間隔でサンプリング（計 1,544 回）。
  - **開始時 VmRSS**: 650.29 MiB
  - **順伝播ピーク VmRSS**: **1,760.39 MiB**
  - **順伝播ピーク VmHWM**: **1,760.39 MiB**
  - **開示事項**: この実測ピークメモリは別個の確認検証時の値です（本計測シリーズ時のサーバメモリは未測定）。また、サンプリングは計 1,544 回実施されましたが、プロファイル JSON（[long-context/verification_8192_profile.json](long-context/verification_8192_profile.json)）には先頭 10 点および末尾 10 点（計 20 点）の抜粋を保存・開示しています。

### (4) 方法論的留保（Methodological Caveats）
1. 8,192 トークンは本計測シリーズ・別個の確認検証ともに n=1 のみであるため、ばらつき（分散）の推定値は存在しません。
2. 系列長を 512 → 2048 → 4096 → 8192 と昇順のみで実行したため、実行順序ドリフト（熱蓄積やシステム状態の変化）と系列長スケーリングが交絡しています。
3. 4 つの系列長のみから「局所窓アテンションによる $O(N)$ スケーリング」を因果的に結論づけることはできず、単なる観測傾向として留保します。

---

## 5. 初期 HTTP 500 エラーの原因と再発防止

初報予備テスト（`pilot_gemma_long.py`）において Target 8192 投入時に HTTP 500 エラーが発生した事象の記録（エビデンス: [long-context/diagnostic_http500_evidence.json](long-context/diagnostic_http500_evidence.json)）:

- **原因**: 概算の整数除算 `8192 // 5` で本文単語列を繰り返した結果、生成テキストが 8,199 トークンとなり、サーバ起動コンテキスト長 `-c 8192` を 7 トークン超過。llama-server が `Prompt tokens (8199) exceed server context size (8192)` として HTTP 500 を返送。
- **対策**: `/tokenize` エンドポイントへのフィードバックループを備えた `build_exact_token_inputs()` を使用し、目標トークン数（8,192 トークン等）に合わせた文字単位の調整を行うことで、コンテキスト長超過を防止。

---

## 6. 正本成果物一覧

### 小型モデルベンチマーク配下 (`benchmark-results/20261109-text-small/`)
1. [REPORT_FINAL_JA.md](REPORT_FINAL_JA.md): 本正本報告書
2. [README.md](README.md): 総合インデックス
3. [environment_corrected.json](environment_corrected.json): 修正済み環境・cgroup 祖先全階層・ライブラリ情報
4. [generate_corrected_charts.py](generate_corrected_charts.py): 小型修正チャート生成スクリプト（リポジトリ相対パス）
5. [benchmark_comparison_corrected.svg](benchmark_comparison_corrected.svg): 軸修正・凡例追加・未クリップ・スプレッド表示済み SVG
6. [benchmark_comparison_corrected.png](benchmark_comparison_corrected.png): 修正済み PNG
7. [verify_numerical_parity.py](verify_numerical_parity.py): 数値精度比較スクリプト（リポジトリ相対パス）
8. [numerical_parity_result.json](numerical_parity_result.json): 数値比較実測結果 (17, 19, 20 トークン)
9. [verify_aggregates.py](verify_aggregates.py): 集計整合性監査スクリプト（リポジトリ相対パス）
10. [aggregate_verification_report.json](aggregate_verification_report.json): 26 条件全件照合結果 (Mismatches: 0)
11. [benchmark.py](benchmark.py): 初回ベンチマーク再現スクリプト
12. [raw_measurements.json](raw_measurements.json) / [.csv](raw_measurements.csv): 130 件の初回測定生データ（改変せず保持）
13. [aggregate_summary.json](aggregate_summary.json) / [.csv](aggregate_summary.csv): 26 条件の初回集計データ
14. [final_deliverables.zip](final_deliverables.zip): 包括アーカイブ (テキスト転送用: [final_deliverables.zip.b64](final_deliverables.zip.b64))

### 長文脈ベンチマーク配下 (`benchmark-results/20261109-text-small/long-context/`)
1. [long-context/run_verification_and_full_tokens.py](long-context/run_verification_and_full_tokens.py): 単一 8192 確認検証および全文トークン生成スクリプト（リポジトリ相対パス）
2. [long-context/full_input_documents_and_tokens.json](long-context/full_input_documents_and_tokens.json): 512〜8192 全文テキスト・全トークン ID・境界解析
3. [long-context/verification_8192_profile.json](long-context/verification_8192_profile.json): 単一 8192 確認検証プロファイル (実測メモリ抜粋/usage)
4. [long-context/verification_8192_response.json](long-context/verification_8192_response.json): 8192 確認検証レスポンス生データ (vector + usage)
5. [long-context/verification_8192_server_stdout.log](long-context/verification_8192_server_stdout.log) / [long-context/verification_8192_server_stderr.log](long-context/verification_8192_server_stderr.log): 8192 確認順伝播中のサーバ生ログ
6. [long-context/generate_corrected_charts.py](long-context/generate_corrected_charts.py): 長文脈修正チャート生成スクリプト（リポジトリ相対パス）
7. [long-context/long_context_comparison_corrected.svg](long-context/long_context_comparison_corrected.svg): メモリ測定区分・留保事項明記済み長文脈スケーリング SVG
8. [long-context/long_context_comparison_corrected.png](long-context/long_context_comparison_corrected.png): 修正済み長文脈 PNG
9. [long-context/diagnostic_http500_evidence.json](long-context/diagnostic_http500_evidence.json): 初期 HTTP 500 解析記録
10. [long-context/benchmark_long_context.py](long-context/benchmark_long_context.py): 初回長文脈ベンチマークスクリプト
11. [long-context/raw_measurements.json](long-context/raw_measurements.json) / [long-context/raw_measurements.csv](long-context/raw_measurements.csv): 初回長文脈生データ (Client HWM 33.99 MiB 保持)
12. [long-context/aggregate_summary.json](long-context/aggregate_summary.json) / [long-context/aggregate_summary.csv](long-context/aggregate_summary.csv): 初回長文脈集計データ
