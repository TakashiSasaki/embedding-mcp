# CPU Text-Only Embedding Inference Benchmark Suite

**Repository**: [TakashiSasaki/embedding-mcp](https://github.com/TakashiSasaki/embedding-mcp)  
**Baseline Git Commit**: `114a43c09159dffe8e8dd21b01e70acaaae225f0`  
**Execution Host**: ARM Neoverse-N1 (4 Cores, 24 GB RAM, Ubuntu 24.04.5 LTS, Kernel 6.17.0-1011-oracle)  
**Deliverable Directory**: `benchmark-results/20261109-text-small/`  

---

## Authoritative Documentation & Primary Reports

- **正本報告書 (Authoritative Japanese Report)**: [`REPORT_FINAL_JA.md`](REPORT_FINAL_JA.md)  
  *初報 `REPORT_JA.md`、補遺 `REPORT_JA_ERRATA.md`、および `long-context/REPORT_LONG_CONTEXT_JA.md` の内容を精査・改訂・統合した最新正本。旧報告書は履歴原本として保持されていますが superseded です。*
- **修正済み環境仕様書**: [`environment_corrected.json`](environment_corrected.json)  
  *raw lscpu、ancestor cgroup hierarchy (`cpu.max: max 100000`, `memory.max: max`)、および各ライブラリの実測バージョン（`transformers 5.14.0`, `torch 2.15.0+cpu`）を完全網羅。*
- **包括アーカイブ**: [`final_deliverables.zip`](final_deliverables.zip) (およびテキスト転送用 [`final_deliverables.zip.b64`](final_deliverables.zip.b64))

---

## Directory Structure & Artifact Inventory

```text
benchmark-results/20261109-text-small/
├── README.md                                  # 本ドキュメント (Authoritative Index)
├── REPORT_FINAL_JA.md                         # 最終正本報告書 (Authoritative Report)
├── environment_corrected.json                 # 修正済み環境・cgroup・モデル仕様
├── generate_corrected_charts.py               # 小型修正チャート生成スクリプト (リポジトリ相対パス)
├── benchmark_comparison_corrected.svg         # 修正済み 4 パネル比較チャート (SVG)
├── benchmark_comparison_corrected.png         # 修正済み 4 パネル比較チャート (PNG)
├── verify_numerical_parity.py                 # PyTorch vs llama.cpp 数値比較スクリプト (リポジトリ相対パス)
├── numerical_parity_result.json               # 3 種類テキストの数値比較実測結果 (17, 19, 20 tokens)
├── verify_aggregates.py                       # raw vs aggregate 整合性監査スクリプト (リポジトリ相対パス)
├── aggregate_verification_report.json         # 26 条件全件照合結果 (Mismatches: 0)
├── benchmark.py                               # 初回ベンチマーク再現スクリプト
├── raw_measurements.json / .csv               # 130 件の初回測定生データ
├── aggregate_summary.json / .csv              # 26 条件の初回集計サマリー
├── benchmark.log                              # 初回ベンチマーク実行完全ログ
├── REPORT_JA.md [SUPERSEDED]                  # 初報報告書原本 (エビデンス保持)
├── REPORT_JA_ERRATA.md [SUPERSEDED]           # 初報補遺原本 (エビデンス保持)
│
└── long-context/                              # 長文脈推論ベンチマーク (EmbeddingGemma 2)
    ├── run_verification_and_full_tokens.py    # 単一 8192 確認検証・全文生成スクリプト (リポジトリ相対パス)
    ├── full_input_documents_and_tokens.json   # 512〜8192 全文・全トークンID・境界解析
    ├── verification_8192_profile.json         # 単一 8192 確認検証プロファイル (実測メモリ抜粋/usage)
    ├── verification_8192_response.json        # 8192 順伝播レスポンス生データ (vector + usage)
    ├── verification_8192_server_stdout.log    # 8192 確認順伝播中サーバ stdout 生ログ
    ├── verification_8192_server_stderr.log    # 8192 確認順伝播中サーバ stderr 生ログ
    ├── diagnostic_http500_evidence.json       # 初期 HTTP 500 エラー解析記録
    ├── generate_corrected_charts.py           # 長文脈修正チャート生成スクリプト (リポジトリ相対パス)
    ├── long_context_comparison_corrected.svg  # 修正済み長文脈スケーリングチャート (SVG)
    ├── long_context_comparison_corrected.png  # 修正済み長文脈スケーリングチャート (PNG)
    ├── benchmark_long_context.py              # 初回長文脈ベンチマークスクリプト
    ├── raw_measurements.json / .csv           # 初回長文脈測定生データ (Client HWM 33.99 MiB 保持)
    ├── aggregate_summary.json / .csv          # 初回長文脈集計サマリー
    ├── benchmark_long_context.log             # 初回長文脈実行ログ
    └── REPORT_LONG_CONTEXT_JA.md [SUPERSEDED] # 初回長文脈報告書原本 (エビデンス保持)
```

---

## Key Experimental Takeaways & Boundaries

1. **小型モデル (`multilingual-e5-small`)**:
   - 上限文脈長 512 トークン（contracts 511）。8,192 トークンには非対応。
   - PyTorch FP32 対 llama.cpp GGUF F16 の同一 3 テキストによる数値比較により、同一トークナイズ列においてコサイン類似度 `0.99928873` 〜 `0.99955920`、最大絶対誤差 `0.00504330` 〜 `0.00701249` を観測。最小コサイン類似度は 0.9993 未満（0.99928873）であり、差異は FP16 によるもののみに限定されません。
   - 実行順序ドリフトは `-5.23%`（`-5.73 ms`）。観測短縮要因は未特定であり、また直接の温度センサ情報がないためサーマルスロットリングの有無は評価対象外（throttling not assessed）。
2. **長文脈モデル (`EmbeddingGemma 2`)**:
   - 公式モデルカード上の仕様上限は **8,192 トークン**（ローカル `contracts.py` では内部制限として 2,048 トークン指定）。
   - GGUF ヘッダ記載の `context_length: 262144` は RoPE 計算上の定数であり、動作保証値ではありません。
   - Attention は 20 層の局所窓（Sliding Window = 1,024 トークン）と 4 層の全域フルアテンション（Layer 5, 11, 17, 23）で構成。
   - **本計測シリーズ**: 8,192 トークンは 153.40379 秒、53.4 tok/s (n=1)。
   - **別個の単一確認検証**: 8,192 トークン順伝播（`-c 8192 -b 8192 -ub 8192 -t 2`）において 154.84 秒、52.91 tok/s、API 応答の `usage.prompt_tokens = 8192` を確認（切り捨てなく全トークンが処理されたことを強力に支持）。
   - 順伝播中の直接サンプリングにより、サーバプロセスの実測ピークメモリは **VmRSS = 1,760.39 MiB / VmHWM = 1,760.39 MiB** を記録（別個の確認検証時の実測値。1,544 サンプル中 20 サンプルの抜粋をプロファイルに保存開示）。
