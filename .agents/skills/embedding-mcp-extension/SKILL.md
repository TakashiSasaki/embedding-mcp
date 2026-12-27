---
name: embedding-mcp-extension
description: >-
  Checklist and gotchas for adding tools, offline tokenizers, or remote API
  embedding models to cpu-embedding-experiments/main (service/ and
  deploy/rootfs/). Use when updating service/main.py, assets.lock.json,
  service/pyproject.toml, or staging rootfs releases.
---

# Embedding MCP Extension Checklist

## 1. Adding Offline Tokenizers (`tokenizers` / `tiktoken`)

- Pin `tokenizers==0.23.3` (not `1.0.0`) if you need the classic `Tokenizer.encode()` API with `Encoding.tokens`, `Encoding.offsets`, and `Encoding.special_tokens_mask`. `tokenizers 1.0.0` removed those attributes in favor of `Tokenizer.compile()`.
- In `tokenizers 0.23.3`, `encode_special_tokens` polarity is inverted relative to its name:
  - `tok.encode_special_tokens = True`: treats literal `<|endoftext|>`, `<bos>`, `[CLS]` as **normal text**.
  - `tok.encode_special_tokens = False`: maps literal special tokens to their special token IDs.
- For `tiktoken`, load pinned `.tiktoken` files directly with `load_tiktoken_bpe(local_path)` so runtime stays 100% offline.
- Keep an LRU cache bound (e.g., `MAX_CACHE_SIZE = 6`) because loading all large tokenizer vocabularies simultaneously can add ~900 MiB RSS.

## 2. Sharing a Single API Key From Another Service's `.env`

- Do **not** point `embedding-mcp.service`'s `EnvironmentFile=` directly at another agent's `.env`, as that exposes unrelated secrets into the process environment.
- Instead, set `EMBED_MCP_OPENAI_ENV_FILE=<shared-env-file>` in `<service-env-file>` (`0600`), verify `os.fstat(fd).st_mode & 0o077 == 0`, and extract only the required key via `dotenv_values()`.
- OpenAI full-width `float32` vectors are cached in `<state-dir>/openai_cache.sqlite3` (`0600`, hashed keys only, no plaintext) with LRU bounds (`EMBED_MCP_OPENAI_CACHE_MAX_ENTRIES`, `EMBED_MCP_OPENAI_CACHE_MAX_BYTES`, `EMBED_MCP_OPENAI_CACHE_TTL_SECONDS`). Any new upstream OpenAI API parameter must be included in `openai_cache_key(..., upstream_params=...)`.

## 3. Hardcoded Counts & Contract Surfaces

When adding/removing MCP tools or models, search and update all assertion sites:

```bash
rg -n "len\(tools\)|len\(schemas\)|len\(models\)|== 17|== 23|== 4\b" service/ deploy/rootfs/
```

Known sites:
- `service/verify.py` (tool count, model count, model ID set)
- `service/task_checks.py`, `service/head_checks.py`, `service/sequence_checks.py` (tool count)
- `deploy/rootfs/check-detached` (tool count, model ID set, and `max_async_sweep` per `backend`: `128` for `local_llama_cpp`, `0` for `openai`)

## 4. `deploy/rootfs/` Staging & Verification Order

1. Keep `service/pyproject.toml`, `service/uv.lock`, and `deploy/rootfs/requirements.lock` in sync (`uv sync --project service --no-build` then `uv pip freeze --python service/.venv/bin/python > deploy/rootfs/requirements.lock`).
2. Add new offline asset groups explicitly to `assets.lock.json` and `deploy/rootfs/build.sh` (reject `..` and enforce strict path regex).
3. In `deploy/rootfs/check-detached`, run assertions that check `runtime_status()["pid"] is None` (standalone tokenizers, remote `inspect_input`) **before** any loop that calls local model `embed`.
4. Commit all changes first (do not stage unrelated dirty files), then run:
   ```bash
   python3 service/build_worker.py --revision HEAD
   ./deploy/rootfs/rollout stage --revision HEAD
   ./deploy/rootfs/rollout activate <release-dir> --caddy-file <site-caddy> --old-web <old-web>
   ./deploy/rootfs/check-detached <release-dir>/app
   ```
5. Verify `/healthz`, `tools/list`, live tool calls, and `runtime_status()["pid"]` after activation.
