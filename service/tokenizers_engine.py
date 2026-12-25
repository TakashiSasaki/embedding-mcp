"""Offline, SHA-256-verified multi-model tokenizer registry for MCP experiments."""

from collections import OrderedDict
from dataclasses import dataclass
from hashlib import file_digest
import re
import threading
from pathlib import Path
from typing import Any

import tiktoken
from tiktoken.load import load_tiktoken_bpe
from tiktoken_ext import openai_public
from tokenizers import Tokenizer

from contracts import ASSET_LOCK, Failure, MAX_TEXT_BYTES, MODEL_TOKENIZERS

BYTE_TOKEN_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")
MAX_CACHE_SIZE = 6


def _gpt2_bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs), strict=True))


_GPT2_BYTE_TO_UNICODE = _gpt2_bytes_to_unicode()
_GPT2_UNICODE_TO_BYTE = {ch: b for b, ch in _GPT2_BYTE_TO_UNICODE.items()}


def format_piece_bytes(data: bytes) -> tuple[str, bool]:
    """Return display text and whether data is valid standalone UTF-8."""
    try:
        return data.decode("utf-8"), True
    except UnicodeDecodeError:
        return "".join(f"<0x{b:02X}>" for b in data), False


def _utf8_byte_to_char_maps(text: str) -> tuple[list[int], list[int]]:
    starts: list[int] = []
    ends: list[int] = []
    for ci, ch in enumerate(text):
        n = len(ch.encode("utf-8"))
        for b in range(n):
            starts.append(ci)
            ends.append(ci + 1 if b > 0 else ci)
    starts.append(len(text))
    ends.append(len(text))
    return starts, ends


def _char_to_byte_offsets(text: str) -> list[int]:
    offsets = [0]
    pos = 0
    for ch in text:
        pos += len(ch.encode("utf-8"))
        offsets.append(pos)
    return offsets


def _check_text_utf8_size(text: str, field: str = "text") -> bytes:
    encoded = text.encode("utf-8")
    if len(encoded) > MAX_TEXT_BYTES:
        raise Failure("invalid_input", f"{field} exceeds {MAX_TEXT_BYTES} UTF-8 bytes",
                      field=field, bytes=len(encoded), limit=MAX_TEXT_BYTES)
    return encoded


@dataclass(frozen=True)
class TokenizerSpec:
    id: str
    name: str
    family: str
    algorithm: str
    backend: str
    piece_encoding: str
    asset_path: str
    source_repo: str
    vocab_size: int
    representative_models: tuple[str, ...]
    embedding_model_ids: tuple[str, ...] = ()
    adds_special_tokens_by_default: bool = False
    unk_token: str | None = None
    notes: str | None = None


TOKENIZER_SPECS: dict[str, TokenizerSpec] = {
    spec.id: spec
    for spec in (
        TokenizerSpec(
            id="o200k_base",
            name="OpenAI o200k_base",
            family="openai",
            algorithm="bpe",
            backend="tiktoken",
            piece_encoding="tiktoken",
            asset_path="tokenizers/o200k_base/o200k_base.tiktoken",
            source_repo="openai/tiktoken",
            vocab_size=200019,
            representative_models=("GPT-4o", "o1", "o3", "o4-mini", "GPT-4.1"),
            adds_special_tokens_by_default=False,
        ),
        TokenizerSpec(
            id="cl100k_base",
            name="OpenAI cl100k_base",
            family="openai",
            algorithm="bpe",
            backend="tiktoken",
            piece_encoding="tiktoken",
            asset_path="tokenizers/cl100k_base/cl100k_base.tiktoken",
            source_repo="openai/tiktoken",
            vocab_size=100277,
            representative_models=("GPT-4", "GPT-3.5-turbo", "text-embedding-3-small", "text-embedding-3-large"),
            adds_special_tokens_by_default=False,
        ),
        TokenizerSpec(
            id="gpt2",
            name="GPT-2 / RoBERTa Byte-Level BPE",
            family="gpt2",
            algorithm="bpe",
            backend="hf_tokenizers",
            piece_encoding="byte_level",
            asset_path="tokenizers/gpt2/tokenizer.json",
            source_repo="openai-community/gpt2",
            vocab_size=50257,
            representative_models=("GPT-2", "RoBERTa", "BART"),
            adds_special_tokens_by_default=False,
        ),
        TokenizerSpec(
            id="qwen3",
            name="Qwen3 / Qwen2.5 Byte-Level BPE",
            family="qwen",
            algorithm="bpe",
            backend="hf_tokenizers",
            piece_encoding="byte_level",
            asset_path="tokenizers/qwen3/tokenizer.json",
            source_repo="Qwen/Qwen3-Embedding-0.6B",
            vocab_size=151669,
            representative_models=("Qwen3", "Qwen2.5", "Qwen3-Embedding-0.6B"),
            embedding_model_ids=("qwen3",),
            adds_special_tokens_by_default=True,
        ),
        TokenizerSpec(
            id="deepseek_v3",
            name="DeepSeek-V3 / R1 Byte-Level BPE",
            family="deepseek",
            algorithm="bpe",
            backend="hf_tokenizers",
            piece_encoding="byte_level",
            asset_path="tokenizers/deepseek_v3/tokenizer.json",
            source_repo="deepseek-ai/DeepSeek-V3",
            vocab_size=128815,
            representative_models=("DeepSeek-V3", "DeepSeek-R1"),
            adds_special_tokens_by_default=False,
        ),
        TokenizerSpec(
            id="llama3",
            name="Llama 3 / 3.1 / 3.3 BPE",
            family="llama",
            algorithm="bpe",
            backend="hf_tokenizers",
            piece_encoding="byte_level",
            asset_path="tokenizers/llama3/tokenizer.json",
            source_repo="NousResearch/Meta-Llama-3-8B",
            vocab_size=128256,
            representative_models=("Llama 3", "Llama 3.1", "Llama 3.3"),
            adds_special_tokens_by_default=True,
            notes="Non-gated mirror of Meta-Llama-3 tokenizer.json (128,256 vocab).",
        ),
        TokenizerSpec(
            id="gemma3",
            name="Gemma 3 / Gemma 2 / EmbeddingGemma 2",
            family="gemma",
            algorithm="bpe",
            backend="hf_tokenizers",
            piece_encoding="sentencepiece",
            asset_path="tokenizers/gemma3/tokenizer.json",
            source_repo="unsloth/gemma-3-1b-it",
            vocab_size=262145,
            representative_models=("Gemma 3", "Gemma 2", "EmbeddingGemma 2"),
            embedding_model_ids=("embeddinggemma2",),
            adds_special_tokens_by_default=True,
            unk_token="<unk>",
            notes="Non-gated mirror of Gemma 3 SentencePiece tokenizer.json (262,145 vocab).",
        ),
        TokenizerSpec(
            id="mistral_tekken",
            name="Mistral Tekken BPE",
            family="mistral",
            algorithm="bpe",
            backend="hf_tokenizers",
            piece_encoding="byte_level",
            asset_path="tokenizers/mistral_tekken/tokenizer.json",
            source_repo="mistralai/Mistral-Nemo-Instruct-2407",
            vocab_size=131072,
            representative_models=("Mistral Nemo", "Pixtral", "Ministral"),
            adds_special_tokens_by_default=True,
            unk_token="<unk>",
        ),
        TokenizerSpec(
            id="xlm_roberta",
            name="XLM-RoBERTa / Multilingual E5 / MiniLM",
            family="xlm_roberta",
            algorithm="unigram",
            backend="hf_tokenizers",
            piece_encoding="sentencepiece",
            asset_path="tokenizers/xlm_roberta/tokenizer.json",
            source_repo="intfloat/multilingual-e5-small",
            vocab_size=250002,
            representative_models=("XLM-RoBERTa", "multilingual-e5", "paraphrase-multilingual-MiniLM", "BGE-M3"),
            embedding_model_ids=("e5", "minilm"),
            adds_special_tokens_by_default=True,
            unk_token="<unk>",
        ),
        TokenizerSpec(
            id="bert_base_uncased",
            name="BERT Base Uncased (WordPiece)",
            family="bert",
            algorithm="wordpiece",
            backend="hf_tokenizers",
            piece_encoding="wordpiece",
            asset_path="tokenizers/bert_base_uncased/tokenizer.json",
            source_repo="google-bert/bert-base-uncased",
            vocab_size=30522,
            representative_models=("BERT-base-uncased", "DistilBERT-uncased"),
            adds_special_tokens_by_default=True,
            unk_token="[UNK]",
        ),
        TokenizerSpec(
            id="mbert_cased",
            name="Multilingual BERT Cased (WordPiece)",
            family="bert",
            algorithm="wordpiece",
            backend="hf_tokenizers",
            piece_encoding="wordpiece",
            asset_path="tokenizers/mbert_cased/tokenizer.json",
            source_repo="google-bert/bert-base-multilingual-cased",
            vocab_size=119547,
            representative_models=("mBERT-cased",),
            adds_special_tokens_by_default=True,
            unk_token="[UNK]",
        ),
        TokenizerSpec(
            id="mt5",
            name="mT5 / uMT5 (SentencePiece Unigram)",
            family="t5",
            algorithm="unigram",
            backend="hf_tokenizers",
            piece_encoding="sentencepiece",
            asset_path="tokenizers/mt5/tokenizer.json",
            source_repo="google/umt5-base",
            vocab_size=256300,
            representative_models=("mT5", "uMT5"),
            adds_special_tokens_by_default=True,
            unk_token="<unk>",
            notes="Uses google/umt5-base fast tokenizer.json sharing the 250k mT5 SentencePiece vocabulary.",
        ),
        TokenizerSpec(
            id="llm_jp_3",
            name="LLM-jp-3 (Japanese SentencePiece Unigram)",
            family="llm_jp",
            algorithm="unigram",
            backend="hf_tokenizers",
            piece_encoding="sentencepiece",
            asset_path="tokenizers/llm_jp_3/tokenizer.json",
            source_repo="llm-jp/llm-jp-3-13b",
            vocab_size=99574,
            representative_models=("LLM-jp-3-1.8B", "LLM-jp-3-13B", "LLM-jp-3-172B"),
            adds_special_tokens_by_default=True,
            unk_token="<unk>",
        ),
    )
}


def _embedding_models_for_tokenizer(tokenizer_id: str) -> tuple[str, ...]:
    return tuple(model_id for model_id, tid in MODEL_TOKENIZERS.items() if tid == tokenizer_id)


STATIC_SPECIAL_TOKENS: dict[str, dict[str, int]] = {
    "o200k_base": {"<|endoftext|>": 199999, "<|endofprompt|>": 200018},
    "cl100k_base": {"<|endoftext|>": 100257, "<|fim_prefix|>": 100258, "<|fim_middle|>": 100259, "<|fim_suffix|>": 100260, "<|endofprompt|>": 100276},
    "gpt2": {"<|endoftext|>": 50256},
    "qwen3": {"<|endoftext|>": 151643, "<|im_start|>": 151644, "<|im_end|>": 151645, "<|object_ref_start|>": 151646, "<|object_ref_end|>": 151647, "<|box_start|>": 151648, "<|box_end|>": 151649, "<|quad_start|>": 151650, "<|quad_end|>": 151651, "<|vision_start|>": 151652, "<|vision_end|>": 151653, "<|vision_pad|>": 151654, "<|image_pad|>": 151655, "<|video_pad|>": 151656},
    "deepseek_v3": {"<｜begin▁of▁sentence｜>": 0, "<｜end▁of▁sentence｜>": 1, "<｜▁pad▁｜>": 2, "<|EOT|>": 128805},
    "llama3": {"<|begin_of_text|>": 128000, "<|end_of_text|>": 128001, "<|start_header_id|>": 128006, "<|end_header_id|>": 128007, "<|eot_id|>": 128009},
    "gemma3": {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, "<start_of_turn>": 105, "<end_of_turn>": 106, "<start_of_image>": 255999, "<end_of_image>": 256000, "<image_soft_token>": 262144},
    "mistral_tekken": {"<unk>": 0, "<s>": 1, "</s>": 2, "[INST]": 3, "[/INST]": 4, "[AVAILABLE_TOOLS]": 5, "[/AVAILABLE_TOOLS]": 6, "[TOOL_RESULTS]": 7, "[/TOOL_RESULTS]": 8, "[TOOL_CALLS]": 9, "<pad>": 10, "[PREFIX]": 11, "[MIDDLE]": 12, "[SUFFIX]": 13, "<SPECIAL_14>": 14, "<SPECIAL_15>": 15},
    "xlm_roberta": {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "<mask>": 250001},
    "bert_base_uncased": {"[PAD]": 0, "[UNK]": 100, "[CLS]": 101, "[SEP]": 102, "[MASK]": 103},
    "mbert_cased": {"[PAD]": 0, "[UNK]": 100, "[CLS]": 101, "[SEP]": 102, "[MASK]": 103},
    "mt5": {"<pad>": 0, "</s>": 1, "<s>": 2, "<unk>": 3},
    "llm_jp_3": {"<unk>": 0, "<s>": 1, "</s>": 2, "<MASK|LLM-jp>": 3, "<PAD|LLM-jp>": 4, "<CLS|LLM-jp>": 5, "<SEP|LLM-jp>": 6, "<EOD|LLM-jp>": 7},
}


def _tokenizer_asset_entries() -> dict[str, dict[str, Any]]:
    return {entry["path"]: entry for entry in ASSET_LOCK.get("groups", {}).get("tokenizers", [])}


class _BaseAdapter:
    def __init__(self, spec: TokenizerSpec):
        self.spec = spec
        self.lock = threading.Lock()
        self._vocab_index: list[tuple[int, str, str, bytes, bool, bool]] | None = None

    @property
    def vocab_size(self) -> int:
        raise NotImplementedError

    def special_tokens_summary(self) -> dict[str, int]:
        raise NotImplementedError

    def encode_detail(self, text: str, *, add_special_tokens: bool, allow_special_tokens_in_text: bool,
                      include_tokens: bool, include_offsets: bool, include_bytes: bool) -> dict[str, Any]:
        raise NotImplementedError

    def decode_ids(self, token_ids: list[int], *, skip_special_tokens: bool, include_per_token: bool) -> dict[str, Any]:
        raise NotImplementedError

    def _build_vocab_index(self) -> list[tuple[int, str, str, bytes, bool, bool]]:
        raise NotImplementedError

    def lookup_id(self, tid: int) -> dict[str, Any] | None:
        raise NotImplementedError

    def lookup_token(self, token: str) -> dict[str, Any] | None:
        raise NotImplementedError

    def inspect_vocab(self, *, token_ids: list[int] | None = None, tokens: list[str] | None = None,
                      query: str | None = None, match_mode: str = "contains", limit: int = 32,
                      include_special_tokens: bool = True) -> dict[str, Any]:
        matches: list[dict[str, Any]] = []
        seen_ids: set[int] = set()
        missing_ids: list[int] = []
        missing_tokens: list[str] = []

        if token_ids is not None:
            for tid in token_ids:
                entry = self.lookup_id(tid)
                if entry is None:
                    missing_ids.append(tid)
                elif entry["id"] not in seen_ids:
                    seen_ids.add(entry["id"])
                    matches.append(entry)

        if tokens is not None:
            for tok in tokens:
                entry = self.lookup_token(tok)
                if entry is None:
                    missing_tokens.append(tok)
                elif entry["id"] not in seen_ids:
                    seen_ids.add(entry["id"])
                    matches.append(entry)

        truncated = False
        if query is not None:
            with self.lock:
                if self._vocab_index is None:
                    self._vocab_index = self._build_vocab_index()
                index = self._vocab_index
            count = 0
            for tid, raw_tok, display, raw_bytes, is_special, is_valid_utf8 in index:
                if not include_special_tokens and is_special:
                    continue
                if match_mode == "exact":
                    hit = raw_tok == query or display == query
                elif match_mode == "prefix":
                    hit = raw_tok.startswith(query) or display.startswith(query)
                else:
                    hit = query in raw_tok or query in display
                if not hit:
                    continue
                if tid in seen_ids:
                    continue
                if count >= limit:
                    truncated = True
                    break
                seen_ids.add(tid)
                matches.append({
                    "id": tid,
                    "token": raw_tok,
                    "decoded": display,
                    "bytes_hex": raw_bytes.hex(),
                    "byte_length": len(raw_bytes),
                    "is_special": is_special,
                    "is_valid_utf8": is_valid_utf8,
                })
                count += 1

        result: dict[str, Any] = {
            "tokenizer": self.spec.id,
            "vocab_size": self.vocab_size,
            "match_count": len(matches),
            "matches": matches,
            "truncated": truncated,
        }
        if missing_ids:
            result["missing_ids"] = missing_ids
        if missing_tokens:
            result["missing_tokens"] = missing_tokens
        return result


class _TiktokenAdapter(_BaseAdapter):
    def __init__(self, spec: TokenizerSpec, path: Path):
        super().__init__(spec)
        public = getattr(openai_public, spec.id)()
        ranks = load_tiktoken_bpe(str(path))
        self._special_tokens: dict[str, int] = dict(public["special_tokens"])
        self._special_ids: dict[int, str] = {v: k for k, v in self._special_tokens.items()}
        self._ranks: dict[bytes, int] = ranks
        self._encoding = tiktoken.Encoding(
            name=spec.id,
            pat_str=public["pat_str"],
            mergeable_ranks=ranks,
            special_tokens=self._special_tokens,
        )

    @property
    def vocab_size(self) -> int:
        return self._encoding.n_vocab

    def special_tokens_summary(self) -> dict[str, int]:
        return dict(self._special_tokens)

    def _piece_for_id(self, tid: int) -> tuple[str, str, bytes, bool, bool]:
        if tid in self._special_ids:
            tok = self._special_ids[tid]
            raw = tok.encode("utf-8")
            return tok, tok, raw, True, True
        try:
            raw = self._encoding.decode_single_token_bytes(tid)
        except KeyError as exc:
            raise Failure("invalid_input", f"Unknown token ID {tid} for tokenizer {self.spec.id}") from exc
        display, valid = format_piece_bytes(raw)
        return display, display, raw, False, valid

    def encode_detail(self, text: str, *, add_special_tokens: bool, allow_special_tokens_in_text: bool,
                      include_tokens: bool, include_offsets: bool, include_bytes: bool) -> dict[str, Any]:
        del add_special_tokens  # tiktoken encodings never auto-insert BOS/EOS
        utf8 = _check_text_utf8_size(text)
        if allow_special_tokens_in_text:
            ids = self._encoding.encode(text, allowed_special="all")
        else:
            ids = self._encoding.encode(text, disallowed_special=())

        pieces_bytes = [self._encoding.decode_single_token_bytes(tid) for tid in ids]
        special_mask = [tid in self._special_ids for tid in ids]

        tokens: list[str] = []
        utf8_split_count = 0
        for raw, is_sp in zip(pieces_bytes, special_mask, strict=True):
            display, valid = format_piece_bytes(raw)
            if not valid and not is_sp:
                utf8_split_count += 1
            tokens.append(display)

        decoded = self._encoding.decode(ids)
        token_count = len(ids)
        char_count = len(text)
        byte_count = len(utf8)

        result: dict[str, Any] = {
            "tokenizer": self.spec.id,
            "token_count": token_count,
            "char_count": char_count,
            "utf8_byte_count": byte_count,
            "chars_per_token": round(char_count / token_count, 6) if token_count else None,
            "bytes_per_token": round(byte_count / token_count, 6) if token_count else None,
            "utf8_split_count": utf8_split_count,
            "unk_count": 0,
            "roundtrip_exact": decoded == text,
            "token_ids": ids,
            "special_token_mask": special_mask,
        }
        if include_tokens:
            result["tokens"] = tokens

        if include_offsets or include_bytes:
            byte_starts, byte_ends = _utf8_byte_to_char_maps(text)
            pos = 0
            byte_spans: list[list[int]] = []
            char_offsets: list[list[int]] = []
            for raw in pieces_bytes:
                end = min(pos + len(raw), byte_count)
                byte_spans.append([pos, end])
                if pos == end:
                    cpos = byte_starts[pos]
                    char_offsets.append([cpos, cpos])
                else:
                    char_offsets.append([byte_starts[pos], byte_ends[end]])
                pos = end
            if include_offsets:
                result["offsets"] = char_offsets
            if include_bytes:
                result["byte_spans"] = byte_spans
                result["bytes_hex"] = [raw.hex() for raw in pieces_bytes]
        return result

    def decode_ids(self, token_ids: list[int], *, skip_special_tokens: bool, include_per_token: bool) -> dict[str, Any]:
        filtered: list[int] = []
        pieces: list[dict[str, Any]] = []
        for tid in token_ids:
            if tid < 0 or tid >= self.vocab_size:
                raise Failure("invalid_input", f"Token ID {tid} out of range [0, {self.vocab_size - 1}] for {self.spec.id}")
            raw_tok, display, raw_bytes, is_special, is_valid = self._piece_for_id(tid)
            if skip_special_tokens and is_special:
                continue
            filtered.append(tid)
            if include_per_token:
                pieces.append({
                    "id": tid,
                    "token": raw_tok,
                    "decoded": display,
                    "bytes_hex": raw_bytes.hex(),
                    "byte_length": len(raw_bytes),
                    "is_special": is_special,
                    "is_valid_utf8": is_valid,
                })
        text = self._encoding.decode(filtered)
        result: dict[str, Any] = {
            "tokenizer": self.spec.id,
            "text": text,
            "token_count": len(filtered),
            "utf8_byte_count": len(text.encode("utf-8")),
        }
        if include_per_token:
            result["pieces"] = pieces
        return result

    def lookup_id(self, tid: int) -> dict[str, Any] | None:
        if tid < 0 or tid >= self.vocab_size:
            return None
        try:
            raw_tok, display, raw_bytes, is_special, is_valid = self._piece_for_id(tid)
        except Failure:
            return None
        return {
            "id": tid,
            "token": raw_tok,
            "decoded": display,
            "bytes_hex": raw_bytes.hex(),
            "byte_length": len(raw_bytes),
            "is_special": is_special,
            "is_valid_utf8": is_valid,
        }

    def lookup_token(self, token: str) -> dict[str, Any] | None:
        if token in self._special_tokens:
            return self.lookup_id(self._special_tokens[token])
        raw = token.encode("utf-8")
        tid = self._ranks.get(raw)
        if tid is None:
            return None
        return self.lookup_id(tid)

    def _build_vocab_index(self) -> list[tuple[int, str, str, bytes, bool, bool]]:
        rows: list[tuple[int, str, str, bytes, bool, bool]] = []
        for raw, tid in self._ranks.items():
            display, valid = format_piece_bytes(raw)
            rows.append((tid, display, display, raw, False, valid))
        for tok, tid in self._special_tokens.items():
            raw = tok.encode("utf-8")
            rows.append((tid, tok, tok, raw, True, True))
        rows.sort(key=lambda item: item[0])
        return rows


class _HfTokenizerAdapter(_BaseAdapter):
    def __init__(self, spec: TokenizerSpec, path: Path):
        super().__init__(spec)
        self._tok = Tokenizer.from_file(str(path))
        self._added_decoder = self._tok.get_added_tokens_decoder()
        self._special_ids: dict[int, str] = {
            tid: added.content
            for tid, added in self._added_decoder.items()
            if added.special
        }
        self._unk_id: int | None = None
        if spec.unk_token is not None:
            self._unk_id = self._tok.token_to_id(spec.unk_token)
        self._vocab_size = self._tok.get_vocab_size(with_added_tokens=True)

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def special_tokens_summary(self) -> dict[str, int]:
        # Keep summary concise for tokenizers with hundreds of reserved special slots.
        ordered = sorted(self._special_ids.items(), key=lambda kv: kv[0])
        selected: list[tuple[int, str]] = []
        for tid, tok in ordered:
            if "reserved" in tok or "extra_id" in tok or "unused" in tok or "place_holder" in tok or "place▁holder" in tok:
                continue
            selected.append((tid, tok))
            if len(selected) >= 16:
                break
        if not selected:
            selected = ordered[:8]
        return {tok: tid for tid, tok in selected}

    def _raw_token_to_bytes(self, raw_tok: str, is_special: bool) -> tuple[str, bytes, bool]:
        if is_special:
            raw = raw_tok.encode("utf-8")
            return raw_tok, raw, True
        mode = self.spec.piece_encoding
        if mode == "byte_level":
            try:
                raw = bytes(_GPT2_UNICODE_TO_BYTE[ch] for ch in raw_tok)
                display, valid = format_piece_bytes(raw)
                return display, raw, valid
            except KeyError:
                raw = raw_tok.encode("utf-8")
                return raw_tok, raw, True
        if mode == "sentencepiece":
            m = BYTE_TOKEN_RE.match(raw_tok)
            if m:
                val = int(m.group(1), 16)
                raw = bytes([val])
                display, valid = format_piece_bytes(raw)
                return display, raw, valid
            display = raw_tok.replace("\u2581", " ")
            raw = display.encode("utf-8")
            return display, raw, True
        # wordpiece
        raw = raw_tok.encode("utf-8")
        return raw_tok, raw, True

    def encode_detail(self, text: str, *, add_special_tokens: bool, allow_special_tokens_in_text: bool,
                      include_tokens: bool, include_offsets: bool, include_bytes: bool) -> dict[str, Any]:
        utf8 = _check_text_utf8_size(text)
        with self.lock:
            # In tokenizers 0.23, encode_special_tokens=True means treat literal
            # special-token strings as normal text rather than special IDs.
            self._tok.encode_special_tokens = not allow_special_tokens_in_text
            enc = self._tok.encode(text, add_special_tokens=add_special_tokens)

        ids = list(enc.ids)
        raw_tokens = list(enc.tokens)
        special_mask = [
            bool(m) or (tid in self._special_ids and tid != self._unk_id)
            for m, tid in zip(enc.special_tokens_mask, ids, strict=True)
        ]

        tokens: list[str] = []
        raw_bytes_list: list[bytes] = []
        utf8_split_count = 0
        unk_count = 0
        for tid, raw_tok, is_sp in zip(ids, raw_tokens, special_mask, strict=True):
            display, raw_bytes, valid = self._raw_token_to_bytes(raw_tok, is_sp)
            if not valid and not is_sp:
                utf8_split_count += 1
            if self._unk_id is not None and tid == self._unk_id and not (allow_special_tokens_in_text and self.spec.unk_token in text):
                unk_count += 1
            tokens.append(display)
            if include_bytes:
                raw_bytes_list.append(raw_bytes)

        decoded = self._tok.decode(ids, skip_special_tokens=add_special_tokens)
        token_count = len(ids)
        char_count = len(text)
        byte_count = len(utf8)

        result: dict[str, Any] = {
            "tokenizer": self.spec.id,
            "token_count": token_count,
            "char_count": char_count,
            "utf8_byte_count": byte_count,
            "chars_per_token": round(char_count / token_count, 6) if token_count else None,
            "bytes_per_token": round(byte_count / token_count, 6) if token_count else None,
            "utf8_split_count": utf8_split_count,
            "unk_count": unk_count,
            "roundtrip_exact": decoded == text,
            "token_ids": ids,
            "special_token_mask": special_mask,
        }
        if include_tokens:
            result["tokens"] = tokens
        if include_offsets:
            result["offsets"] = [[s, e] for s, e in enc.offsets]
        if include_bytes:
            result["byte_spans"] = self._compute_byte_spans(text, enc.offsets, raw_bytes_list, special_mask, byte_count)
            result["bytes_hex"] = [raw.hex() for raw in raw_bytes_list]
            result["raw_tokens"] = raw_tokens
        return result

    def _compute_byte_spans(
        self,
        text: str,
        offsets: list[tuple[int, int]],
        raw_bytes_list: list[bytes],
        special_mask: list[bool],
        byte_count: int,
    ) -> list[list[int]]:
        char_to_byte = _char_to_byte_offsets(text)
        if self.spec.piece_encoding == "byte_level":
            content_bytes = sum(
                len(raw)
                for raw, (s, e), is_sp in zip(raw_bytes_list, offsets, special_mask, strict=True)
                if not (is_sp and s == e)
            )
            if content_bytes == byte_count:
                byte_spans: list[list[int]] = []
                pos = 0
                for raw, (s, e), is_sp in zip(raw_bytes_list, offsets, special_mask, strict=True):
                    if is_sp and s == e:
                        byte_spans.append([char_to_byte[s], char_to_byte[e]])
                    else:
                        end = min(pos + len(raw), byte_count)
                        byte_spans.append([pos, end])
                        pos = end
                return byte_spans
        return [[char_to_byte[s], char_to_byte[e]] for s, e in offsets]

    def decode_ids(self, token_ids: list[int], *, skip_special_tokens: bool, include_per_token: bool) -> dict[str, Any]:
        for tid in token_ids:
            if tid < 0 or tid >= self._vocab_size or self._tok.id_to_token(tid) is None:
                raise Failure("invalid_input", f"Token ID {tid} out of range or unknown for tokenizer {self.spec.id}")
        text = self._tok.decode(token_ids, skip_special_tokens=skip_special_tokens)
        kept = [tid for tid in token_ids if not (skip_special_tokens and tid in self._special_ids)]
        result: dict[str, Any] = {
            "tokenizer": self.spec.id,
            "text": text,
            "token_count": len(kept),
            "utf8_byte_count": len(text.encode("utf-8")),
        }
        if include_per_token:
            pieces: list[dict[str, Any]] = []
            for tid in kept:
                raw_tok = self._tok.id_to_token(tid)
                assert raw_tok is not None
                is_sp = tid in self._special_ids
                display, raw_bytes, valid = self._raw_token_to_bytes(raw_tok, is_sp)
                pieces.append({
                    "id": tid,
                    "token": raw_tok,
                    "decoded": display,
                    "bytes_hex": raw_bytes.hex(),
                    "byte_length": len(raw_bytes),
                    "is_special": is_sp,
                    "is_valid_utf8": valid,
                })
            result["pieces"] = pieces
        return result

    def lookup_id(self, tid: int) -> dict[str, Any] | None:
        if tid < 0 or tid >= self._vocab_size:
            return None
        raw_tok = self._tok.id_to_token(tid)
        if raw_tok is None:
            return None
        is_sp = tid in self._special_ids
        display, raw_bytes, valid = self._raw_token_to_bytes(raw_tok, is_sp)
        return {
            "id": tid,
            "token": raw_tok,
            "decoded": display,
            "bytes_hex": raw_bytes.hex(),
            "byte_length": len(raw_bytes),
            "is_special": is_sp,
            "is_valid_utf8": valid,
        }

    def lookup_token(self, token: str) -> dict[str, Any] | None:
        tid = self._tok.token_to_id(token)
        if tid is None and self.spec.piece_encoding == "byte_level":
            # Allow convenient lookup using decoded UTF-8 text (e.g. " hello" or "東京")
            encoded = "".join(_GPT2_BYTE_TO_UNICODE[b] for b in token.encode("utf-8"))
            tid = self._tok.token_to_id(encoded)
        if tid is None and self.spec.piece_encoding == "sentencepiece" and token.startswith(" "):
            tid = self._tok.token_to_id("\u2581" + token[1:])
        if tid is None:
            return None
        return self.lookup_id(tid)

    def _build_vocab_index(self) -> list[tuple[int, str, str, bytes, bool, bool]]:
        vocab = self._tok.get_vocab(with_added_tokens=True)
        rows: list[tuple[int, str, str, bytes, bool, bool]] = []
        for raw_tok, tid in vocab.items():
            is_sp = tid in self._special_ids
            display, raw_bytes, valid = self._raw_token_to_bytes(raw_tok, is_sp)
            rows.append((tid, raw_tok, display, raw_bytes, is_sp, valid))
        rows.sort(key=lambda item: item[0])
        return rows


class TokenizerRegistry:
    """Thread-safe offline tokenizer loader with SHA-256 verification and LRU cache."""

    def __init__(self, assets_dir: Path, max_loaded: int = MAX_CACHE_SIZE):
        self.assets_dir = assets_dir.resolve()
        self.max_loaded = max_loaded
        self._asset_entries = _tokenizer_asset_entries()
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, _BaseAdapter] = OrderedDict()

    def _asset_info(self, spec: TokenizerSpec) -> tuple[Path, dict[str, Any]]:
        entry = self._asset_entries.get(spec.asset_path)
        if entry is None:
            raise Failure("asset_missing", f"Tokenizer asset not pinned in assets.lock.json: {spec.asset_path}")
        return self.assets_dir / spec.asset_path, entry

    def _verify_file(self, path: Path, entry: dict[str, Any]) -> None:
        if not path.is_file():
            raise Failure("asset_missing", f"Tokenizer asset not found: {entry['path']}")
        if path.stat().st_size != entry["bytes"]:
            raise Failure("asset_invalid", f"Tokenizer asset size mismatch: {entry['path']}")
        with path.open("rb") as handle:
            digest = file_digest(handle, "sha256").hexdigest()
        if digest != entry["sha256"]:
            raise Failure("asset_invalid", f"Tokenizer asset SHA-256 mismatch: {entry['path']}")

    def get(self, tokenizer_id: str) -> _BaseAdapter:
        spec = TOKENIZER_SPECS.get(tokenizer_id)
        if spec is None:
            raise Failure("invalid_input", f"Unknown tokenizer: {tokenizer_id}")
        with self._lock:
            cached = self._cache.get(tokenizer_id)
            if cached is not None:
                self._cache.move_to_end(tokenizer_id)
                return cached
        path, entry = self._asset_info(spec)
        self._verify_file(path, entry)
        adapter: _BaseAdapter = _TiktokenAdapter(spec, path) if spec.backend == "tiktoken" else _HfTokenizerAdapter(spec, path)
        if adapter.vocab_size != spec.vocab_size:
            raise Failure("asset_invalid", f"Unexpected vocab size {adapter.vocab_size} for {spec.id} (expected {spec.vocab_size})")
        with self._lock:
            existing = self._cache.get(tokenizer_id)
            if existing is not None:
                self._cache.move_to_end(tokenizer_id)
                return existing
            self._cache[tokenizer_id] = adapter
            while len(self._cache) > self.max_loaded:
                self._cache.popitem(last=False)
            return adapter

    def loaded_ids(self) -> list[str]:
        with self._lock:
            return list(self._cache.keys())

    def list_tokenizers(self, *, family: str | None = None, algorithm: str | None = None) -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        with self._lock:
            loaded = dict(self._cache)
        for tid, spec in TOKENIZER_SPECS.items():
            if family is not None and spec.family != family:
                continue
            if algorithm is not None and spec.algorithm != algorithm:
                continue
            path, entry = self._asset_info(spec)
            adapter = loaded.get(tid)
            row: dict[str, Any] = {
                "id": spec.id,
                "name": spec.name,
                "family": spec.family,
                "algorithm": spec.algorithm,
                "backend": spec.backend,
                "piece_encoding": spec.piece_encoding,
                "source_repo": spec.source_repo,
                "representative_models": list(spec.representative_models),
                "embedding_model_ids": list(_embedding_models_for_tokenizer(tid)),
                "adds_special_tokens_by_default": spec.adds_special_tokens_by_default,
                "unk_token": spec.unk_token,
                "asset_bytes": entry["bytes"],
                "sha256": entry["sha256"],
                "assets_present": path.is_file(),
                "loaded": adapter is not None,
                "vocab_size": spec.vocab_size,
                "special_tokens": adapter.special_tokens_summary() if adapter is not None else dict(STATIC_SPECIAL_TOKENS.get(tid, {})),
            }
            if spec.notes:
                row["notes"] = spec.notes
            items.append(row)
        return {"tokenizers": items}

    def tokenize(self, tokenizer_id: str, text: str, *, add_special_tokens: bool = False,
                 allow_special_tokens_in_text: bool = False, include_tokens: bool = True,
                 include_offsets: bool = True, include_bytes: bool = False) -> dict[str, Any]:
        adapter = self.get(tokenizer_id)
        return adapter.encode_detail(
            text,
            add_special_tokens=add_special_tokens,
            allow_special_tokens_in_text=allow_special_tokens_in_text,
            include_tokens=include_tokens,
            include_offsets=include_offsets,
            include_bytes=include_bytes,
        )

    def detokenize(self, tokenizer_id: str, token_ids: list[int], *, skip_special_tokens: bool = False,
                   include_per_token: bool = False) -> dict[str, Any]:
        adapter = self.get(tokenizer_id)
        return adapter.decode_ids(
            token_ids,
            skip_special_tokens=skip_special_tokens,
            include_per_token=include_per_token,
        )

    def compare(self, tokenizer_ids: list[str], texts: list[str], *, add_special_tokens: bool = False,
                allow_special_tokens_in_text: bool = False, include_tokens: bool = False,
                include_token_ids: bool = False, include_offsets: bool = False) -> dict[str, Any]:
        if len(set(tokenizer_ids)) != len(tokenizer_ids):
            raise Failure("invalid_input", "Duplicate tokenizer IDs in compare_tokenizers")
        text_meta: list[dict[str, int]] = []
        total_chars = 0
        total_bytes = 0
        for i, text in enumerate(texts):
            utf8 = _check_text_utf8_size(text, field=f"texts[{i}]")
            text_meta.append({"index": i, "char_count": len(text), "utf8_byte_count": len(utf8)})
            total_chars += len(text)
            total_bytes += len(utf8)

        results: list[dict[str, Any]] = []
        for tid in tokenizer_ids:
            adapter = self.get(tid)
            items: list[dict[str, Any]] = []
            sum_tokens = 0
            sum_utf8_splits = 0
            sum_unks = 0
            all_roundtrip = True
            for i, text in enumerate(texts):
                detail = adapter.encode_detail(
                    text,
                    add_special_tokens=add_special_tokens,
                    allow_special_tokens_in_text=allow_special_tokens_in_text,
                    include_tokens=include_tokens,
                    include_offsets=include_offsets,
                    include_bytes=False,
                )
                sum_tokens += detail["token_count"]
                sum_utf8_splits += detail["utf8_split_count"]
                sum_unks += detail["unk_count"]
                all_roundtrip = all_roundtrip and detail["roundtrip_exact"]
                row: dict[str, Any] = {
                    "index": i,
                    "token_count": detail["token_count"],
                    "chars_per_token": detail["chars_per_token"],
                    "bytes_per_token": detail["bytes_per_token"],
                    "utf8_split_count": detail["utf8_split_count"],
                    "unk_count": detail["unk_count"],
                    "roundtrip_exact": detail["roundtrip_exact"],
                }
                if include_tokens:
                    row["tokens"] = detail["tokens"]
                if include_token_ids:
                    row["token_ids"] = detail["token_ids"]
                if include_offsets:
                    row["offsets"] = detail["offsets"]
                items.append(row)
            results.append({
                "tokenizer": adapter.spec.id,
                "name": adapter.spec.name,
                "family": adapter.spec.family,
                "algorithm": adapter.spec.algorithm,
                "vocab_size": adapter.vocab_size,
                "total_tokens": sum_tokens,
                "mean_tokens": round(sum_tokens / len(texts), 6),
                "chars_per_token": round(total_chars / sum_tokens, 6) if sum_tokens else None,
                "bytes_per_token": round(total_bytes / sum_tokens, 6) if sum_tokens else None,
                "total_utf8_splits": sum_utf8_splits,
                "total_unks": sum_unks,
                "all_roundtrip_exact": all_roundtrip,
                "items": items,
            })

        ranking = [r["tokenizer"] for r in sorted(results, key=lambda r: (r["total_tokens"], r["tokenizer"]))]
        return {
            "text_count": len(texts),
            "total_chars": total_chars,
            "total_utf8_bytes": total_bytes,
            "texts": text_meta,
            "ranking_by_tokens": ranking,
            "results": results,
        }

    def inspect_vocab(self, tokenizer_id: str, *, token_ids: list[int] | None = None,
                      tokens: list[str] | None = None, query: str | None = None,
                      match_mode: str = "contains", limit: int = 32,
                      include_special_tokens: bool = True) -> dict[str, Any]:
        if token_ids is None and tokens is None and query is None:
            raise Failure("invalid_input", "Specify at least one of token_ids, tokens, or query")
        if query is not None:
            _check_text_utf8_size(query, field="query")
            if not query:
                raise Failure("invalid_input", "query must not be empty")
        adapter = self.get(tokenizer_id)
        return adapter.inspect_vocab(
            token_ids=token_ids,
            tokens=tokens,
            query=query,
            match_mode=match_mode,
            limit=limit,
            include_special_tokens=include_special_tokens,
        )
