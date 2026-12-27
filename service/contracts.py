import base64
from hashlib import sha256
import json
from pathlib import Path
import struct
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt, field_validator, model_validator

from text_tasks import NAMED_SPAN, TASK, format_text

ROOT = Path(__file__).resolve().parents[1]
ASSET_LOCK = json.loads((ROOT / "assets.lock.json").read_text())
MODEL_IDS = Literal["e5", "minilm", "qwen3", "embeddinggemma2", "text-embedding-3-small", "text-embedding-3-large"]
LOCAL_MODEL_IDS = Literal["e5", "minilm", "qwen3", "embeddinggemma2"]
OPENAI_MODELS = ("text-embedding-3-small", "text-embedding-3-large")
LOCAL_MODELS = ("e5", "minilm", "qwen3", "embeddinggemma2")
MODEL_TOKENIZERS = {
    "e5": "xlm_roberta",
    "minilm": "xlm_roberta",
    "qwen3": "qwen3",
    "embeddinggemma2": "gemma3",
    "text-embedding-3-small": "cl100k_base",
    "text-embedding-3-large": "cl100k_base",
}
OPENAI_WHITEBOX_OPTIONS = (
    "pool_span",
    "return_token_states_span",
    "attention_stats",
    "span_pairs",
    "span_pairs_granularity",
    "pad_gemm_rows",
    "position_ids",
    "reset_span_positions",
    "pooling_override",
    "layer_probe_layers",
    "return_layer_vectors",
)
TOKENIZER_IDS = Literal[
    "o200k_base", "cl100k_base", "gpt2", "qwen3", "deepseek_v3", "llama3",
    "gemma3", "mistral_tekken", "xlm_roberta", "bert_base_uncased",
    "mbert_cased", "mt5", "llm_jp_3",
]
TOKENIZER_FAMILIES = Literal[
    "openai", "gpt2", "qwen", "deepseek", "llama", "gemma",
    "mistral", "xlm_roberta", "bert", "t5", "llm_jp",
]
TOKENIZER_ALGORITHMS = Literal["bpe", "unigram", "wordpiece"]
VOCAB_MATCH_MODES = Literal["contains", "prefix", "exact"]
ENCODINGS = Literal["float", "f32_base64"]
MIME_TYPES = Literal["image/png", "image/jpeg", "audio/wav", "video/mp4"]
MODALITIES = Literal["text", "image", "audio", "video", "control"]
MEDIA_ID = Annotated[str, Field(pattern=r"^media_[a-f0-9]{64}$")]
LAYOUT_ID = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
JOB_ID = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]
INDEX = Annotated[StrictInt, Field(ge=0, le=2048)]
AXIS = Literal["all"] | Annotated[list[INDEX], Field(min_length=1, max_length=64)]
PRESETS = Literal["native", "causal", "reverse_causal", "self_only", "hollow", "drop_bos", "drop_eos", "window"]
POOLING = Literal["mean", "last", "first", "max"]
GRANULARITY = Literal["head", "layer", "summary"]
FINITE_F32 = Annotated[StrictFloat, Field(allow_inf_nan=False, ge=-3.4028234e38, le=3.4028234e38)]
POSITIONS = Annotated[list[Annotated[StrictInt, Field(ge=0, le=2147483647)]], Field(min_length=1, max_length=2048)]
PROBE_LAYERS = Annotated[list[INDEX], Field(min_length=1, max_length=28)]
TIME_BUDGET = Annotated[StrictFloat, Field(gt=0, allow_inf_nan=False)]

MAX_MEDIA_BYTES = 4 * 1024 * 1024
MAX_MEDIA_BASE64 = 4 * ((MAX_MEDIA_BYTES + 2) // 3)
MAX_TEXT_BYTES = 32 * 1024
MAX_INPUT_MEDIA_BYTES = 8 * 1024 * 1024
MAX_JOB_BYTES = 4 * 1024 * 1024
MAX_BATCH = 16
MAX_SET_INPUTS = 256
MAX_RULES = 64
MAX_COMPARE_ITEMS = 32
MAX_OUTPUT_DIMS = 16
MAX_SWEEP = 32
MAX_ASYNC_SWEEP = 128
MAX_HEAD_SCALES = 128
MAX_SPAN_PAIRS = 8
MAX_STATE_ROWS = 2048
MAX_JOB = 1000
MAX_PAGE = 32
MAX_TOKENIZER_COMPARE = 13
MAX_TOKENIZER_TEXTS = 32
MAX_DETOKENIZE_IDS = 8192
MAX_VOCAB_ITEMS = 64
TEXT = Annotated[str, Field(min_length=1, max_length=MAX_TEXT_BYTES)]
TOKENIZER_TEXT = Annotated[str, Field(min_length=0, max_length=MAX_TEXT_BYTES)]
TOKEN_ID = Annotated[StrictInt, Field(ge=0, le=1_000_000)]
OUTPUT_DIM = Annotated[StrictInt, Field(ge=1, le=3072, description="Leading dimensions to keep, at most the model width.")]
OUTPUT_DIMS = Annotated[list[OUTPUT_DIM], Field(min_length=1, max_length=MAX_OUTPUT_DIMS)]
LABELS = Annotated[list[Annotated[str, Field(min_length=1, max_length=128)] | StrictInt],
                   Field(min_length=1, max_length=MAX_COMPARE_ITEMS)]

# Zero-based, for the pinned EmbeddingGemma 2 six-layer SWA pattern.
FULL_ATTENTION_LAYERS = {"embeddinggemma2": (5, 11, 17, 23)}

# Model dimensions and limits are for the precise artifacts in assets.lock.json (and OpenAI API models).
MODELS = {
    "e5": {"name": "multilingual-e5-small", "dimension": 384, "max_tokens": 511,
           "layers": 12, "heads": 12, "state_dimension": 384, "pooling": "mean"},
    "minilm": {"name": "paraphrase-multilingual-MiniLM-L12-v2", "dimension": 384, "max_tokens": 128,
               "layers": 12, "heads": 12, "state_dimension": 384, "pooling": "mean"},
    "qwen3": {"name": "Qwen3-Embedding-0.6B", "dimension": 1024, "max_tokens": 1024,
              "layers": 28, "heads": 16, "state_dimension": 1024, "pooling": "last"},
    "embeddinggemma2": {"name": "EmbeddingGemma 2", "dimension": 768, "max_tokens": 2048,
                        "layers": 24, "heads": 4, "state_dimension": 512, "pooling": "mean"},
    "text-embedding-3-small": {"name": "OpenAI text-embedding-3-small", "dimension": 1536, "max_tokens": 8191,
                               "layers": None, "heads": None, "state_dimension": None, "pooling": "api"},
    "text-embedding-3-large": {"name": "OpenAI text-embedding-3-large", "dimension": 3072, "max_tokens": 8191,
                               "layers": None, "heads": None, "state_dimension": None, "pooling": "api"},
}


def is_openai_model(model: str) -> bool:
    return model in OPENAI_MODELS


def check_openai_capabilities(model: str, item: dict) -> None:
    """Reject white-box options, masks, sequence sets, and non-text parts for OpenAI models."""
    if "sequence_set" in item:
        raise Failure("unsupported_feature", f"{model} does not support sequence sets")
    if item.get("mask"):
        raise Failure("unsupported_feature", f"{model} does not support attention masks")
    for option in OPENAI_WHITEBOX_OPTIONS:
        if item.get(option):
            raise Failure("unsupported_feature", f"{model} does not support {option}")
    for part in item.get("parts") or []:
        if part.get("type") != "text":
            raise Failure("unsupported_modality", f"{model} only accepts text input")

MEDIA_KINDS = {"image/png": "image", "image/jpeg": "image", "audio/wav": "audio", "video/mp4": "video"}


class Failure(Exception):
    def __init__(self, code, message, *, retryable=False, **details):
        super().__init__(message)
        self.info = {"code": code, "message": message, "retryable": retryable, **details}


def check_count(field, count, limit, expected=None):
    """Lengths only. Do not echo an oversized collection into an error."""
    if count > limit:
        raise Failure("limit_exceeded", f"{field} has {count} entries, maximum {limit}",
                      field=field, count=count, limit=limit)
    if type(expected) is int and expected != count:
        raise Failure("count_mismatch", f"{field} received {count} entries, expected {expected}",
                      field=field, count=count, limit=limit, expected=expected)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class TextPart(StrictModel):
    type: Literal["text"]
    text: Annotated[str, Field(max_length=MAX_TEXT_BYTES)]


class MediaPart(StrictModel):
    type: Literal["image", "audio", "video"]
    media_id: MEDIA_ID


class Multipart(StrictModel):
    parts: Annotated[list[Annotated[TextPart | MediaPart, Field(discriminator="type")]],
                     Field(min_length=1, max_length=32)]


class TaskText(StrictModel):
    """Text with an optional model task. Only document accepts a nonempty title."""
    text: TEXT
    task: TASK = "none"
    title: Annotated[str, Field(max_length=MAX_TEXT_BYTES)] | None = None

    @model_validator(mode="after")
    def check_title(self):
        if self.title and self.task != "document":
            raise ValueError("title requires task=document")
        return self


TextInput = TEXT | TaskText
Input = Annotated[str, Field(max_length=MAX_TEXT_BYTES)] | TaskText | Multipart
REFERENCES = Annotated[list[TextInput], Field(max_length=MAX_BATCH)]


class Invertible(StrictModel):
    invert: StrictBool = Field(default=False, description="Select the complement, including control tokens.")


class AllTokens(Invertible):
    kind: Literal["all"]


class TokenRange(Invertible):
    kind: Literal["range"]
    start: INDEX
    end: INDEX


class ModalitySelector(Invertible):
    kind: Literal["modality"]
    modality: MODALITIES


class PartSelector(Invertible):
    kind: Literal["part"]
    part: Annotated[StrictInt, Field(ge=0, lt=32)]


class TextMatch(StrictModel):
    """Zero-based occurrence of an exact, non-overlapping substring of the formatted text."""
    match_text: TEXT
    occurrence: Annotated[StrictInt, Field(ge=0, lt=MAX_TEXT_BYTES)] = 0


class CharacterSpan(StrictModel):
    """Half-open Unicode code point indices in the formatted text."""
    char_span: Annotated[list[Annotated[StrictInt, Field(ge=0, le=MAX_TEXT_BYTES)]], Field(min_length=2, max_length=2)]


class SpecialToken(Invertible):
    """Require the actual vocabulary BOS/EOS at the corresponding boundary."""
    special: Literal["bos", "eos"]


class InvertedName(StrictModel):
    """Use a bare name for the span itself, or this object for its complement."""
    name: NAMED_SPAN
    invert: Literal[True]

    @field_validator("invert", mode="before")
    @classmethod
    def require_true(cls, value):
        if value is not True:
            raise ValueError("Use the bare span name unless invert is true")
        return value


class RuleMatch(TextMatch, Invertible):
    pass


class RuleCharacters(CharacterSpan, Invertible):
    pass


SpanArray = Annotated[list[INDEX], Field(min_length=2, max_length=2)]
Span = NAMED_SPAN | SpanArray | TextMatch | CharacterSpan
Selector = (Annotated[AllTokens | TokenRange | ModalitySelector | PartSelector, Field(discriminator="kind")]
            | NAMED_SPAN | InvertedName | SpanArray | RuleMatch | RuleCharacters | SpecialToken)


class SpanPair(StrictModel):
    name: Annotated[str, Field(min_length=1, max_length=64)]
    query_span: Span
    key_span: Span


SpanPairs = Annotated[list[SpanPair], Field(min_length=1, max_length=MAX_SPAN_PAIRS)]


class Scope(StrictModel):
    layers: AXIS = "all"
    heads: AXIS = Field(default="all", description="Zero-based query head indices, or all.")


class MaskRule(Scope):
    action: Literal["allow", "block", "bias"] = "bias"
    bias: FINITE_F32 | None = None
    query: Selector
    key: Selector | None = None
    diagonal: StrictBool = Field(default=False, description="Edit only (i,i) in query and optional key intersection.")

    @model_validator(mode="after")
    def validate_bias(self):
        if (self.action == "bias") != (self.bias is not None):
            raise ValueError("Specify a finite bias for a bias rule, or action allow/block without bias")
        if self.key is None and not self.diagonal:
            raise ValueError("Specify key unless diagonal is true")
        return self


class HeadScale(Scope):
    """Multiply the selected query head outputs before O projection. Overlaps multiply."""
    scale: FINITE_F32


class AttentionMask(Scope):
    layout_id: LAYOUT_ID | None = None
    preset: PRESETS = "native"
    window_size: Annotated[INDEX | None, Field(description="Symmetric window radius, required only for window.")] = None
    rules: Annotated[list[MaskRule], Field(max_length=MAX_RULES)] = Field(default_factory=list)
    expected_rule_count: Annotated[StrictInt, Field(ge=0, description="Reject a truncated rules array.")] | None = None
    head_scales: Annotated[list[HeadScale], Field(max_length=MAX_HEAD_SCALES)] = Field(default_factory=list)
    allow_empty_row: StrictBool = Field(default=False, description="Return zero probabilities on fully masked rows.")

    @model_validator(mode="after")
    def validate_preset(self):
        if self.expected_rule_count is not None and self.expected_rule_count != len(self.rules):
            raise ValueError("mask.rules length differs from expected_rule_count")
        if (self.preset == "window") != (self.window_size is not None):
            raise ValueError("Supply window_size exactly when preset is window")
        if self.preset == "native" and (self.layers != "all" or self.heads != "all"):
            raise ValueError("Set layers and heads on a non-native preset or on individual rules")
        return self


class NamedMask(StrictModel):
    name: Annotated[str, Field(min_length=1, max_length=80)]
    mask: AttentionMask


class EmbeddingItem(StrictModel):
    input: Input
    mask: AttentionMask | None = None


BatchItem = EmbeddingItem | Input


class TextOptions(StrictModel):
    mask: AttentionMask | None = None
    pool_span: Span | None = None
    pooling_override: POOLING | None = None
    attention_stats: StrictBool = False
    span_pairs: SpanPairs | None = None
    span_pairs_granularity: GRANULARITY = "head"
    pad_gemm_rows: StrictBool = False
    position_ids: POSITIONS | None = None
    reset_span_positions: Span | None = None


class ComparisonItem(TextOptions):
    input: TextInput


class ExperimentItem(TextOptions):
    input: Input
    return_token_states_span: Span | None = None
    layer_probe_layers: PROBE_LAYERS | None = None
    return_layer_vectors: StrictBool = False


SyncItem = ExperimentItem | Input
ComparisonInputs = Annotated[list[ComparisonItem | TextInput], Field(min_length=1, max_length=MAX_COMPARE_ITEMS)]


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return sha256(canonical(value).encode()).hexdigest()


def mask_scopes(mask):
    yield from mask["rules"]
    yield from mask.get("head_scales", [])
    if "preset" in mask:
        yield mask


def normalized_item(model, item, *, mask=None):
    """Format once; positional experiments and inference use the very same parts."""
    if isinstance(item, (EmbeddingItem, TextOptions)):
        if "mask" in item.model_fields_set:
            mask = item.mask
        item = item.input
    prepared = {}
    if isinstance(item, Multipart):
        parts = item.model_dump()["parts"]
    else:
        text = item
        if isinstance(item, TaskText):
            text, sections = format_text(model, item.text, item.task, item.title)
            if sections["body_start"]:
                prepared["sections"] = sections
        parts = [{"type": "text", "text": text}]
    if mask is not None:
        source = mask
        mask = {"layout_id": source.layout_id, "rules": [r.model_dump(exclude_none=True) for r in source.rules]}
        for rule in mask["rules"]:
            if not rule["diagonal"]:
                del rule["diagonal"]
            rule.setdefault("key", {"kind": "all"})
            for axis in ("query", "key"):
                selector = token_span(rule[axis])
                if not selector.get("invert"):
                    selector.pop("invert", None)
                if "start" in selector:
                    selector["kind"] = "range"
                rule[axis] = selector
        if source.head_scales:
            mask["head_scales"] = [s.model_dump() for s in source.head_scales]
        if source.allow_empty_row:
            mask["allow_empty_row"] = True
        if source.preset != "native":
            mask.update(source.model_dump(include={"preset", "layers", "heads", "window_size"}, exclude_none=True))
        for operation in mask_scopes(mask):
            for axis in ("layers", "heads"):
                if operation[axis] != "all":
                    operation[axis] = sorted(set(operation[axis]))
        if mask == {"layout_id": None, "rules": []}:
            mask = None
    # Check Unicode here so SQLite, native JSON and the request fingerprint agree.
    try:
        canonical(parts).encode()
    except UnicodeEncodeError as exc:
        raise Failure("invalid_input", "Input contains invalid Unicode") from exc
    return {**prepared, "parts": parts, "mask": mask}


def token_span(value):
    if isinstance(value, list):
        return {"start": value[0], "end": value[1]}
    return {"name": value} if isinstance(value, str) else value


def check_dimensions(model, dims):
    width = MODELS[model]["dimension"]
    if not dims or len(set(dims)) != len(dims) or any(type(d) is not int or not 1 <= d <= width for d in dims):
        raise Failure("invalid_input", f"Specify distinct output dimensions in [1, {width}] for {model}")
    return dims


def experiment_items(model, inputs, *, mask=None, output_dim=None, use_cache=True, **defaults):
    """Apply explicit per-item overrides, including false and null, before validation."""
    if output_dim is not None:
        check_dimensions(model, [output_dim])
    rows = 0
    result = []
    for item in inputs:
        prepared = normalized_item(model, item, mask=mask)
        if output_dim is not None:
            prepared["output_dim"] = output_dim
        if is_openai_model(model) and use_cache is False:
            prepared["use_cache"] = False
        options = defaults
        if isinstance(item, TextOptions):
            options = {**defaults, **{k: getattr(item, k) for k in item.model_fields_set - {"input", "mask"}}}
        for key, value in options.items():
            if not value or (key == "span_pairs_granularity" and value == "head"):
                continue
            if key in ("pool_span", "return_token_states_span", "reset_span_positions"):
                value = value.model_dump() if isinstance(value, BaseModel) else token_span(value)
                if key == "return_token_states_span" and "start" in value:
                    rows += max(0, value["end"] - value["start"])
            if key == "span_pairs":
                value = [pair.model_dump() for pair in value]
            prepared[key] = value
        if is_openai_model(model):
            check_openai_capabilities(model, prepared)
        pairs = prepared.get("span_pairs", [])
        if (isinstance(item, TextOptions) and "span_pairs" in item.model_fields_set and not pairs
                and "span_pairs_granularity" not in item.model_fields_set):
            prepared.pop("span_pairs_granularity", None)
        if "span_pairs_granularity" in prepared:
            if not pairs:
                raise Failure("invalid_input", "Reduced span_pairs_granularity requires span_pairs")
            # Reduced responses contain only masses. Skip full per-head entropy in the CPU worker.
            prepared.pop("attention_stats", None)
        if len({pair["name"] for pair in pairs}) != len(pairs):
            raise Failure("invalid_input", "Span pair names must be unique")
        if "position_ids" in prepared and "reset_span_positions" in prepared:
            raise Failure("invalid_input", "Use either position_ids or reset_span_positions")
        if prepared.get("return_layer_vectors") and not prepared.get("layer_probe_layers"):
            raise Failure("invalid_input", "return_layer_vectors requires layer_probe_layers")
        result.append(prepared)
    if rows > MAX_STATE_ROWS:
        raise Failure("invalid_input", f"Request at most {MAX_STATE_ROWS} token state rows across all items")
    return result


def mask_id(layout_id, mask):
    if not mask or not (mask["rules"] or "preset" in mask or "head_scales" in mask or "allow_empty_row" in mask):
        return None
    return digest([layout_id, {k: v for k, v in mask.items() if k != "layout_id"}])


def encode_f32(vector):
    return base64.b64encode(struct.pack(f"<{len(vector)}f", *vector)).decode("ascii")


def render_embedding(result, encoding):
    if encoding == "float" and "sequence_count" in result:
        # The durable store always holds compact base64, including nested vectors.
        def expand(node):
            if isinstance(node, list):
                return [expand(v) for v in node]
            if not isinstance(node, dict):
                return node
            if "dimension" in node and ("embedding" in node or "vector" in node):
                key = "embedding" if "embedding" in node else "vector"
                raw = base64.b64decode(node[key], validate=True)
                return {**node, key: list(struct.unpack(f"<{node['dimension']}f", raw))}
            return {k: expand(v) for k, v in node.items()}

        return {**expand(result), "encoding": "float"}
    if encoding == "f32_base64" or "embedding" not in result:
        return result
    vector = base64.b64decode(result["embedding"])
    return {**result, "encoding": "float", "embedding": list(struct.unpack(f"<{result['dimension']}f", vector))}
