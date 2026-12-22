"""Resolve formatted Unicode text against one exact, control-inclusive worker layout."""
import base64
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
import unicodedata

from contracts import Failure, MAX_STATE_ROWS, token_span


def _normalized_units(text, form, merge_spaces):
    """Keep source intervals even when normalization expands or combines characters."""
    i = 0
    while i < len(text):
        start = i
        i += 1
        if merge_spaces and text[start].isspace():
            while i < len(text) and text[i].isspace():
                i += 1
            yield start, i, " " if start and i < len(text) else ""
            continue
        if form:
            while i < len(text) and (unicodedata.combining(text[i]) or text[i] in "\uff9e\uff9f"):
                i += 1
        part = text[start:i]
        yield start, i, unicodedata.normalize(form, part) if form else part


def sourced_tokens(layout):
    """Positions originating in the input, including any literal special tokens."""
    return [i for span in layout["spans"] if span["parts"] for i in range(span["start"], span["end"])]


class TokenOffsets:
    def __init__(self, text, layout):
        self.text = text
        self.layout_id = layout["layout_id"]
        self.count = layout["token_count"]
        pieces = layout["piece_bytes"]
        if len(pieces) != self.count:
            raise ValueError("Misaligned worker token bytes")
        # Only automatically inserted controls have no originating input parts.
        # A literal special token in the input still occupies source characters.
        self.tokens = sourced_tokens(layout)
        raw = [base64.b64decode(pieces[i], validate=True) for i in self.tokens]
        self.boundaries = [0]
        for piece in raw:
            self.boundaries.append(self.boundaries[-1] + len(piece))
        actual = b"".join(raw)
        for form, merge in ((None, False), ("NFC", False), ("NFKC", False), ("NFKC", True)):
            units = list(_normalized_units(text, form, merge))
            target = "".join(s for _, _, s in units).encode()
            # SentencePiece can insert a synthetic initial space. Validate the
            # entire byte stream before mapping any substring, including repeats.
            if actual in (target, b" " + target):
                offset = len(actual) - len(target)
                self.starts, self.ends = [], []
                for start, end, s in units:
                    self.starts.extend([offset] * (end - start))
                    offset += len(s.encode())
                    self.ends.extend([offset] * (end - start))
                return
        raise Failure("invalid_input", "Cannot align the tokenizer's normalized bytes with this input. "
                      "Use inspect_input and supply token ranges instead.")

    def resolve(self, value):
        if "match_text" in value:
            needle = value["match_text"]
            end = 0
            for _ in range(value["occurrence"] + 1):
                start = self.text.find(needle, end)
                if start < 0:
                    raise Failure("invalid_input", "match_text occurrence was not found in the formatted text")
                end = start + len(needle)
        else:
            start, end = value["char_span"]
        if not 0 <= start < end <= len(self.text):
            raise Failure("invalid_input", "char_span must be a nonempty range within the formatted text")
        left, right = self.starts[start], self.ends[end - 1]
        if left >= right:
            raise Failure("invalid_input", "No tokens overlap the requested characters")
        first = bisect_right(self.boundaries, left) - 1
        last = bisect_left(self.boundaries, right) - 1
        return {"start": self.tokens[first], "end": self.tokens[last] + 1}


SPAN_OPTIONS = ("pool_span", "return_token_states_span", "reset_span_positions")


def is_text_span(value):
    return isinstance(value, str) or (isinstance(value, dict) and
                                      any(k in value for k in ("name", "match_text", "char_span")))


def needs_selector_layout(value):
    return is_text_span(value) or "special" in value or value.get("invert", False)


def needs_layout(body):
    return ("reset_span_positions" in body or any(is_text_span(body.get(key)) for key in SPAN_OPTIONS)
            or any(needs_selector_layout(r[k]) for r in body.get("rules", []) for k in ("query", "key"))
            or any(is_text_span(p[k]) for p in body.get("span_pairs", []) for k in ("query_span", "key_span")))


def complement(selector, layout):
    """Invert ordered intervals over all real input tokens, including inserted controls."""
    n = layout["token_count"]
    kind = selector.get("kind")
    if "start" in selector:
        excluded = [(selector["start"], selector["end"])]
    elif kind == "all":
        excluded = [(0, n)]
    else:
        excluded = [(s["start"], s["end"]) for s in layout["spans"]
                    if (kind == "modality" and s["modality"] == selector["modality"])
                    or (kind == "part" and selector["part"] in s["parts"])]
    if not excluded:
        raise Failure("invalid_input", "No tokens matched the selector to invert")
    ranges = []
    cursor = 0
    for start, end in excluded:
        if not cursor <= start < end <= n:
            raise Failure("invalid_input", "Invalid token range for invert")
        if cursor < start:
            ranges.append({"start": cursor, "end": start})
        cursor = end
    if cursor < n:
        ranges.append({"start": cursor, "end": n})
    if not ranges:
        raise Failure("invalid_input", "Inverted selector matches no tokens")
    return ranges


@dataclass
class RequestSpans:
    """Shared only by items of one request. Cache at most the most recent layout."""
    remaining_rows: int = MAX_STATE_ROWS
    layout: dict | None = None
    parts: list | None = None
    offsets: TokenOffsets | None = None
    fallback_key: tuple | None = None
    fallback_ranges: dict | None = None

    def _from_offsets(self, layout, sections, parts):
        """Assign a token straddling the header/body boundary to the body once.

        For unformatted text the worker has already marked inserted controls.
        No second tokenization, byte reconstruction or text search is needed.
        """
        content = [s for s in layout["spans"] if s["parts"]]
        if not content:
            raise Failure("invalid_input", "The input body has no tokens after tokenization")
        start, end = content[0]["start"], content[-1]["end"]
        if not sections:
            return {"prefix": None, "title": None, "body": [start, end]}
        text = parts[0]["text"]
        offsets = self.offsets if layout is self.layout else None
        if offsets is None:
            offsets = TokenOffsets(text, layout)
            if layout is self.layout:
                self.offsets = offsets
        boundary = offsets.resolve({"char_span": [sections["body_start"], len(text)]})["start"]
        prefix = [start, boundary] if start < boundary else None
        title = None
        if sections["title"]:
            span = offsets.resolve({"char_span": sections["title"]})
            title = [span["start"], span["end"]]
            if title[1] > boundary:
                raise Failure("invalid_input", "The tokenizer merged title and body into one token")
        return {"prefix": prefix, "title": title, "body": [boundary, end]}

    async def named(self, layout, sections, parts, get_layout=None):
        if not sections or get_layout is None:
            return self._from_offsets(layout, sections, parts)
        key = (layout["layout_id"], sections)
        if self.fallback_key == key:
            return self.fallback_ranges
        try:
            return self._from_offsets(layout, sections, parts)
        except Failure:
            # SentencePiece may replace unknown Unicode with <unk> or collapse
            # whitespace across a separator. Compare the tokenized fragments
            # with the *entire* actual input; never guess a position by length.
            text = parts[0]["text"]
            start = sections["body_start"]
            title = sections["title"]
            fragments = [("header", text[:title[0] if title else start])]
            if title:
                fragments.append(("title", text[slice(*title)]))
            fragments.append(("body", text[start:]))
            indices = sourced_tokens(layout)
            actual = [layout["piece_bytes"][i] for i in indices]
            cursor = 0
            result = {"prefix": None, "title": None, "body": None}
            for name, fragment in fragments:
                if not fragment and name == "header":
                    continue
                sample = await get_layout(fragment)
                pieces = [sample["piece_bytes"][i] for i in sourced_tokens(sample)]
                end = cursor + len(pieces)
                if not pieces:
                    raise Failure("invalid_input", f"Named span '{name}' has no tokens after normalization")
                if actual[cursor:end] != pieces:
                    raise Failure("invalid_input", "Cannot align task parts with this tokenizer. "
                                  "Inspect the raw formatted string and use token ranges.")
                if name != "header":
                    # An independently tokenized part may begin with a standalone
                    # synthetic space. It belongs to the separator in the full input.
                    skip = int(len(pieces) > 1 and base64.b64decode(pieces[0], validate=True) == b" ")
                    result[name] = [indices[cursor + skip], indices[end - 1] + 1]
                cursor = end
            if cursor != len(actual):
                raise Failure("invalid_input", "The task fragments do not cover the input tokens")
            boundary = result["body"][0]
            if indices[0] < boundary:
                result["prefix"] = [indices[0], boundary]
            self.fallback_key, self.fallback_ranges = key, result
            return result

    async def resolve(self, body, get_layout, sections=None):
        resolved = {}
        if needs_layout(body):
            if body["parts"] != self.parts:
                self.layout = await get_layout()
                self.parts = body["parts"]
                self.offsets = None
            layout_id = self.layout["layout_id"]
            if body.get("layout_id", layout_id) != layout_id:
                raise Failure("invalid_input", "layout_id does not match this tokenized input")
            body["layout_id"] = layout_id
            resolved.update(await self.named(self.layout, sections, self.parts, get_layout))

        def span(value, details, key):
            value = token_span(value)
            invert = value.get("invert", False)
            if name := value.get("name"):
                selected = resolved[name]
                if selected is None:
                    raise Failure("invalid_input", f"Named span '{name}' is absent for this input. "
                                  "Check the task, model and document title with inspect_input.")
                value = token_span(selected)
            elif special := value.get("special"):
                bos = special == "bos"
                if not self.layout["first_is_bos" if bos else "last_is_eos"]:
                    raise Failure("invalid_input", f"This input has no boundary {special} token")
                index = 0 if bos else self.layout["token_count"] - 1
                value = {"start": index, "end": index + 1}
            elif is_text_span(value):
                if self.offsets is None:
                    text = "".join(p["text"] for p in self.parts)
                    self.offsets = TokenOffsets(text, self.layout)
                value = self.offsets.resolve(value)
            if invert:
                ranges = complement(value, self.layout)
                details[key] = [[r["start"], r["end"]] for r in ranges]
                return ranges[0] if len(ranges) == 1 else {"kind": "ranges", "ranges": ranges}
            if "start" in value:
                details[key] = [value["start"], value["end"]]
            return value

        for key in SPAN_OPTIONS:
            if key in body:
                body[key] = span(body[key], resolved, key)
        if "reset_span_positions" in body:
            reset = body.pop("reset_span_positions")
            count = self.layout["token_count"]
            if not 0 <= reset["start"] < reset["end"] <= count:
                raise Failure("invalid_input", "Invalid reset_span_positions range")
            positions = list(range(count))
            positions[reset["start"]:reset["end"]] = range(reset["end"] - reset["start"])
            body["position_ids"] = positions
        for group, keys in (("rules", ("query", "key")), ("span_pairs", ("query_span", "key_span"))):
            if group not in body:
                continue
            entries = []
            for i, original in enumerate(body[group]):
                entry = original.copy()
                details = {}
                for key in keys:
                    value = span(entry[key], details, key)
                    if group == "rules" and "start" in value:
                        value = {"kind": "range", **value}
                    entry[key] = value
                entries.append(entry)
                if details:
                    ident = {"index": i} if group == "rules" else {"name": entry["name"]}
                    resolved.setdefault(group, []).append({**ident, **details})
            body[group] = entries
        if states := body.get("return_token_states_span"):
            if states["end"] - states["start"] > self.remaining_rows:
                raise Failure("invalid_input", f"Request at most {MAX_STATE_ROWS} token state rows across all items")
        return resolved

    def record(self, body):
        if states := body.get("return_token_states_span"):
            self.remaining_rows -= states["end"] - states["start"]
