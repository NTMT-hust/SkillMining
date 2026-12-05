"""BIO tokenization, span conversion, annotation I/O, agreement, and splits.

This module uses only the Python standard library so annotation preparation,
leakage-free splitting, M1 BIO conversion, and span evaluation run anywhere
without requiring PyTorch or Hugging Face Transformers.
"""

from __future__ import annotations

import csv
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .dictionary import SkillMatcher

OUTSIDE = "O"
BEGIN_SKILL = "B-SKILL"
INSIDE_SKILL = "I-SKILL"
BIO_LABELS: tuple[str, str, str] = (OUTSIDE, BEGIN_SKILL, INSIDE_SKILL)
LABEL_TO_ID: dict[str, int] = {label: index for index, label in enumerate(BIO_LABELS)}
ID_TO_LABEL: dict[int, str] = {index: label for index, label in enumerate(BIO_LABELS)}
IGNORE_INDEX = -100

# Common slash-joined technical expressions that form a single concept rather
# than a slash-separated list of distinct skills (e.g. "Python/Java").
_SLASH_TECH_TERMS = frozenset({
    "ci/cd", "cd/ci", "ui/ux", "ux/ui", "tcp/ip", "pl/sql",
    "i/o", "os/2", "s/4hana", "r/3", "a/b", "qa/qc",
})

# Built-in multi-syllable Vietnamese compounds common in IT and BA job postings,
# used when deterministic PhoBERT compound segmentation is requested without an
# external segmenter library.
_BUILTIN_VI_COMPOUNDS = frozenset({
    "phân tích", "nghiệp vụ", "phân tích nghiệp vụ", "cơ sở dữ liệu",
    "cơ sở", "dữ liệu", "lập trình", "phần mềm", "hệ thống", "ứng dụng",
    "phát triển", "kiểm thử", "bảo mật", "trí tuệ nhân tạo", "học máy",
    "học sâu", "xử lý ngôn ngữ tự nhiên", "kho dữ liệu", "điện toán đám mây",
    "quản lý dự án", "quản lý", "dự án", "yêu cầu", "khách hàng", "tài liệu",
    "quy trình", "giao tiếp", "làm việc nhóm", "giải quyết vấn đề",
    "kinh nghiệm", "kỹ năng", "kiến trúc", "vi dịch vụ", "tích hợp",
    "triển khai", "vận hành", "mạng máy tính", "an toàn thông tin",
})

_VI_DIACRITIC_CHARS = frozenset(
    "ăâđêôơưĂÂĐÊÔƠƯ"
    "áàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ"
    "ÁÀẢÃẠẮẰẲẴẶẤẦẨẪẬÉÈẺẼẸẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌỐỒỔỖỘỚỜỞỠỢÚÙỦŨỤỨỪỬỮỰÝỲỶỸỴ"
)
_VI_FUNCTION_WORDS = frozenset({
    "va", "cua", "cho", "voi", "cac", "trong", "duoc", "co", "khong",
    "nhung", "hoac", "tren", "theo", "nam", "tot", "biet", "thanh", "thao",
})

# Matches leading-dot tech names (.NET), dotted/hyphenated tech identifiers
# (Node.js, ASP.NET, T-SQL, scikit-learn), C++/C#/F# suffixes, words, or single
# non-whitespace punctuation characters.
_RAW_TOKEN_RE = re.compile(
    r"\.[A-Za-z][A-Za-z0-9_+#.-]*[A-Za-z0-9+#]"
    r"|\.[A-Za-z][A-Za-z0-9_]*"
    r"|\w+(?:[./-]\w+)+[+#]*"
    r"|\w+[+#]+"
    r"|\w+"
    r"|[^\w\s]",
    re.UNICODE,
)

# Sentence boundaries: line breaks, semicolons, bullet markers, or sentence
# punctuation followed by whitespace and an uppercase/Vietnamese/bullet start.
_SENTENCE_SPLIT_RE = re.compile(
    r"(?:\r?\n)+"
    r"|\s*;\s*"
    r"|(?<=[.!?])\s+(?=[A-ZÀ-Ỹ0-9•\-*])",
    re.UNICODE,
)


@dataclass(frozen=True)
class TokenOffset:
    """One token and its half-open character interval [start, end) in text."""

    text: str
    start: int
    end: int


@dataclass(frozen=True)
class BioSpan:
    """One contiguous skill span in both token coordinates and character offsets."""

    tok_start: int
    tok_end: int
    char_start: int
    char_end: int
    surface: str


@dataclass(frozen=True)
class AnnotatedSentence:
    """One tokenized sentence carrying BIO tags and corpus provenance."""

    posting_id: str
    sentence_id: str
    text: str
    tokens: tuple[str, ...]
    offsets: tuple[tuple[int, int], ...]
    tags: tuple[str, ...]
    source: str = "unknown"
    role: str = "unlabeled"
    language: str = "unknown"
    annotation_status: str = "gold"

    def __post_init__(self) -> None:
        if len(self.tokens) != len(self.tags):
            raise ValueError(
                f"Sentence {self.sentence_id!r} has {len(self.tokens)} tokens "
                f"but {len(self.tags)} tags."
            )
        if self.offsets and len(self.offsets) != len(self.tokens):
            raise ValueError(
                f"Sentence {self.sentence_id!r} has {len(self.tokens)} tokens "
                f"but {len(self.offsets)} offsets."
            )
        for tag in self.tags:
            if tag not in LABEL_TO_ID:
                raise ValueError(
                    f"Invalid BIO tag {tag!r} in {self.sentence_id!r}; "
                    f"expected one of {BIO_LABELS}."
                )

    def spans(self) -> list[BioSpan]:
        """Extract contiguous skill spans from this sentence's BIO tags."""
        return bio_to_spans(self.tokens, self.offsets, self.tags, source_text=self.text)

    def to_dict(self) -> dict[str, object]:
        return {
            "posting_id": self.posting_id,
            "sentence_id": self.sentence_id,
            "source": self.source,
            "role": self.role,
            "language": self.language,
            "annotation_status": self.annotation_status,
            "text": self.text,
            "tokens": list(self.tokens),
            "offsets": [[start, end] for start, end in self.offsets],
            "tags": list(self.tags),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> AnnotatedSentence:
        tokens = tuple(str(tok) for tok in payload["tokens"])  # type: ignore[index]
        raw_tags = [ normalize_bio_tag(str(tag)) for tag in payload["tags"] ]  # type: ignore[index]
        tags = tuple(repair_bio_tags(raw_tags))
        text = str(payload.get("text") or " ".join(tok.replace("_", " ") for tok in tokens))
        raw_offsets = payload.get("offsets")
        if isinstance(raw_offsets, list) and len(raw_offsets) == len(tokens):
            offsets = tuple((int(pair[0]), int(pair[1])) for pair in raw_offsets)
        else:
            offsets = _reconstruct_offsets(text, tokens)
        language = str(payload.get("language") or "").strip()
        if not language or language == "unknown":
            language = detect_language(text)
        return cls(
            posting_id=str(payload["posting_id"]),
            sentence_id=str(payload.get("sentence_id") or f"{payload['posting_id']}#s0"),
            text=text,
            tokens=tokens,
            offsets=offsets,
            tags=tags,
            source=str(payload.get("source") or "unknown"),
            role=str(payload.get("role") or "unlabeled"),
            language=language,
            annotation_status=str(payload.get("annotation_status") or "gold"),
        )


def normalize_bio_tag(tag: str) -> str:
    """Map common BIO skill tag spellings (e.g. SkillSpan) into {O, B-SKILL, I-SKILL}."""
    cleaned = tag.strip()
    upper = cleaned.upper()
    if upper in LABEL_TO_ID:
        return upper
    if upper == "B" or upper.startswith("B-"):
        return BEGIN_SKILL
    if upper == "I" or upper.startswith("I-"):
        return INSIDE_SKILL
    if upper in {"O", "0", ""}:
        return OUTSIDE
    raise ValueError(f"Unrecognized BIO tag: {tag!r}")


def repair_bio_tags(tags: Sequence[str], *, strict: bool = False) -> list[str]:
    """Ensure valid IOB2 transitions, repairing stray I-SKILL tags unless strict."""
    repaired: list[str] = []
    previous = OUTSIDE
    for index, raw in enumerate(tags):
        tag = normalize_bio_tag(raw)
        if tag == INSIDE_SKILL and previous == OUTSIDE:
            if strict:
                raise ValueError(f"Invalid I-SKILL at position {index} after O.")
            tag = BEGIN_SKILL
        repaired.append(tag)
        previous = tag
    return repaired


def detect_language(text: str) -> str:
    """Classify a sentence or posting as 'vi', 'en', 'mixed', or 'unknown'."""
    words = re.findall(r"[^\W\d_]+", text, flags=re.UNICODE)
    if not words:
        return "unknown"
    vi_count = 0
    en_count = 0
    for word in words:
        has_vi_char = any(ch in _VI_DIACRITIC_CHARS for ch in word)
        decomposed = unicodedata.normalize("NFD", word)
        has_comb_mark = any(unicodedata.category(ch) == "Mn" for ch in decomposed)
        lower = word.lower()
        if has_vi_char or has_comb_mark or lower in _VI_FUNCTION_WORDS:
            vi_count += 1
        elif word.isascii() and len(word) >= 2:
            en_count += 1
    total = len(words)
    vi_share = vi_count / total
    en_share = en_count / total
    if vi_share >= 0.15 and en_share >= 0.20:
        return "mixed"
    if vi_count > 0 and vi_share >= 0.10:
        return "vi"
    if en_count > 0:
        return "en"
    return "unknown"


def split_sentences_with_offsets(text: str) -> list[tuple[str, int, int]]:
    """Split posting text into (sentence, start, end) spans preserving exact offsets."""
    if not text or not text.strip():
        return []
    spans: list[tuple[str, int, int]] = []
    cursor = 0
    for match in _SENTENCE_SPLIT_RE.finditer(text):
        _append_trimmed_span(text, cursor, match.start(), spans)
        cursor = match.end()
    _append_trimmed_span(text, cursor, len(text), spans)
    return spans


def _append_trimmed_span(
    text: str,
    start: int,
    end: int,
    out: list[tuple[str, int, int]],
) -> None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start < end:
        out.append((text[start:end], start, end))


def _split_non_compound_slashes(
    token: TokenOffset,
    slash_terms: frozenset[str],
) -> list[TokenOffset]:
    if "/" not in token.text or token.text.casefold() in slash_terms:
        return [token]
    parts: list[TokenOffset] = []
    offset = token.start
    for index, piece in enumerate(token.text.split("/")):
        if index > 0:
            parts.append(TokenOffset("/", offset, offset + 1))
            offset += 1
        if piece:
            parts.append(TokenOffset(piece, offset, offset + len(piece)))
            offset += len(piece)
    return parts


def _merge_vi_compounds(
    tokens: list[TokenOffset],
    compounds: frozenset[str],
    max_words: int,
) -> list[TokenOffset]:
    if not compounds or len(tokens) < 2:
        return tokens
    merged: list[TokenOffset] = []
    index = 0
    total = len(tokens)
    while index < total:
        matched: TokenOffset | None = None
        upper_width = min(max_words, total - index)
        for width in range(upper_width, 1, -1):
            window = tokens[index : index + width]
            # Only merge adjacent whitespace-separated words (no punctuation gap).
            if any(
                window[pos + 1].start - window[pos].end > 2
                or not any(ch.isalpha() for ch in window[pos].text)
                for pos in range(width - 1)
            ):
                continue
            if not any(ch.isalpha() for ch in window[-1].text):
                continue
            phrase_key = " ".join(item.text.casefold() for item in window)
            if phrase_key in compounds:
                joined = "_".join(item.text for item in window)
                matched = TokenOffset(joined, window[0].start, window[-1].end)
                index += width
                break
        if matched is not None:
            merged.append(matched)
        else:
            merged.append(tokens[index])
            index += 1
    return merged


def tokenize_with_offsets(
    text: str,
    *,
    segment_vi_compounds: bool = False,
    extra_compounds: Iterable[str] = (),
    slash_terms: Iterable[str] = (),
) -> list[TokenOffset]:
    """Tokenize bilingual IT/BA text while preserving technical names and offsets.

    When ``segment_vi_compounds=True``, multi-syllable Vietnamese compounds are
    joined with underscores (``phân_tích_nghiệp_vụ``) to match PhoBERT's word-level
    pre-training format while retaining exact character offsets in ``text``.
    """
    allowed_slashes = _SLASH_TECH_TERMS | {
        term.strip().casefold() for term in slash_terms if "/" in term
    }
    raw_tokens: list[TokenOffset] = []
    for match in _RAW_TOKEN_RE.finditer(text):
        candidate = TokenOffset(match.group(0), match.start(), match.end())
        raw_tokens.extend(_split_non_compound_slashes(candidate, allowed_slashes))

    if not segment_vi_compounds:
        return raw_tokens

    compounds = set(_BUILTIN_VI_COMPOUNDS)
    for phrase in extra_compounds:
        normalized = " ".join(phrase.strip().casefold().split())
        if " " in normalized:
            compounds.add(normalized)
    max_words = max((phrase.count(" ") + 1 for phrase in compounds), default=1)
    return _merge_vi_compounds(raw_tokens, frozenset(compounds), max_words)


def to_phobert_token(token: str) -> str:
    """Format one word token for PhoBERT by joining internal spaces with '_'."""
    cleaned = token.strip()
    return re.sub(r"\s+", "_", cleaned) if cleaned else "_"


def spans_to_bio(
    tokens: Sequence[TokenOffset],
    spans: Sequence[tuple[int, int]],
) -> list[str]:
    """Convert non-overlapping character spans [start, end) to token BIO tags."""
    tags = [OUTSIDE] * len(tokens)
    ordered = sorted((int(start), int(end)) for start, end in spans if end > start)
    for span_start, span_end in ordered:
        overlapping = [
            idx
            for idx, tok in enumerate(tokens)
            if tok.end > span_start and tok.start < span_end
        ]
        if not overlapping:
            continue
        if any(tags[idx] != OUTSIDE for idx in overlapping):
            continue
        tags[overlapping[0]] = BEGIN_SKILL
        for idx in overlapping[1:]:
            tags[idx] = INSIDE_SKILL
    return tags


def bio_to_spans(
    tokens: Sequence[str],
    offsets: Sequence[tuple[int, int]] | None,
    tags: Sequence[str],
    *,
    source_text: str | None = None,
) -> list[BioSpan]:
    """Extract contiguous skill spans from BIO tags with character coordinates."""
    if len(tokens) != len(tags):
        raise ValueError("tokens and tags must have the same length.")
    clean_tags = repair_bio_tags(tags)
    effective_offsets = (
        list(offsets)
        if offsets is not None and len(offsets) == len(tokens)
        else list(_reconstruct_offsets(source_text or "", tokens))
    )

    spans: list[BioSpan] = []
    idx = 0
    total = len(tokens)
    while idx < total:
        if clean_tags[idx] != BEGIN_SKILL:
            idx += 1
            continue
        end_idx = idx + 1
        while end_idx < total and clean_tags[end_idx] == INSIDE_SKILL:
            end_idx += 1
        char_start = effective_offsets[idx][0]
        char_end = effective_offsets[end_idx - 1][1]
        if (
            source_text is not None
            and 0 <= char_start <= char_end <= len(source_text)
            and char_end > char_start
        ):
            surface = source_text[char_start:char_end]
        else:
            surface = " ".join(tok.replace("_", " ") for tok in tokens[idx:end_idx])
        spans.append(BioSpan(idx, end_idx, char_start, char_end, surface))
        idx = end_idx
    return spans


def _reconstruct_offsets(
    text: str,
    tokens: Sequence[str],
) -> tuple[tuple[int, int], ...]:
    offsets: list[tuple[int, int]] = []
    cursor = 0
    lower_text = text.lower()
    for token in tokens:
        surface = token.replace("_", " ")
        pos = lower_text.find(surface.lower(), cursor) if text else -1
        if pos >= 0:
            end = pos + len(surface)
            offsets.append((pos, end))
            cursor = end
        else:
            start = cursor + (1 if cursor > 0 else 0)
            end = start + len(surface)
            offsets.append((start, end))
            cursor = end
    return tuple(offsets)


def tag_sentence_with_dictionary(
    posting_id: str,
    sentence_id: str,
    sentence_text: str,
    matcher: SkillMatcher,
    *,
    source: str = "unknown",
    role: str = "unlabeled",
    segment_vi_compounds: bool = False,
    annotation_status: str = "silver_draft",
) -> AnnotatedSentence:
    """Tokenize one sentence and project M1 dictionary matches onto BIO tags."""
    tokens = tokenize_with_offsets(
        sentence_text,
        segment_vi_compounds=segment_vi_compounds,
    )
    mentions = matcher.find(sentence_text)
    char_spans = [(hit.start, hit.end) for hit in mentions]
    tags = spans_to_bio(tokens, char_spans)
    return AnnotatedSentence(
        posting_id=posting_id,
        sentence_id=sentence_id,
        text=sentence_text,
        tokens=tuple(tok.text for tok in tokens),
        offsets=tuple((tok.start, tok.end) for tok in tokens),
        tags=tuple(tags),
        source=source,
        role=role,
        language=detect_language(sentence_text),
        annotation_status=annotation_status,
    )


def predict_m1_on_sentences(
    sentences: Sequence[AnnotatedSentence],
    matcher: SkillMatcher,
) -> list[AnnotatedSentence]:
    """Run the M1 dictionary baseline on pre-tokenized gold sentences for RQ4."""
    predictions: list[AnnotatedSentence] = []
    for sentence in sentences:
        token_objs = [
            TokenOffset(tok, start, end)
            for tok, (start, end) in zip(sentence.tokens, sentence.offsets, strict=True)
        ]
        mentions = matcher.find(sentence.text)
        tags = spans_to_bio(token_objs, [(hit.start, hit.end) for hit in mentions])
        predictions.append(
            AnnotatedSentence(
                posting_id=sentence.posting_id,
                sentence_id=sentence.sentence_id,
                text=sentence.text,
                tokens=sentence.tokens,
                offsets=sentence.offsets,
                tags=tuple(tags),
                source=sentence.source,
                role=sentence.role,
                language=sentence.language,
                annotation_status="predicted",
            )
        )
    return predictions


def read_bio_jsonl(path: Path) -> list[AnnotatedSentence]:
    """Read sentence-level BIO annotations from UTF-8 JSON Lines."""
    sentences: list[AnnotatedSentence] = []
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
            sentences.append(AnnotatedSentence.from_dict(payload))
    return sentences


def write_bio_jsonl(path: Path, sentences: Sequence[AnnotatedSentence]) -> None:
    """Write sentence-level BIO annotations to UTF-8 JSON Lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for sentence in sentences:
            stream.write(json.dumps(sentence.to_dict(), ensure_ascii=False) + "\n")


def read_conll(
    path: Path,
    *,
    default_source: str = "conll",
    default_role: str = "unlabeled",
) -> list[AnnotatedSentence]:
    """Read CoNLL/SkillSpan two-column BIO files into AnnotatedSentence records."""
    sentences: list[AnnotatedSentence] = []
    tokens: list[str] = []
    tags: list[str] = []
    meta: dict[str, str] = {}
    sent_counter = 0

    def flush() -> None:
        nonlocal sent_counter
        if not tokens:
            meta.clear()
            return
        posting_id = (
            meta.get("posting_id")
            or meta.get("doc_id")
            or meta.get("id")
            or f"{path.stem}:{sent_counter}"
        )
        sentence_id = meta.get("sentence_id") or f"{posting_id}#s{sent_counter}"
        text = meta.get("text") or " ".join(tok.replace("_", " ") for tok in tokens)
        offsets = _reconstruct_offsets(text, tokens)
        sentences.append(
            AnnotatedSentence(
                posting_id=posting_id,
                sentence_id=sentence_id,
                text=text,
                tokens=tuple(tokens),
                offsets=offsets,
                tags=tuple(repair_bio_tags(tags)),
                source=meta.get("source", default_source),
                role=meta.get("role", default_role),
                language=meta.get("language") or detect_language(text),
                annotation_status=meta.get("annotation_status", "gold"),
            )
        )
        sent_counter += 1
        tokens.clear()
        tags.clear()
        meta.clear()

    with path.open("r", encoding="utf-8-sig") as stream:
        for line_no, raw_line in enumerate(stream, start=1):
            line = raw_line.strip()
            if not line:
                flush()
                continue
            if line.startswith("#"):
                body = line[1:].strip()
                if "=" in body:
                    key, value = body.split("=", 1)
                    meta[key.strip().lower()] = value.strip()
                continue
            if line.startswith("-DOCSTART-"):
                flush()
                continue
            parts = line.split("\t") if "\t" in line else line.split()
            if len(parts) < 2:
                raise ValueError(
                    f"Expected token and BIO tag on line {line_no} of {path}: {raw_line!r}"
                )
            tokens.append(parts[0])
            tags.append(normalize_bio_tag(parts[-1]))
    flush()
    return sentences


def write_conll(path: Path, sentences: Sequence[AnnotatedSentence]) -> None:
    """Write AnnotatedSentence records in two-column CoNLL BIO format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for sentence in sentences:
            stream.write(f"# posting_id = {sentence.posting_id}\n")
            stream.write(f"# sentence_id = {sentence.sentence_id}\n")
            stream.write(f"# role = {sentence.role}\n")
            stream.write(f"# source = {sentence.source}\n")
            stream.write(f"# language = {sentence.language}\n")
            for token, tag in zip(sentence.tokens, sentence.tags, strict=True):
                stream.write(f"{token}\t{tag}\n")
            stream.write("\n")


def load_annotations(path: Path) -> list[AnnotatedSentence]:
    """Load annotations from either JSONL (.jsonl) or CoNLL (.conll/.txt/.tsv)."""
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return read_bio_jsonl(path)
    if suffix in {".conll", ".bio", ".tsv", ".txt"}:
        return read_conll(path)
    raise ValueError(
        f"Unsupported annotation file extension {path.suffix!r}; "
        "use .jsonl or .conll/.tsv/.txt."
    )


def compute_iaa(
    annotator_a: Sequence[AnnotatedSentence],
    annotator_b: Sequence[AnnotatedSentence],
) -> dict[str, float | int]:
    """Compute token-level Cohen's kappa and exact-span F1 on double-labeled data."""
    by_id_b = {(item.posting_id, item.sentence_id): item for item in annotator_b}
    paired_a: list[AnnotatedSentence] = []
    paired_b: list[AnnotatedSentence] = []
    for sent_a in annotator_a:
        key = (sent_a.posting_id, sent_a.sentence_id)
        sent_b = by_id_b.get(key)
        if sent_b is None:
            continue
        if sent_a.tokens != sent_b.tokens:
            raise ValueError(
                f"Token mismatch between annotators in {key}: "
                f"{len(sent_a.tokens)} vs {len(sent_b.tokens)} tokens."
            )
        paired_a.append(sent_a)
        paired_b.append(sent_b)

    if not paired_a:
        raise ValueError("No overlapping (posting_id, sentence_id) pairs between annotators.")

    counts_a: Counter[str] = Counter()
    counts_b: Counter[str] = Counter()
    agree = 0
    total_tokens = 0
    spans_a: set[tuple[str, str, int, int]] = set()
    spans_b: set[tuple[str, str, int, int]] = set()

    for sent_a, sent_b in zip(paired_a, paired_b, strict=True):
        for tag_a, tag_b in zip(sent_a.tags, sent_b.tags, strict=True):
            counts_a[tag_a] += 1
            counts_b[tag_b] += 1
            if tag_a == tag_b:
                agree += 1
            total_tokens += 1
        for span in sent_a.spans():
            spans_a.add((sent_a.posting_id, sent_a.sentence_id, span.tok_start, span.tok_end))
        for span in sent_b.spans():
            spans_b.add((sent_b.posting_id, sent_b.sentence_id, span.tok_start, span.tok_end))

    p_obs = agree / total_tokens if total_tokens else 0.0
    p_exp = (
        sum(
            (counts_a[label] / total_tokens) * (counts_b[label] / total_tokens)
            for label in BIO_LABELS
        )
        if total_tokens
        else 0.0
    )
    kappa = (
        (1.0 if p_obs >= 1.0 else 0.0)
        if p_exp >= 1.0
        else (p_obs - p_exp) / (1.0 - p_exp)
    )

    overlap = len(spans_a & spans_b)
    denom = len(spans_a) + len(spans_b)
    span_f1 = (2.0 * overlap / denom) if denom else 1.0

    return {
        "paired_postings": len({sent.posting_id for sent in paired_a}),
        "paired_sentences": len(paired_a),
        "total_tokens": total_tokens,
        "token_accuracy": round(p_obs, 6),
        "cohen_kappa": round(kappa, 6),
        "annotator_a_spans": len(spans_a),
        "annotator_b_spans": len(spans_b),
        "exact_span_f1": round(span_f1, 6),
    }


def split_by_posting(
    sentences: Sequence[AnnotatedSentence],
    *,
    train_ratio: float = 0.70,
    dev_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[AnnotatedSentence]]:
    """Split sentences into train/dev/test by posting_id, stratified by (role, source).

    All sentences from a posting stay in the same split so duplicate or adjacent
    sentences from one advertisement never leak across train, dev, and test.
    """
    total_ratio = train_ratio + dev_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6 or min(train_ratio, dev_ratio, test_ratio) < 0:
        raise ValueError("Split ratios must be non-negative and sum to 1.0.")

    by_posting: dict[str, list[AnnotatedSentence]] = defaultdict(list)
    stratum_of: dict[str, tuple[str, str]] = {}
    for sentence in sentences:
        by_posting[sentence.posting_id].append(sentence)
        stratum_of.setdefault(sentence.posting_id, (sentence.role, sentence.source))

    strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    for posting_id in sorted(by_posting):
        strata[stratum_of[posting_id]].append(posting_id)

    rng = random.Random(seed)
    assignment: dict[str, str] = {}

    for key in sorted(strata):
        posting_ids = list(strata[key])
        rng.shuffle(posting_ids)
        n_total = len(posting_ids)
        if n_total == 1:
            assignment[posting_ids[0]] = "train"
            continue
        if n_total == 2:
            assignment[posting_ids[0]] = "train"
            assignment[posting_ids[1]] = "test" if test_ratio > 0 else "dev"
            continue

        n_dev = max(1, round(n_total * dev_ratio)) if dev_ratio > 0 else 0
        n_test = max(1, round(n_total * test_ratio)) if test_ratio > 0 else 0
        while n_dev + n_test >= n_total:
            if n_dev >= n_test and n_dev > 0:
                n_dev -= 1
            elif n_test > 0:
                n_test -= 1
        n_train = n_total - n_dev - n_test

        for pid in posting_ids[:n_train]:
            assignment[pid] = "train"
        for pid in posting_ids[n_train : n_train + n_dev]:
            assignment[pid] = "dev"
        for pid in posting_ids[n_train + n_dev :]:
            assignment[pid] = "test"

    splits: dict[str, list[AnnotatedSentence]] = {"train": [], "dev": [], "test": []}
    for posting_id, group in by_posting.items():
        splits[assignment[posting_id]].extend(group)
    return splits


def grouped_kfold_by_posting(
    sentences: Sequence[AnnotatedSentence],
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[list[AnnotatedSentence], list[AnnotatedSentence]]]:
    """Create grouped stratified K-fold splits by posting_id for small gold sets."""
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")

    by_posting: dict[str, list[AnnotatedSentence]] = defaultdict(list)
    stratum_of: dict[str, tuple[str, str]] = {}
    for sentence in sentences:
        by_posting[sentence.posting_id].append(sentence)
        stratum_of.setdefault(sentence.posting_id, (sentence.role, sentence.source))

    if len(by_posting) < n_splits:
        raise ValueError(
            f"Need at least {n_splits} unique postings for {n_splits}-fold CV, "
            f"got {len(by_posting)}."
        )

    strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    for posting_id in sorted(by_posting):
        strata[stratum_of[posting_id]].append(posting_id)

    rng = random.Random(seed)
    ordered_postings: list[str] = []
    for key in sorted(strata):
        bucket = list(strata[key])
        rng.shuffle(bucket)
        ordered_postings.extend(bucket)

    fold_ids: list[set[str]] = [set() for _ in range(n_splits)]
    for idx, posting_id in enumerate(ordered_postings):
        fold_ids[idx % n_splits].add(posting_id)

    folds: list[tuple[list[AnnotatedSentence], list[AnnotatedSentence]]] = []
    for fold_set in fold_ids:
        train_sents: list[AnnotatedSentence] = []
        val_sents: list[AnnotatedSentence] = []
        for posting_id, group in by_posting.items():
            if posting_id in fold_set:
                val_sents.extend(group)
            else:
                train_sents.extend(group)
        folds.append((train_sents, val_sents))
    return folds


def sample_postings_for_annotation(
    postings_csv: Path,
    *,
    sample_size: int = 250,
    roles_csv: Path | None = None,
    matcher: SkillMatcher | None = None,
    segment_vi_compounds: bool = True,
    seed: int = 42,
) -> list[AnnotatedSentence]:
    """Draw a stratified posting sample and convert its sentences to BIO drafts.

    When ``matcher`` is supplied, M1 matches are projected as ``silver_draft``
    tags to speed up manual review; annotators must adjudicate every sentence
    before marking ``annotation_status`` as ``gold``.
    """
    roles: dict[str, str] = {}
    if roles_csv is not None and roles_csv.exists():
        with roles_csv.open("r", encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                pid = (row.get("posting_id") or "").strip()
                role = (row.get("role") or "").strip()
                if pid and role:
                    roles[pid] = role

    records_by_stratum: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    seen_ids: set[str] = set()
    with postings_csv.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            pid = (row.get("posting_id") or "").strip()
            if not pid or pid in seen_ids:
                continue
            text = (row.get("description") or "").strip() or (row.get("job_text") or "").strip()
            if not text:
                continue
            seen_ids.add(pid)
            source = (row.get("source") or "unknown").strip() or "unknown"
            role = roles.get(pid, (row.get("role") or "unlabeled").strip() or "unlabeled")
            records_by_stratum[(role, source)].append({
                "posting_id": pid,
                "source": source,
                "role": role,
                "text": text,
            })

    total_available = sum(len(items) for items in records_by_stratum.values())
    if total_available == 0:
        return []

    target = min(sample_size, total_available)
    rng = random.Random(seed)
    selected: list[dict[str, str]] = []
    remaining_pool: list[dict[str, str]] = []

    for key in sorted(records_by_stratum):
        bucket = list(records_by_stratum[key])
        rng.shuffle(bucket)
        quota = max(1, round(target * len(bucket) / total_available))
        quota = min(quota, len(bucket))
        selected.extend(bucket[:quota])
        remaining_pool.extend(bucket[quota:])

    if len(selected) > target:
        rng.shuffle(selected)
        selected = selected[:target]
    elif len(selected) < target:
        rng.shuffle(remaining_pool)
        selected.extend(remaining_pool[: target - len(selected)])

    selected.sort(key=lambda item: item["posting_id"])
    drafts: list[AnnotatedSentence] = []
    for record in selected:
        for idx, (sent_text, _, _) in enumerate(split_sentences_with_offsets(record["text"])):
            sentence_id = f"{record['posting_id']}#s{idx}"
            if matcher is not None:
                drafts.append(
                    tag_sentence_with_dictionary(
                        record["posting_id"],
                        sentence_id,
                        sent_text,
                        matcher,
                        source=record["source"],
                        role=record["role"],
                        segment_vi_compounds=segment_vi_compounds,
                        annotation_status="silver_draft",
                    )
                )
            else:
                toks = tokenize_with_offsets(
                    sent_text,
                    segment_vi_compounds=segment_vi_compounds,
                )
                if not toks:
                    continue
                drafts.append(
                    AnnotatedSentence(
                        posting_id=record["posting_id"],
                        sentence_id=sentence_id,
                        text=sent_text,
                        tokens=tuple(tok.text for tok in toks),
                        offsets=tuple((tok.start, tok.end) for tok in toks),
                        tags=tuple([OUTSIDE] * len(toks)),
                        source=record["source"],
                        role=record["role"],
                        language=detect_language(sent_text),
                        annotation_status="unannotated",
                    )
                )
    return drafts
