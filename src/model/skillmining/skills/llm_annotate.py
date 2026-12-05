"""Create LLM-assisted BIO drafts from a postings CSV.

The LLM's only job is to identify skill spans. This module owns CSV I/O,
sentence splitting, span validation, tokenization, BIO conversion, and outputs.
It uses an OpenAI-compatible chat-completions endpoint (including local
Ollama-compatible servers) and only the Python standard library.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .bio import (
    AnnotatedSentence,
    detect_language,
    spans_to_bio,
    split_sentences_with_offsets,
    tokenize_with_offsets,
    write_bio_jsonl,
)

SYSTEM_PROMPT = """You identify explicit skill mentions in job-posting text.
A skill is a named technical tool, programming language, platform, methodology,
business-analysis technique, or clearly stated professional skill. Return only
JSON: {\"spans\":[{\"text\":\"exact substring\",\"start\":0,\"end\":6}]}.
Offsets are zero-based Python character offsets into the exact supplied text;
start is inclusive and end is exclusive. Copy text exactly. Do not classify job
duties, employers, locations, or generic requirements as skills. Do not rewrite
or normalize text. Return {\"spans\":[]} when there are no skill mentions."""


def _response_json(content: str) -> dict[str, Any]:
    """Parse a model's JSON object, tolerating a surrounding markdown fence."""
    value = content.strip()
    if value.startswith("```"):
        value = re.sub(r"^```(?:json)?\s*|\s*```$", "", value, flags=re.IGNORECASE)
    decoded = json.loads(value)
    if not isinstance(decoded, dict) or not isinstance(decoded.get("spans"), list):
        raise ValueError("Model response must be a JSON object with a spans array.")
    return decoded


class ChatCompletionsLabeler:
    """Ask a supported provider API for skill-span decisions only."""

    def __init__(
        self,
        *,
        provider: str,
        endpoint: str,
        model: str,
        api_key: str = "",
        timeout: int = 120,
        retries: int = 2,
    ) -> None:
        self.provider = provider
        self.endpoint = endpoint
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.retries = retries

    def decide(self, text: str) -> list[tuple[int, int]]:
        payload, headers = self._request_payload(text)
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    body = json.loads(response.read().decode("utf-8"))
                content = self._response_text(body)
                result = _response_json(content)
                spans: list[tuple[int, int]] = []
                for item in result["spans"]:
                    if not isinstance(item, dict):
                        continue
                    start, end = int(item["start"]), int(item["end"])
                    claimed_text = str(item.get("text", ""))
                    if 0 <= start < end <= len(text) and text[start:end] == claimed_text:
                        spans.append((start, end))
                return _non_overlapping(spans)
            except (urllib.error.URLError, TimeoutError, KeyError, IndexError, TypeError,
                    ValueError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt < self.retries:
                    time.sleep(min(2**attempt, 8))
        raise RuntimeError(f"Label request failed after retries: {last_error}") from last_error

    def _request_payload(self, text: str) -> tuple[dict[str, Any], dict[str, str]]:
        headers = {"Content-Type": "application/json"}
        if self.provider == "openai":
            headers["Authorization"] = f"Bearer {self.api_key}"
            return ({
                "model": self.model,
                "temperature": 0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": text},
                ],
            }, headers)
        if self.provider == "antigravity":
            headers["x-goog-api-key"] = self.api_key
            return ({
                "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                "contents": [{"role": "user", "parts": [{"text": text}]}],
                "generationConfig": {
                    "temperature": 0,
                    "responseMimeType": "application/json",
                },
            }, headers)
        if self.provider == "claude-code":
            headers["x-api-key"] = self.api_key
            headers["anthropic-version"] = "2023-06-01"
            return ({
                "model": self.model,
                "max_tokens": 2048,
                "system": SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": text}],
            }, headers)
        raise ValueError(f"Unsupported provider {self.provider!r}.")

    def _response_text(self, body: dict[str, Any]) -> str:
        if self.provider == "openai":
            return str(body["choices"][0]["message"]["content"])
        if self.provider == "antigravity":
            parts = body["candidates"][0]["content"]["parts"]
            return "".join(str(part.get("text", "")) for part in parts)
        if self.provider == "claude-code":
            return "".join(
                str(block.get("text", ""))
                for block in body["content"]
                if block.get("type") == "text"
            )
        raise ValueError(f"Unsupported provider {self.provider!r}.")


def _non_overlapping(spans: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sort candidate spans and deterministically discard overlapping spans."""
    result: list[tuple[int, int]] = []
    for start, end in sorted(set(spans), key=lambda span: (span[0], -(span[1] - span[0]))):
        if result and start < result[-1][1]:
            continue
        result.append((start, end))
    return result


def _load_roles(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"posting_id", "role"}.issubset(reader.fieldnames):
            raise ValueError("Roles CSV must have posting_id and role columns.")
        return {
            (row.get("posting_id") or "").strip(): (row.get("role") or "unlabeled").strip()
            for row in reader
            if (row.get("posting_id") or "").strip()
        }


def annotate_csv(
    postings_csv: Path,
    output_dir: Path,
    labeler: ChatCompletionsLabeler,
    *,
    roles_csv: Path | None = None,
    max_postings: int | None = None,
    start_row: int = 0,
    checkpoint_every: int = 25,
    segment_vi_compounds: bool = True,
) -> tuple[int, int, int]:
    """Read postings, label spans, and write silver BIO JSONL plus metadata audit."""
    output_dir.mkdir(parents=True, exist_ok=True)
    roles = _load_roles(roles_csv)
    output_path = output_dir / "llm_annotations.jsonl"
    audit_path = output_dir / "llm_annotation_audit.jsonl"
    mode = "a" if start_row else "w"
    processed = sentences_written = failed = 0

    with postings_csv.open("r", encoding="utf-8-sig", newline="") as source, \
            output_path.open(mode, encoding="utf-8", newline="\n") as out, \
            audit_path.open(mode, encoding="utf-8", newline="\n") as audit:
        reader = csv.DictReader(source)
        if not reader.fieldnames or "posting_id" not in reader.fieldnames:
            raise ValueError("Postings CSV must contain posting_id.")
        if "description" not in reader.fieldnames and "job_text" not in reader.fieldnames:
            raise ValueError("Postings CSV must contain description or job_text.")

        seen: set[str] = set()
        for row_number, row in enumerate(reader):
            if row_number < start_row:
                continue
            posting_id = (row.get("posting_id") or "").strip()
            if not posting_id:
                continue
            if posting_id in seen:
                raise ValueError(f"Duplicate posting_id {posting_id!r} in input.")
            seen.add(posting_id)
            text = (row.get("description") or "").strip() or (row.get("job_text") or "").strip()
            if not text:
                continue
            processed += 1
            status = "ok"
            error = ""
            try:
                skill_spans = labeler.decide(text)
                sentence_records: list[AnnotatedSentence] = []
                sentence_ranges = split_sentences_with_offsets(text)
                for sentence_index, (sentence, base, limit) in enumerate(sentence_ranges):
                    local_spans = [
                        (start - base, end - base)
                        for start, end in skill_spans
                        if base <= start and end <= limit
                    ]
                    tokens = tokenize_with_offsets(
                        sentence, segment_vi_compounds=segment_vi_compounds
                    )
                    sentence_records.append(AnnotatedSentence(
                        posting_id=posting_id,
                        sentence_id=f"{posting_id}#s{sentence_index}",
                        source=(row.get("source") or "unknown").strip(),
                        role=roles.get(posting_id, "unlabeled"),
                        language=detect_language(sentence),
                        annotation_status="silver_llm",
                        text=sentence,
                        tokens=tuple(token.text for token in tokens),
                        offsets=tuple((token.start, token.end) for token in tokens),
                        tags=tuple(spans_to_bio(tokens, local_spans)),
                    ))
                for record in sentence_records:
                    out.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
                sentences_written += len(sentence_records)
            except Exception as exc:  # Keep corpus processing moving; capture error for review.
                status, error = "error", f"{type(exc).__name__}: {exc}"
                failed += 1
            audit.write(json.dumps({
                "posting_id": posting_id,
                "input_row": row_number,
                "status": status,
                "sentence_count": len(sentence_ranges) if status == "ok" else 0,
                "skill_span_count": len(skill_spans) if status == "ok" else 0,
                "error": error,
            }, ensure_ascii=False) + "\n")
            if processed % checkpoint_every == 0:
                out.flush()
                audit.flush()
                print(f"Processed {processed:,} postings; {failed:,} errors.", file=sys.stderr)
            if max_postings is not None and processed >= max_postings:
                break
    return processed, sentences_written, failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--provider",
        choices=("openai", "antigravity", "claude-code"),
        default="openai",
        help="API provider / local key file to use",
    )
    parser.add_argument("--postings", type=Path, required=True)
    parser.add_argument("--roles", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--endpoint",
        help="optional endpoint override for the selected provider",
    )
    parser.add_argument("--model", help="optional model override for the selected provider")
    parser.add_argument("--api-key-env", help="override the provider's API-key environment variable")
    parser.add_argument(
        "--api-key-file",
        type=Path,
        help="override the selected provider's local key file",
    )
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--max-postings", type=int, help="limit for a pilot run")
    parser.add_argument("--start-row", type=int, default=0, help="resume at this zero-based CSV row")
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--no-vi-compounds", action="store_true")
    args = parser.parse_args()

    if args.checkpoint_every < 1 or args.start_row < 0:
        parser.error("--checkpoint-every must be positive and --start-row cannot be negative.")
    if args.max_postings is not None and args.max_postings < 1:
        parser.error("--max-postings must be positive.")
    provider_config = {
        "openai": (
            "OPENAI_API_KEY", Path("data/private/openai_api_key.txt"),
            "https://api.openai.com/v1/chat/completions", "gpt-4.1-mini",
        ),
        "antigravity": (
            "GEMINI_API_KEY", Path("data/private/antigravity_api_key.txt"),
            "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            "gemini-3.5-flash-lite",
        ),
        "claude-code": (
            "ANTHROPIC_API_KEY", Path("data/private/claude_code_api_key.txt"),
            "https://api.anthropic.com/v1/messages", "claude-haiku-5-5",
        ),
    }
    default_env, default_key_file, default_endpoint, default_model = provider_config[args.provider]
    key_env = args.api_key_env or default_env
    key_file = args.api_key_file or default_key_file
    api_key = (os.getenv(key_env, "") or os.getenv("SKILLMINING_LLM_API_KEY", "")).strip()
    if not api_key and key_file.is_file():
        api_key = key_file.read_text(encoding="utf-8").strip()
    if not api_key:
        parser.error(
            f"Set {key_env} (or SKILLMINING_LLM_API_KEY) or put the API key in {key_file}; "
            "the key is never printed or included in output files."
        )
    labeler = ChatCompletionsLabeler(
        provider=args.provider,
        endpoint=args.endpoint or os.getenv("SKILLMINING_LLM_ENDPOINT", default_endpoint).format(
            model=args.model or os.getenv("SKILLMINING_LLM_MODEL", default_model)
        ),
        model=args.model or os.getenv("SKILLMINING_LLM_MODEL", default_model),
        api_key=api_key,
        timeout=args.timeout,
        retries=args.retries,
    )
    counts = annotate_csv(
        args.postings,
        args.output_dir,
        labeler,
        roles_csv=args.roles,
        max_postings=args.max_postings,
        start_row=args.start_row,
        checkpoint_every=args.checkpoint_every,
        segment_vi_compounds=not args.no_vi_compounds,
    )
    print(
        f"LLM annotation finished: {counts[0]:,} postings, "
        f"{counts[1]:,} sentences, {counts[2]:,} failed postings."
    )


if __name__ == "__main__":
    main()
