"""Read a schema.org JobPosting (JSON-LD) from a saved page, and turn HTML into text.

This is the first, site-independent layer of the parser (WP-3.1). Per-site rules
are added only for fields that the collected pages show to be missing here. So far
there is one: TopDev leaves the responsibilities and requirements out of its JSON-LD
description, so they are read from the page body (see `body_sections`).
"""

from __future__ import annotations

import html
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from html.parser import HTMLParser

_LD_SCRIPT = re.compile(
    r"<script\b[^>]*type\s*=\s*[\"']?application/ld\+json[\"']?[^>]*>(.*?)</script>",
    re.IGNORECASE | re.DOTALL,
)
_WRAPPERS = re.compile(r"^\s*(?:<!--|/\*\s*<!\[CDATA\[\s*\*/|//\s*<!\[CDATA\[)|"
                       r"(?:-->|/\*\s*\]\]>\s*\*/|//\s*\]\]>)\s*$")
_BODY = re.compile(r"<body\b", re.IGNORECASE)
_HTML_TITLE = re.compile(r"<title\b[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_SPACES = re.compile(r"[ \t\r\f\v]+")
MIN_DESCRIPTION_CHARS = 200


@dataclass
class Posting:
    has_jsonld: bool = False
    title: str = ""
    title_from: str = ""  # jsonld | html | ""
    description_text: str = ""
    date_posted: str = ""
    valid_through: str = ""
    company: str = ""  # used only to find duplicates, never analysed or published
    locations: list[str] = field(default_factory=list)
    employment_type: str = ""
    salary_min: float | None = None
    salary_max: float | None = None
    currency: str = ""
    salary_unit: str = ""
    skill_tags: list[str] = field(default_factory=list)


class _TextBuilder(HTMLParser):
    _BLOCK = frozenset((
        "p", "div", "br", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "table",
        "section", "article", "header", "footer", "blockquote", "pre", "dd", "dt", "dl", "hr",
    ))
    _SKIP = frozenset(("script", "style", "noscript", "template", "svg", "head"))

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skipping = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._SKIP:
            self._skipping += 1
        elif not self._skipping:
            if tag == "li":
                self.parts.append("\n- ")
            elif tag in self._BLOCK:
                self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP:
            self._skipping = max(0, self._skipping - 1)
        elif not self._skipping and tag in self._BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skipping:
            self.parts.append(data)


class _SectionBuilder(_TextBuilder):
    """Collects the text of every element whose class list contains `marker`.

    Each section is paired with the last text that came before it, its heading.
    """

    _VOID = frozenset(("br", "hr", "img", "input", "meta", "link", "source", "wbr"))

    def __init__(self, marker: str) -> None:
        super().__init__()
        self.marker = marker
        self.sections: list[tuple[str, str]] = []
        self._depth = 0
        self._heading = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._depth:
            if tag not in self._VOID:
                self._depth += 1
            super().handle_starttag(tag, attrs)
        elif self.marker in (dict(attrs).get("class") or "").split():
            self._depth = 1
            self.parts = []

    def handle_endtag(self, tag: str) -> None:
        if not self._depth:
            return
        super().handle_endtag(tag)
        if tag not in self._VOID:
            self._depth -= 1
        if not self._depth:
            self.sections.append((self._heading, _tidy("".join(self.parts))))
            self._heading = ""

    def handle_data(self, data: str) -> None:
        if self._depth:
            super().handle_data(data)
        elif data.strip() and not self._skipping:
            self._heading = " ".join(data.split())


def _tidy(raw: str) -> str:
    lines: list[str] = []
    bullet_pending = False
    for line in (_SPACES.sub(" ", piece).strip() for piece in raw.replace("\xa0", " ").split("\n")):
        if line == "-":  # "<li><p>text</p></li>" puts the bullet on its own line
            bullet_pending = True
        elif line:
            lines.append(f"- {line}" if bullet_pending else line)
            bullet_pending = False
    return "\n".join(lines)


def html_to_text(fragment: str) -> str:
    """Convert HTML to plain text: one block per line, list items kept as "- " bullets.

    Blank lines are dropped, so the result has exactly one non-empty block per line.
    """
    if "<" not in fragment and "&lt;" in fragment:
        fragment = html.unescape(fragment)  # HTML that was escaped once more
    builder = _TextBuilder()
    builder.feed(fragment)
    builder.close()
    return _tidy("".join(builder.parts))


BODY_SECTION_CLASS = "prose-ul"  # TopDev wraps each section of a posting in this class


def body_sections(page: str) -> list[tuple[str, str]]:
    """The (heading, text) sections that the page shows outside its JSON-LD data."""
    if BODY_SECTION_CLASS not in page:
        return []
    builder = _SectionBuilder(BODY_SECTION_CLASS)
    builder.feed(page)
    builder.close()
    return [(heading, text) for heading, text in builder.sections if text]


def _with_sections(description: str, sections: list[tuple[str, str]]) -> str:
    """Put each body section under its heading in the description, unless it is there already."""
    lines = description.split("\n") if description else []
    for heading, text in sections:
        first = text.split("\n", 1)[0].lstrip("- ")
        if any(line.lstrip("- ") == first for line in lines):
            continue
        added = text.split("\n")
        if heading and heading in lines:
            at = lines.index(heading) + 1
            lines[at:at] = added
        else:
            lines.extend(([heading] if heading else []) + added)
    return "\n".join(lines)


def _loads(raw: str) -> object:
    raw = _WRAPPERS.sub("", raw.strip()).strip()
    for candidate in (raw, html.unescape(raw)):
        try:
            # strict=False accepts raw line breaks inside strings, common in descriptions.
            return json.loads(candidate, strict=False)
        except ValueError:
            continue
    return None


def _nodes(node: object) -> Iterator[dict]:
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _nodes(value)
    elif isinstance(node, list):
        for item in node:
            yield from _nodes(item)


def find_job_posting_data(value: object) -> dict | None:
    """Find the first Schema.org JobPosting object in decoded JSON-LD data."""
    for node in _nodes(value):
        kind = node.get("@type")
        kinds = kind if isinstance(kind, list) else [kind]
        if any(str(item).lower() == "jobposting" for item in kinds):
            return node
    return None


def find_job_posting(page: str) -> dict | None:
    """Return the first JSON-LD object of type JobPosting in the page, if any."""
    for match in _LD_SCRIPT.finditer(page):
        node = find_job_posting_data(_loads(match.group(1)))
        if node is not None:
            return node
    return None


def _clean(value: object) -> str:
    return " ".join(html.unescape(str(value)).split()) if isinstance(value, str | int) else ""


def _as_list(value: object) -> list:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _positive(value: object) -> float | None:
    try:
        number = float(str(value).replace(",", ""))
    except ValueError:
        return None
    return number if number > 0 else None  # boards write 0 for "negotiable"


def _locations(node: dict) -> list[str]:
    found: list[str] = []
    for place in _as_list(node.get("jobLocation")):
        if isinstance(place, str):
            label = _clean(place)
        elif isinstance(place, dict):
            address = place.get("address")
            if isinstance(address, dict):
                parts = [_clean(address.get(key)) for key in ("addressLocality", "addressRegion")]
                label = ", ".join(dict.fromkeys(part for part in parts if part))
            else:
                label = _clean(address)
            label = label or _clean(place.get("name"))
        else:
            label = ""
        if label and label not in found:
            found.append(label)
    return found


def _salary(node: dict, posting: Posting) -> None:
    base = node.get("baseSalary")
    if not isinstance(base, dict):
        return
    posting.currency = _clean(base.get("currency"))
    value = base.get("value")
    single = None
    if isinstance(value, dict):
        posting.salary_min = _positive(value.get("minValue"))
        posting.salary_max = _positive(value.get("maxValue"))
        single = _positive(value.get("value"))
        posting.salary_unit = _clean(value.get("unitText"))
        posting.currency = posting.currency or _clean(value.get("currency"))
    else:
        single = _positive(value)
    if single and posting.salary_min is None and posting.salary_max is None:
        posting.salary_min = posting.salary_max = single


def _skill_tags(node: dict) -> list[str]:
    tags: list[str] = []
    for item in _as_list(node.get("skills")):
        if isinstance(item, dict):
            names = [_clean(item.get("name"))]
        else:
            names = [_clean(piece) for piece in re.split(r"[,;\n]", str(item))]
        tags.extend(name for name in names if name and name not in tags)
    return tags


def extract(page: str) -> Posting:
    """Read the fields of one saved posting page. Missing fields stay empty."""
    posting = Posting()
    node = find_job_posting(page)
    if node:
        posting.has_jsonld = True
        posting.title = _clean(node.get("title") or node.get("name"))
        posting.title_from = "jsonld" if posting.title else ""
        description = node.get("description")
        posting.description_text = _with_sections(
            html_to_text(description) if isinstance(description, str) else "", body_sections(page)
        )
        posting.date_posted = _clean(node.get("datePosted"))
        posting.valid_through = _clean(node.get("validThrough"))
        employer = node.get("hiringOrganization")
        posting.company = _clean(employer.get("name") if isinstance(employer, dict) else employer)
        posting.locations = _locations(node)
        posting.employment_type = ", ".join(_clean(v) for v in _as_list(node.get("employmentType")))
        _salary(node, posting)
        posting.skill_tags = _skill_tags(node)
    if not posting.title:
        match = _HTML_TITLE.search(page)
        if match:
            posting.title = " ".join(html.unescape(match.group(1)).split())
            posting.title_from = "html" if posting.title else ""
    return posting


def visible_chars(page: str) -> int:
    """Length of the text a reader sees. Tells whether the posting body is in the HTML."""
    body = _BODY.search(page)
    return len(html_to_text(page[body.start():] if body else page))
