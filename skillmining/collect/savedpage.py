"""Read provenance from a saved HTML page: original URL, save time and save method."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

# SingleFile writes this comment as the first child of <html>.
_SINGLEFILE = re.compile(r"<!--\s*Page saved with SingleFile(?P<body>.*?)-->", re.DOTALL)
_SF_URL = re.compile(r"^\s*url:\s*(\S+)", re.MULTILINE)
_SF_DATE = re.compile(r"^\s*saved date:\s*(.+?)\s*$", re.MULTILINE)
# Chromium "Save page as" writes: <!-- saved from url=(0042)https://... -->
_BROWSER = re.compile(r"<!--\s*saved from url=\(\d+\)(\S+?)\s*-->")
_TAG = re.compile(r"<(link|meta)\b[^>]*>", re.IGNORECASE)
_ATTR = re.compile(r"""([a-zA-Z_:][-\w:.]*)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+))""")
_TITLE = re.compile(r"<title\b[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
# JavaScript Date.toString(): "Wed Nov 18 2026 20:15:02 GMT+0700 (Indochina Time)"
_JS_DATE = re.compile(
    r"[A-Za-z]{3} ([A-Za-z]{3}) (\d{1,2}) (\d{4}) (\d{2}):(\d{2}):(\d{2}) GMT([+-])(\d{2})(\d{2})"
)
_MONTHS = {
    name: number
    for number, name in enumerate(
        ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"), 1
    )
}
# Titles of pages served instead of the posting when the site blocks a visitor.
_BLOCK_TITLES = (
    "just a moment",
    "attention required",
    "access denied",
    "403 forbidden",
    "error 1020",
    "too many requests",
    "are you a robot",
    "temporarily blocked",
    "access blocked",
    "bị tạm chặn",  # "Truy cập bị tạm chặn / Access temporarily blocked"
    "bị chặn",
)
# Words a page shows, under any title, when it asks the visitor to prove they are human.
_ROBOT_CHECKS = (
    "không phải robot",  # "Xác nhận bạn không phải robot"
    "not a robot",
)
_HEADER_CHARS = 20_000


@dataclass(frozen=True)
class SavedPage:
    url: str | None
    url_from: str  # singlefile | browser | canonical | og | ""
    method: str  # manual-singlefile | manual-browser | unknown
    saved_at: str | None  # ISO 8601 with offset, only when the file states it
    title: str
    blocked: bool


def parse_js_date(text: str) -> str | None:
    """Convert a JavaScript date string to ISO 8601. Month names are always English."""
    match = _JS_DATE.search(text)
    if not match:
        return None
    month, day, year, hour, minute, second, sign, off_h, off_m = match.groups()
    if month not in _MONTHS:
        return None
    offset = timedelta(hours=int(off_h), minutes=int(off_m))
    if sign == "-":
        offset = -offset
    try:
        moment = datetime(
            int(year), _MONTHS[month], int(day), int(hour), int(minute), int(second),
            tzinfo=timezone(offset),
        )
    except ValueError:
        return None
    return moment.isoformat()


def _attrs(tag: str) -> dict[str, str]:
    return {
        name.lower(): html.unescape(double or single or bare)
        for name, double, single, bare in _ATTR.findall(tag)
    }


def _declared_url(text: str) -> tuple[str | None, str]:
    """Fallback for pages saved without a header comment: canonical link, then og:url."""
    og_url = None
    for match in _TAG.finditer(text):
        attrs = _attrs(match.group(0))
        if match.group(1).lower() == "link":
            if "canonical" in attrs.get("rel", "").lower().split() and attrs.get("href"):
                return attrs["href"], "canonical"
        elif attrs.get("property", attrs.get("name", "")).lower() == "og:url":
            og_url = og_url or attrs.get("content")
    return (og_url, "og") if og_url else (None, "")


def inspect(text: str) -> SavedPage:
    """Describe one saved page. Never raises on odd input."""
    header = text[:_HEADER_CHARS]
    url: str | None = None
    url_from = ""
    method = "unknown"
    saved_at = None

    singlefile = _SINGLEFILE.search(header)
    if singlefile:
        method = "manual-singlefile"
        found_url = _SF_URL.search(singlefile.group("body"))
        found_date = _SF_DATE.search(singlefile.group("body"))
        if found_url:
            url, url_from = found_url.group(1), "singlefile"
        if found_date:
            saved_at = parse_js_date(found_date.group(1))
    if url is None:
        browser = _BROWSER.search(header)
        if browser:
            url, url_from, method = browser.group(1), "browser", "manual-browser"
    if url is None:
        url, url_from = _declared_url(text)

    title_match = _TITLE.search(text)
    title = " ".join(html.unescape(title_match.group(1)).split()) if title_match else ""
    blocked = any(marker in title.lower() for marker in _BLOCK_TITLES)
    if not blocked:
        lowered = text.lower()
        blocked = any(marker in lowered for marker in _ROBOT_CHECKS)
    return SavedPage(url, url_from, method, saved_at, title, blocked)
