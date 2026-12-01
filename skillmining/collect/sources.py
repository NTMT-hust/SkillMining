"""Job boards: their domains and how to read a posting ID from a posting URL."""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlsplit


@dataclass(frozen=True)
class Source:
    name: str
    domains: tuple[str, ...]
    # Matched against the URL path. The named group "id" is the posting ID.
    job_paths: tuple[re.Pattern[str], ...]
    # True when the pattern was checked against real listing pages (15/11/2026).
    verified: bool


def _p(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)


SOURCES: dict[str, Source] = {
    source.name: source
    for source in (
        # https://topdev.vn/detail-jobs/<slug>-2141050
        Source(
            "topdev",
            ("topdev.vn",),
            (_p(r"^/(?:detail-jobs|viec-lam)/[^/]*-(?P<id>\d{5,})/?$"),),
            verified=True,
        ),
        # https://www.vietnamworks.com/<slug>-2123957-jv
        Source(
            "vietnamworks",
            ("vietnamworks.com",),
            (_p(r"^/(?:[a-z]{2}/)?[^/]*-(?P<id>\d{5,})-jv/?$"),),
            verified=True,
        ),
        # https://itviec.com/it-jobs/<slug>-4637 (the whole slug is the ID)
        Source(
            "itviec",
            ("itviec.com",),
            (_p(r"^/(?:it-jobs|viec-lam-it)/(?P<id>[^/]+-\d{4})/?$"),),
            verified=True,
        ),
        # https://careerviet.vn/vi/tim-viec-lam/<slug>.35C8909D.html
        Source(
            "careerviet",
            ("careerviet.vn",),
            (_p(r"^/(?:vi|en)/(?:tim-viec-lam|search-job)/[^/]*\.(?P<id>[0-9a-f]{6,10})\.html$"),),
            verified=True,
        ),
        # Not checked yet: TopCV answers non-browser clients with 403.
        Source(
            "topcv",
            ("topcv.vn",),
            (
                _p(r"^/viec-lam/[^/]+/(?P<id>\d+)\.html$"),
                _p(r"^/brand/[^/]+/tuyen-dung/[^/]*-j(?P<id>\d+)\.html$"),
            ),
            verified=False,
        ),
    )
}


def clean_url(url: str) -> str:
    """Drop the query string and fragment, which only carry tracking parameters."""
    parts = urlsplit(url.strip())
    host = (parts.hostname or "").lower()
    return f"{(parts.scheme or 'https').lower()}://{host}{parts.path}"


def source_of(url: str) -> str | None:
    """Return the source name for a URL, or None when the host is not a known board."""
    host = (urlsplit(url.strip()).hostname or "").lower()
    for source in SOURCES.values():
        if any(host == domain or host.endswith("." + domain) for domain in source.domains):
            return source.name
    return None


def job_id(source: str, url: str) -> str | None:
    """Return the posting ID, or None when the URL is not a posting detail page."""
    path = urlsplit(url.strip()).path
    for pattern in SOURCES[source].job_paths:
        match = pattern.match(path)
        if match:
            found = match.group("id")
            return found.upper() if source == "careerviet" else found.lower()
    return None
