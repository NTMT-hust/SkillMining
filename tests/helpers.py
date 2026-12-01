"""Synthetic saved pages for tests.

Every page here is written by hand to follow the structure of a saved page. None
of it is copied from a real job board, so fixtures can live in the public repo.
"""

from __future__ import annotations

import json

FILLER = "<p>" + "Filler text to make the file big enough. " * 300 + "</p>"
SAVED = "Wed Nov 18 2026 20:15:02 GMT+0700 (Indochina Time)"


def job_posting(**overrides: object) -> dict:
    node: dict = {
        "@context": "https://schema.org",
        "@type": "JobPosting",
        "title": "Business Analyst",
        "description": (
            "<p>Job description</p><ul><li>Analyse business requirements</li>"
            "<li><p>Write BRD and SRS documents</p></li></ul>"
            "<p>" + "More requirements. " * 20 + "</p>"
        ),
        "datePosted": "2026-11-10",
        "validThrough": "2026-12-10",
        "hiringOrganization": {"@type": "Organization", "name": "Example Company"},
        "jobLocation": {
            "@type": "Place",
            "address": {
                "@type": "PostalAddress",
                "addressLocality": "Hà Nội",
                "addressRegion": "Hà Nội",
                "addressCountry": "VN",
            },
        },
        "baseSalary": {
            "@type": "MonetaryAmount",
            "currency": "VND",
            "value": {
                "@type": "QuantitativeValue",
                "minValue": 20000000,
                "maxValue": 35000000,
                "unitText": "MONTH",
            },
        },
        "skills": "SQL, UML, Jira",
    }
    node.update(overrides)
    return node


def _document(prefix: str, title: str, jsonld: object, body: str, head: str = "") -> str:
    script = ""
    if jsonld is not None:
        payload = json.dumps(jsonld, ensure_ascii=False)
        script = f'<script type="application/ld+json">{payload}</script>'
    return (
        f'{prefix}<head><meta charset="utf-8"><title>{title}</title>{head}{script}</head>'
        f"<body><h1>{title}</h1>{body}</body></html>"
    )


def singlefile_page(
    url: str,
    *,
    title: str = "Business Analyst | Example",
    saved: str = SAVED,
    jsonld: object = None,
    body: str = FILLER,
) -> str:
    """A page as the SingleFile extension writes it: provenance comment inside <html>."""
    prefix = (
        '<!DOCTYPE html> <html lang="vi"><!--\n Page saved with SingleFile \n'
        f" url: {url} \n saved date: {saved}\n-->"
    )
    return _document(prefix, title, jsonld, body)


def browser_page(url: str, *, title: str = "Business Analyst | Example", body: str = FILLER) -> str:
    """A page as Chromium "Save page as" writes it: comment after the doctype."""
    prefix = f'<!DOCTYPE html>\n<!-- saved from url=({len(url):04d}){url} -->\n<html lang="vi">'
    return _document(prefix, title, None, body)


def plain_page(*, title: str = "Page", head: str = "", body: str = FILLER,
               jsonld: object = None) -> str:
    """A page with no provenance comment at all, as a server sends it."""
    return _document('<!DOCTYPE html><html lang="vi">', title, jsonld, body, head)
