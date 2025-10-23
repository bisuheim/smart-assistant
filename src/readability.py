# -*- coding: utf-8 -*-
# readability.py — robust article text extraction with graceful fallbacks

from typing import Optional
import re


def extract_readable(
    html: str, url: Optional[str] = None, fallback_bs: bool = True
) -> str:
    """
    Try to extract main article text with trafilatura, then readability-lxml,
    and finally a BeautifulSoup fallback. Returns plain text.
    """
    # 1) trafilatura (أفضل خيار إذا متوفر)
    try:
        import trafilatura  # pip install trafilatura

        txt = trafilatura.extract(
            html,
            url=url,
            include_comments=False,
            include_links=False,
            no_fallback=False,
        )
        if txt and txt.strip():
            return _normalize(txt)
    except Exception:
        pass

    # 2) readability-lxml
    try:
        from readability import Document  # pip install readability-lxml

        doc = Document(html)
        summary_html = doc.summary()
        title = doc.short_title() or ""
        body_txt = _bs_text(summary_html)
        txt = (
            (title.strip() + "\n\n" + body_txt.strip()).strip()
            if title
            else body_txt.strip()
        )
        if txt:
            return _normalize(txt)
    except Exception:
        pass

    # 3) BeautifulSoup fallback
    if fallback_bs:
        return _bs_text(html)

    return ""


def _bs_text(html: str) -> str:
    """Extract text via BeautifulSoup with some tag cleanup."""
    try:
        from bs4 import BeautifulSoup
    except Exception:
        return _strip_tags(html)

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(
        ["script", "style", "noscript", "header", "footer", "nav", "form", "aside"]
    ):
        tag.extract()

    # شيل العناصر اللي شكلها روابط شائعة أو قوائم
    for sel in [".breadcrumbs", ".sidebar", ".share", ".tags", ".related", ".comments"]:
        for el in soup.select(sel):
            el.extract()

    txt = soup.get_text("\n")
    txt = re.sub(r"\n\s*\n+", "\n\n", txt)
    return _normalize(txt)


def _strip_tags(s: str) -> str:
    s = re.sub(r"<.*?>", "", s)
    return _normalize(s)


def _normalize(s: str) -> str:
    s = s.replace("\r", "")
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()
