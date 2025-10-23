# -*- coding: utf-8 -*-
from __future__ import annotations

import html
import os
import time
import urllib.parse as _url
from dataclasses import dataclass
from typing import List, Dict

import requests
from bs4 import BeautifulSoup
from loguru import logger

# محتوى الصفحة (استخلاص نص)
try:
    import trafilatura
except Exception:  # pragma: no cover
    trafilatura = None

try:
    from readability import Document as ReadabilityDocument
except Exception:  # pragma: no cover
    ReadabilityDocument = None

TRUSTED_YAML_PATH = os.path.join("data", "trusted.yaml")

DEFAULT_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/118.0 Safari/537.36"
)

_DDG_HTML = "https://duckduckgo.com/html/"


def _load_trusted_domains(path: str = TRUSTED_YAML_PATH) -> List[str]:
    if not os.path.exists(path):
        logger.debug(f"trusted list not found: {path}")
        return []
    try:
        import yaml

        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        lst = data.get("trusted_domains", []) or []
        return [d.strip().lower() for d in lst if isinstance(d, str) and d.strip()]
    except Exception as e:
        logger.warning(f"failed to read trusted.yaml: {e}")
        return []


_TRUSTED = _load_trusted_domains()


def _normalize_result_url(u: str) -> str:
    """يفك ترميزات DuckDuckGo مثل //duckduckgo.com/l/?uddg=..."""
    u = u.strip()
    if u.startswith("//"):
        u = "https:" + u
    try:
        parsed = _url.urlparse(u)
        if parsed.netloc.endswith("duckduckgo.com"):
            qs = _url.parse_qs(parsed.query)
            if "uddg" in qs and qs["uddg"]:
                return _url.unquote(qs["uddg"][0])
        return u
    except Exception:
        return u


def _domain_of(u: str) -> str:
    try:
        netloc = _url.urlparse(u).netloc.lower()
        # شيل www.
        if netloc.startswith("www."):
            netloc = netloc[4:]
        return netloc
    except Exception:
        return ""


def _is_trusted(u: str) -> bool:
    if not _TRUSTED:
        return False
    dom = _domain_of(u)
    return any(dom == d or dom.endswith("." + d) for d in _TRUSTED)


@dataclass
class WebResult:
    title: str
    url: str
    snippet: str


def ddg_search(
    query: str,
    top: int = 5,
    trusted_only: bool = False,
    minlen: int = 0,
    lang_hint: str = "ar-ar",
    sleep_sec: float = 0.0,
) -> List[Dict[str, str]]:
    """
    بحث عبر DuckDuckGo (واجهة HTML بسيطة).
    - يدعم Arabic hint (kl=ar-ar) ويضبط User-Agent.
    - يفلتر حسب الدومينات الموثوقة إذا طُلب.
    - يعمل fallback تلقائي: لو trusted_only ولم يجد شيء → يعيد بدون الفلتر.
    - يعيد قائمة dict: {title, url, snippet}
    """
    # normalize legacy args
    # TODO: استخدم minlen داخليًا إذا كان عندك منطق قص للنص
    session = requests.Session()
    session.headers.update({"User-Agent": DEFAULT_UA})

    def _fetch(q: str) -> List[WebResult]:
        params = {
            "q": q,
            "kl": lang_hint,  # تلميح لغة/منطقة
        }
        logger.debug(f"ddg_search: GET {_DDG_HTML}?q={_url.quote_plus(q)}")
        r = session.get(_DDG_HTML, params=params, timeout=20)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")

        items: List[WebResult] = []
        # نتائج DuckDuckGo HTML القديمة تستخدم .result__a و .result__snippet
        for res in soup.select(".result"):
            a = res.select_one(".result__a")
            if not a:
                continue
            href = a.get("href") or ""
            title = a.get_text(" ", strip=True)
            url = _normalize_result_url(href)

            snip_el = res.select_one(".result__snippet")
            snippet = snip_el.get_text(" ", strip=True) if snip_el else ""

            if not url or not title:
                continue
            if minlen and len(snippet) < int(minlen):
                # تجاهل الملخص القصير جدًا
                continue

            items.append(WebResult(title=title, url=url, snippet=snippet))
        return items

    # الخطوة 1: جلب نتائج أوّلية
    results = _fetch(query)

    # الخطوة 2: فلترة trusted إن لزم
    if trusted_only and _TRUSTED:
        filtered = [r for r in results if _is_trusted(r.url)]
        if not filtered:
            logger.debug("no trusted results; fallback to non-trusted search")
            # إعادة المحاولة بدون فلتر
            filtered = results
        results = filtered

    # تقليم العدد
    results = results[: max(1, int(top))]

    # تحويل إلى dicts نظيفة
    out = [{"title": r.title, "url": r.url, "snippet": r.snippet} for r in results]

    if sleep_sec > 0:
        time.sleep(sleep_sec)
    return out


def fetch_page_text(url: str, timeout: int = 25) -> str:
    """
    يحضّر نص الصفحة من الرابط:
    - يحاول trafilatura أولًا (أفضل جودة)
    - إن فشل، يستخدم readability-lxml
    - وإلا يرد النص الخام بعد تنظيف بسيط
    """
    session = requests.Session()
    session.headers.update({"User-Agent": DEFAULT_UA})

    resp = session.get(url, timeout=timeout)
    resp.raise_for_status()
    html_text = resp.text

    # 1) trafilatura
    if trafilatura is not None:
        try:
            extracted = trafilatura.extract(
                html_text, include_comments=False, include_tables=False
            )
            if extracted and len(extracted.strip()) > 0:
                return extracted.strip()
        except Exception as e:
            logger.debug(f"trafilatura failed: {e}")

    # 2) readability
    if ReadabilityDocument is not None:
        try:
            doc = ReadabilityDocument(html_text)
            summary_html = doc.summary(html_partial=True)
            summary_text = BeautifulSoup(summary_html, "html.parser").get_text(
                " ", strip=True
            )
            if summary_text and len(summary_text.strip()) > 0:
                return summary_text.strip()
        except Exception as e:
            logger.debug(f"readability failed: {e}")

    # 3) fallback: نص خام من <body>
    try:
        soup = BeautifulSoup(html_text, "html.parser")
        body_text = soup.get_text(" ", strip=True)
        return body_text
    except Exception:
        return html.unescape(html_text or "")


# واجهة بسيطة للتخزين المؤقت (اختياري مستقبلا)
def build_cache():
    """مهو ضروري حاليًا؛ أبقيناه للتوافق إذا كانت هناك استدعاءات قديمة."""
    return None

def fetch_page_text(url, **kwargs):
    """Fetch a web page as text. Accepts **kwargs for legacy args (minlen/min_length)."""
    import requests
    kwargs = kwargs or {}
    # تطبيع الوسائط القديمة
    minlen = kwargs.get('minlen', kwargs.get('min_length', 0)) or 0

    session = requests.Session()
    resp = session.get(url, timeout=20)
    resp.raise_for_status()
    text = resp.text or ""
    if minlen and len(text) < int(minlen):
        # مكان لإضافة منطق إضافي إن رغبت
        pass
    return text
