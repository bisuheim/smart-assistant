#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
المرحلة الثانية: وكيل محلي خفيف مع بحث ويب + تلخيص
- ملف واحد فقط
- يعتمد على DuckDuckGo HTML (بدون مفاتيح)
- يجلب أعلى النتائج، يسحب النص، يوجز
"""

import sys
import time
import requests
from bs4 import BeautifulSoup

UA = "smart-assistant-local/0.2"


def understand_command(text: str) -> str:
    t = text.lower()
    if any(k in t for k in ["ابحث", "بحث", "search", "آخر تطورات", "latest"]):
        return "search"
    if any(k in t for k in ["لخص", "ملخص", "summarize"]):
        return "summarize"
    return "chat"


def ddg_search(query: str, top_n: int = 5):
    """بحث سريع عبر DuckDuckGo HTML (بدون API).
    يرجع: قائمة (title, url, snippet)
    """
    url = "https://html.duckduckgo.com/html/"
    headers = {"User-Agent": UA}
    try:
        r = requests.post(url, data={"q": query}, headers=headers, timeout=12)
        r.raise_for_status()
    except Exception as e:
        return []

    soup = BeautifulSoup(r.text, "html.parser")
    results = []
    for a in soup.select(".result__a")[:top_n]:
        title = a.get_text(strip=True)
        href = a.get("href")
        par = a.find_parent(class_="result")
        snippet = ""
        if par:
            sn = par.select_one(".result__snippet")
            if sn:
                snippet = sn.get_text(" ", strip=True)
        results.append((title, href, snippet))
    return results


def fetch_page_text(url: str, timeout: int = 12) -> str:
    """جلب نص الصفحة وتنظيفه بسرعة (p, h1, h2, li)."""
    if not url or not url.startswith("http"):
        return ""
    headers = {"User-Agent": UA}
    try:
        r = requests.get(url, headers=headers, timeout=timeout)
        r.raise_for_status()
    except Exception:
        return ""

    soup = BeautifulSoup(r.text, "html.parser")
    for s in soup(["script", "style", "noscript"]):
        s.decompose()
    parts = []
    for tag in soup.select("h1, h2, h3, p, li"):
        txt = tag.get_text(" ", strip=True)
        if txt and len(txt) > 40:
            parts.append(txt)
    text = "\n".join(parts)
    # قص حجم النص للمحافظة على الخفة
    if len(text) > 20000:
        text = text[:20000]
    return text


def naive_summarize(text: str, max_lines: int = 8) -> str:
    """تلخيص بدائي: نأخذ أهم الجمل طولا وتنوعا كمسودة سريعة."""
    if not text:
        return "لم اجد نصا كافيا للتلخيص."
    # تقسيم بدائي إلى جمل
    raw = text.replace("\r", " ").replace("\n", " ")
    sentences = [s.strip() for s in raw.split(".") if len(s.strip()) > 20]
    if not sentences:
        return text[:500] + ("..." if len(text) > 500 else "")
    # فرز بسيط حسب الطول مع تنويع
    sentences = sorted(sentences, key=len, reverse=True)
    chosen, used = [], set()
    for s in sentences:
        # تجنب تكرار شديد
        key = s[:40]
        if key in used:
            continue
        chosen.append(s)
        used.add(key)
        if len(chosen) >= max_lines:
            break
    return "• " + "\n• ".join(chosen)


def do_search_flow(query: str, top_n: int = 5) -> str:
    results = ddg_search(query, top_n=top_n)
    if not results:
        return "لم اعثر على نتائج مناسبة الآن. حاول صياغة اكثر دقة."

    pages_text = []
    lines = ["نتائج البحث (مختصرة):"]
    for i, (title, url, snippet) in enumerate(results, 1):
        lines.append(f"{i}. {title} — {url}")
        # جلب نص الصفحة لكل نتيجة (خفيف وبمهلة)
        txt = fetch_page_text(url)
        if txt:
            pages_text.append(txt)
        time.sleep(0.6)  # تهدئة بسيطة حتى لا نثقل على الجهة

    corpus = (
        "\n\n".join(pages_text)
        if pages_text
        else "\n".join(snippet for _, _, snippet in results)
    )
    summary = naive_summarize(corpus, max_lines=8)
    return "\n".join(lines) + "\n\nملخص سريع:\n" + summary


def execute(command_type: str, text: str) -> str:
    if command_type == "search":
        return do_search_flow(text, top_n=5)
    elif command_type == "summarize":
        return naive_summarize(text, max_lines=6)
    else:
        return f"رد محاكاة: {text[:200]}"


def main():
    if len(sys.argv) < 2:
        print("اكتب سؤالك بعد اسم الملف، مثال:")
        print("python assistant_v2.py 'ابحث عن آخر تطورات الذكاء الاصطناعي'")
        sys.exit(0)

    query = " ".join(sys.argv[1:])
    intent = understand_command(query)
    out = execute(intent, query)
    print("\n" + out + "\n")


if __name__ == "__main__":
    main()
