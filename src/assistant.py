# -*- coding: utf-8 -*-
"""
وحدة المساعد المحلي الذكي - النسخة النظيفة الكاملة
"""

from loguru import logger
from typing import Dict, Tuple
from .memory import MemoryStore
from .nlp import NLPEngine
from .web import ddg_search, fetch_page_text


def _parse_top(query: str, default_top: int = 5) -> Tuple[str, int]:
    """
    يستخرج معامل top=N من نص السؤال إن وجد.
    مثال: 'ابحث عن الذكاء الاصطناعي top=3'
    """
    parts = query.split()
    top = default_top
    keep = []
    for p in parts:
        if p.lower().startswith("top="):
            try:
                top = max(1, min(10, int(p.split("=", 1)[1])))
            except Exception:
                pass
        else:
            keep.append(p)
    return " ".join(keep).strip(), top


class LocalAssistant:
    """المساعد الذكي المحلي — يتعامل مع البحث، التلخيص، والدردشة"""

    def __init__(self, cfg: Dict):
        self.cfg = cfg
        db_path = cfg.get("db_path", "./data/memory.sqlite")
        model_name = cfg.get(
            "embedding_model", "sentence-transformers/all-MiniLM-L6-v2"
        )

        logger.info("Initializing MemoryStore at {}", db_path)
        self.mem = MemoryStore(db_path)

        logger.info("Initializing NLPEngine with model {}", model_name)
        self.nlp = NLPEngine(model_name)

    # --------------------------------------------------------
    # التعرف على النية (Intent Detection)
    # --------------------------------------------------------
    def detect_intent(self, text: str) -> str:
        t = text.lower()
        if any(k in t for k in ["ابحث", "بحث", "search", "latest", "آخر تطورات"]):
            return "search"
        if any(k in t for k in ["لخص", "ملخص", "summarize"]):
            return "summarize"
        return "chat"

    # --------------------------------------------------------
    # التعامل مع المدخلات
    # --------------------------------------------------------
    def handle(self, text: str) -> str:
        self.mem.set("last_input", text)
        intent = self.detect_intent(text)

        if intent == "search":
            return self._do_search(text)
        if intent == "summarize":
            return self._summarize(text)

        return f"💬 (محاكاة) فهمت: {text[:200]}"

    # --------------------------------------------------------
    # التلخيص
    # --------------------------------------------------------
    def _summarize(self, text: str) -> str:
        return self.nlp.naive_summarize(text, max_lines=6)

    # --------------------------------------------------------
    # البحث الذكي الموجّه بالسؤال
    # --------------------------------------------------------
    def _do_search(self, query: str) -> str:
        cleaned, top_n = _parse_top(query, default_top=5)
        results = ddg_search(cleaned, top_n=top_n)

        if not results:
            return "لم أعثر على نتائج مناسبة الآن. جرّب صياغة أدق."

        lines = [f"نتائج البحث (top={top_n}):"]
        pages = []

        for i, (title, url, snip) in enumerate(results, 1):
            lines.append(f"{i}. {title} — {url}")
            txt = fetch_page_text(url)
            if txt:
                pages.append(txt)

        if not pages and all(not s for _, _, s in results):
            return "\n".join(lines) + "\n\nلم أجد محتوى نصي مناسب للتلخيص."

        summary = self.nlp.query_summarize(
            cleaned, pages if pages else [snip for _, _, snip in results], top_k=6
        )

        return "\n".join(lines) + "\n\nملخص موجّه بالسؤال:\n" + summary + "\n"
