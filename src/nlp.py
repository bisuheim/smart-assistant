from typing import List, Union
import re
import logging
logger = logging.getLogger(__name__)

# -*- coding: utf-8 -*-
"""
A clean minimal NLP engine for the project:
- Provides NLPEngine class
- Implements summarize_chunks(text, max_lines) -> bullet lines
No top-level returns. No brittle regex mass-edits.
"""

logger = logging.getLogger(__name__)


TextLike = Union[str, List[str], tuple]


class NLPEngine:
    def naive_summarize(self, text, max_lines: int = 6):
        # واجهة بديلة متوقعة في الاختبارات: نفس summarize_chunks
        return self.summarize_chunks(text, max_lines)

    def __init__(self, model_name: str = "tfidf"):
        # فقط رسالة معلوماتية خفيفة
        logger.info("NLP model: %s", model_name)
        self.model_name = model_name

    def summarize(self, text, max_lines=6):
        return self.summarize_chunks(text, max_lines)

    def summarize_chunks(self, text_or_url: TextLike, max_lines: int = 6) -> str:
        """
        Takes text (or list of lines) and returns up to max_lines bullet points.
        Language-agnostic (يدعم العربية والإنجليزية).
        """

        def _norm(x):
            if x is None:
                return ""
            return str(x).replace("\r", "\n")

        t = text_or_url
        if isinstance(t, (list, tuple)):
            t = "\n".join(str(s) for s in t)
        else:
            t = _norm(t)

        # قسّم إلى جُمل/أسطر
        parts = re.split(r"[\n\u2028\u2029]+|(?<=[\.!\?؟])\s+", t)
        raw_lines = [p.strip() for p in parts if p and p.strip()]

        # إزالة التكرارات مع الحفاظ على الترتيب
        seen = set()
        lines: List[str] = []
        for s in raw_lines:
            k = s.lower()
            if k not in seen:
                seen.add(k)
                lines.append(s)

        # اختـر حتى max_lines وأعدها كنقاط
        try:
            k = max(1, int(max_lines))
        except Exception:
            k = 6
        chosen = lines[:k] if lines else [t.strip()][:1]
        return "\n".join("- " + item for item in chosen)
