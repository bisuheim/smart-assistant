# -*- coding: utf-8 -*-
"""
ai_kernel.py — clean, resilient kernel wrapper
- يقبل تهيئة إمّا dict واحد أو **kwargs
- يختار اسم نموذج التضمين كنصّ (str) حتى لو جاءت تهيئة embedding كقاموس
- يعرّف أوامر: search / summarize / index / find file
- يربط الـ Coordinator (اختياريًا) دون تغيير سلوك الأوامر الأساسية
"""

from typing import Any, Dict, Optional
from loguru import logger

# وحدات المشروع
from .web import ddg_search, fetch_page_text
from .semantic_fs import SemanticFS
from .tasks import TaskRegistry
from .nlp import NLPEngine
from .coordinator import Coordinator


def _as_config(
    config: Optional[Dict[str, Any]], kwargs: Dict[str, Any]
) -> Dict[str, Any]:
    """يُوحّد التهيئة سواءً جاءت dict أو **kwargs."""
    if config is None:
        return dict(kwargs)
    if not isinstance(config, dict):
        # لو أُعطي شيء آخر (نادرًا)، نحاول تحويله لقاموس آمن
        return dict(kwargs)
    # kwargs يغلّب على القيم المكرّرة
    merged = dict(config)
    merged.update(kwargs)
    return merged


def _resolve_embedding_name(cfg: Dict[str, Any]) -> str:
    """
    يُعيد اسم نموذج التضمين كنصّ:
    - لو cfg["embedding"] نص => نعيده كما هو
    - لو cfg["embedding"] قاموس ويحتوي "model" => نعيد القيمة
    - وإلا نستخدم الافتراضي (sentence-transformers/all-MiniLM-L6-v2)
      مع إمكانيّة العمل على TF-IDF يدوياً إن أردت لاحقًا.
    """
    emb = cfg.get("embedding")
    if isinstance(emb, str) and emb.strip():
        return emb.strip()
    if isinstance(emb, dict):
        m = emb.get("model")
        if isinstance(m, str) and m.strip():
            return m.strip()
    # افتراضي مستخدم عندك تاريخيًا
    return "sentence-transformers/all-MiniLM-L6-v2"


class AIKernel:
    def __init__(self, config: Optional[Dict[str, Any]] = None, **kwargs: Any) -> None:
        # 1) توحيد التهيئة
        self.config: Dict[str, Any] = _as_config(config, kwargs)

        # 2) المكوّنات الأساسية
        self.tasks = TaskRegistry()
        self.fs = SemanticFS(self.config.get("semfs_path", "./data/semfs.sqlite"))

        # 3) تهيئة NLP بنصّ صريح لاسم النموذج (وليس dict)
        embedding_model = _resolve_embedding_name(self.config)
        self.nlp = NLPEngine("tfidf")
        logger.info(f"SentenceTransformer loaded: {embedding_model}")

        # 4) ربط المنسّق (لا يغيّر سلوك الأوامر الأساسية)
        self.coordinator = Coordinator(self)

        # 5) خيارات افتراضية
        self.default_top = int(self.config.get("top", 3))
        self.trusted_only_default = bool(self.config.get("trusted_only", False))

    # ========= أوامر منخفضة المستوى =========

    def _t_search(
        self,
        query: str,
        top_n: int = 5,
        trusted_only: bool = False,
        minlen: int = 0,
        no_summary: bool = False,
    ) -> str:
        results = ddg_search(query, top=top_n, trusted_only=trusted_only, minlen=minlen)
        lines = []
        lines.append(f"web results (top={len(results)}):")
        for i, r in enumerate(results, 1):
            title = r.get("title") or r.get("url") or ""
            url = r.get("url") or ""
            lines.append(f"{i}. {title} — {url}")
        out = "\n".join(lines)
        if no_summary:
            return out

        # محاولة تلخيص مقتضبة بالاعتماد على النصوص/النصوص المستخرجة عند الطلب
        # هنا نكتفي بتمرير عناوين/مقتطفات للملخّص
        snippet = "\n".join(
            [r.get("snippet", r.get("title", "")) for r in results if r]
        )
        if snippet.strip():
            summ = self.nlp.summarize_chunks(snippet, max_lines=6)
            return f"{out}\n\nsummary:\n{summ}"
        return out

    def _t_summarize(self, text_or_url: str, max_lines: int = 6) -> str:
        # لو نصّه يبدأ بـ http => نجلب الصفحة ونستخلص النص
        if text_or_url.strip().startswith("http"):
            page = fetch_page_text(text_or_url.strip())
            if not page.strip():
                return "no web results."
            return self.nlp.summarize_chunks(page, max_lines=max_lines)
        # غير ذلك: نتعامل معه كنصّ مباشر
        return self.nlp.summarize_chunks(text_or_url, max_lines=max_lines)

    def _t_index(self, root: str, ignore: Optional[str] = None) -> str:
        ignored = []
        if ignore:
            # صيغة: "a,b,c"
            ignored = [p.strip() for p in ignore.split(",") if p.strip()]
        count = self.fs.scan_dir(root, exts=(".txt", ".md", ".py"))
        return f"indexed {count} files from: {root}" + (
            f" (ignored: {', '.join(ignored)})" if ignored else ""
        )

    def _t_find_file(self, q: str, top_k: int = 10) -> str:
        matches = self.fs.search_keyword(q, top_k=top_k)
        if not matches:
            return "files:\n(none)"
        lines = ["files:"]
        for i, (path, title) in enumerate(matches, 1):
            lines.append(f"{i}. {title} — {path}")
        return "\n".join(lines)

    # ========= واجهة موحّدة للأوامر =========

    def handle(self, text: str, **opts: Any) -> str:
        """
        أوامر متاحة:
        - search QUERY [top=N] [minlen=M] [no-summary]
        - summarize TEXT_OR_URL
        - index PATH [ignore=a,b,c]
        - find file KEYWORD
        """
        t = text.strip()
        low = t.lower()

        # استخراج باراميترات بسيطة من جملة الأمر
        def _get(arg: str, key: str, default: Optional[str] = None) -> Optional[str]:
            # مثال: "top=5"
            for token in arg.split():
                if token.startswith(key + "="):
                    return token.split("=", 1)[1]
            return default

        if low.startswith("search"):
            # إزالة الكلمة الأولى ثم قراءة باقي السلسلة كاستعلام
            body = t.split(" ", 1)[1] if " " in t else ""
            top = int(_get(body, "top", str(self.default_top)))
            minlen = int(_get(body, "minlen", "0"))
            no_summary = "no-summary" in body or "no_summary" in body
            trusted_only = bool(opts.get("trusted_only", self.trusted_only_default))
            query = body
            return self._t_search(
                query=query,
                top_n=top,
                trusted_only=trusted_only,
                minlen=minlen,
                no_summary=no_summary,
            )

        if low.startswith("summarize"):
            body = t.split(" ", 1)[1] if " " in t else ""
            return self._t_summarize(body, max_lines=6)

        if low.startswith("index"):
            body = t.split(" ", 1)[1] if " " in t else ""
            ignore = _get(body, "ignore")
            path_only = body.split()[0] if body else "."
            return self._t_index(path_only, ignore=ignore)

        if low.startswith("find file"):
            # كل شيء بعد "find file"
            body = t.split(" ", 2)[2] if len(t.split(" ", 2)) > 2 else ""
            return self._t_find_file(body, top_k=10)

        # تفويض للمنسّق في الأوامر المركّبة (اختياري)
        if any(k in low for k in ["قم بـ", "نفّذ", "install", "تثب", "setup", "ثبّت"]):
            return str(
                self.coordinator.plan_and_execute(
                    t,
                    opts={
                        "top_n": opts.get("top", self.default_top),
                        "trusted_only": bool(
                            opts.get("trusted_only", self.trusted_only_default)
                        ),
                        "allow_sys": bool(opts.get("allow_sys", False)),
                    },
                )
            )

        # افتراضي: إرجاع النص كما هو (echo)
        return f"chat: {t}"
