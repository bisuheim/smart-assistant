# -*- coding: utf-8 -*-
from pathlib import Path
import sys


def test_imports():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import src.ai_kernel as k  # noqa
    import src.web as w  # noqa
    import src.assistant as a  # noqa


def test_kernel_handle_smoke():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.ai_kernel import AIKernel

    cfg = {
        "db_path": "./data/memory.sqlite",
        "embedding_model": "tfidf",
        "cache_db": "./data/webcache.sqlite",
        "cache_ttl_seconds": 3600,
        "trusted_domains": [],
    }
    k = AIKernel(cfg)
    out = k.handle("summarize هذا نص للاختبار")
    assert isinstance(out, str) or isinstance(out, dict)
