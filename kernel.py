import os
import sys
import argparse
from typing import Dict, Any
from src.ai_kernel import AIKernel

try:
    import yaml
except Exception:
    yaml = None

# -*- coding: utf-8 -*-
"""
kernel.py — CLI خفيف لاستدعاء AIKernel
يشغَّل من جذر المشروع.
"""

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
def load_config() -> Dict[str, Any]:
    cfg_path = os.path.join(PROJECT_ROOT, "config.yaml")
    defaults = {
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "cache_path": "./data/webcache.sqlite",
        "semfs_path": "./data/semfs.sqlite",
    }
    if os.path.exists(cfg_path) and yaml is not None:
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            defaults.update({k: v for k, v in data.items() if k in defaults})
        except Exception:
            pass
    return defaults


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AI Kernel CLI")
    p.add_argument(
        "query",
        nargs="?",
        help="نص الأمر (search/summarize/index/find file/أي نص للدردشة)",
    )
    p.add_argument("--top", type=int, default=5, help="عدد النتائج في البحث/العثور")
    p.add_argument(
        "--trusted-only",
        action="store_true",
        help="تقييد نتائج الويب على النطاقات الموثوقة فقط",
    )
    return p.parse_args()


def run_once(kernel: AIKernel, q: str, top: int, trusted_only: bool) -> None:
    out = kernel.handle(q, top=top, trusted_only=trusted_only)
    print(out)


def repl(kernel: AIKernel, top: int, trusted_only: bool) -> None:
    print("AI Kernel ready. type 'exit' to quit.")
    try:
        while True:
            line = input("> ").strip()
            if not line:
                continue
            if line.lower() in {"exit", "quit", ":q"}:
                break
            print(kernel.handle(line, top=top, trusted_only=trusted_only))
    except (KeyboardInterrupt, EOFError):
        print("\nbye.")


def main() -> None:
    args = parse_args()
    cfg = load_config()
    # ملاحظة الإصلاح هنا: نمرر القاموس كمُعاملات مسماة
    kernel = AIKernel(**cfg)
    os.makedirs("data", exist_ok=True)

    if args.query:
        run_once(kernel, args.query, top=args.top, trusted_only=args.trusted_only)
    else:
        repl(kernel, top=args.top, trusted_only=args.trusted_only)


if __name__ == "__main__":
    main()
