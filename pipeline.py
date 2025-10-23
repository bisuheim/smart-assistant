# -*- coding: utf-8 -*-
"""
pipeline.py
Pipeline runner for your AI Kernel.
- Initializes AIKernel once
- Runs a sequence of steps you pass on the CLI
- Supports placeholders: {last}, {first_url}, {urls}, {text}
- Writes a compact log line per step to data/kernel.log
"""

from __future__ import annotations
import argparse
import os
import re
import sys
import json
from pathlib import Path
from typing import List, Dict, Any

# --- project imports ---
sys.path.insert(0, os.path.abspath("."))  # ensure local src/ is importable
from src.ai_kernel import AIKernel  # uses your existing kernel

try:
    import yaml  # optional config.yaml reader
except Exception:
    yaml = None

LOGPATH = Path("data/kernel.log")

URL_RX = re.compile(r"https?://[^\s)>\]]+", re.IGNORECASE)


def load_config() -> Dict[str, Any]:
    cfg_path = Path("config.yaml")
    if yaml and cfg_path.exists():
        try:
            with cfg_path.open("r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        except Exception:
            pass
    # minimal sane defaults; AIKernel يقبل نفس المفاتيح المعتادة
    return {
        "db_path": "./data/memory.sqlite",
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "cache_dir": "./data/hf_cache",
    }


def ensure_dirs() -> None:
    Path("data").mkdir(parents=True, exist_ok=True)


def extract_urls(text: str) -> List[str]:
    return URL_RX.findall(text or "")


def substitute_placeholders(step: str, last_out: str) -> str:
    urls = extract_urls(last_out)
    first = urls[0] if urls else ""
    urls_joined = "\n".join(urls) if urls else ""
    # بدائل أساسية
    repl = {
        "{last}": (last_out or "").strip(),
        "{text}": (last_out or "").strip(),
        "{first_url}": first,
        "{urls}": urls_joined,
    }
    for k, v in repl.items():
        step = step.replace(k, v)
    return step


def log_step(obj: Dict[str, Any]) -> None:
    try:
        LOGPATH.parent.mkdir(parents=True, exist_ok=True)
        with LOGPATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    except Exception:
        pass


def run_steps(
    steps: List[str], trusted_only: bool = False, max_chars: int = 8000
) -> str:
    ensure_dirs()
    cfg = load_config()
    kern = AIKernel(cfg)

    last = ""
    for idx, raw in enumerate(steps, 1):
        step = substitute_placeholders(raw, last)

        # ملاحظة: AIKernel.handle يفهم نفس صيغة أوامرك السابقة (search/summarize/index/find …)
        try:
            out = kern.handle(step, trusted_only=trusted_only)
            if not isinstance(out, str):
                out = json.dumps(out, ensure_ascii=False)
        except TypeError:
            # في حال توقيع handle لا يقبل trusted_only
            out = kern.handle(step)  # type: ignore

        # تنظيف حجم الإخراج الممرَّر للخطوات القادمة
        last = (out or "").strip()
        if len(last) > max_chars:
            last = last[:max_chars] + "\n…[truncated]"

        # سجلّ خفيف
        log_step(
            {
                "kind": "pipeline_step",
                "i": idx,
                "input": step,
                "out_preview": last[:400],
            }
        )

        # اطبع نتيجة الخطوة الحالية فورًا
        print(last)

    # تلخيص أخير
    log_step({"kind": "pipeline_done", "steps": len(steps)})
    return last


def main():
    ap = argparse.ArgumentParser(
        description="Run a multi-step pipeline over AIKernel (search | summarize | index | find ...)."
    )
    ap.add_argument(
        "steps", nargs="+", help="Each step is one quoted string, placeholders allowed."
    )
    ap.add_argument(
        "--trusted-only",
        action="store_true",
        help="Restrict web sources to trusted list.",
    )
    ap.add_argument(
        "--max-chars", type=int, default=8000, help="Max chars carried between steps."
    )
    args = ap.parse_args()

    run_steps(args.steps, trusted_only=args.trusted_only, max_chars=args.max_chars)


if __name__ == "__main__":
    main()
