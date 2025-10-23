#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from pathlib import Path
import yaml
import sys

from src.assistant import LocalAssistant


def load_config(path: str = "config.yaml") -> dict:
    cfg = {}
    p = Path(path)
    if p.exists():
        with p.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    # قيم افتراضية آمنة
    cfg.setdefault("db_path", "./data/memory.sqlite")
    cfg.setdefault("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
    cfg.setdefault("index_path", "./data/index.faiss")
    cfg.setdefault("search_provider", "ddg")
    cfg.setdefault("user_agent", "smart-assistant/1.0")
    Path("./data").mkdir(parents=True, exist_ok=True)
    return cfg


def main() -> None:
    cfg = load_config()
    bot = LocalAssistant(cfg)

    # تشغيل أمر واحد من سطر الأوامر
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        print(bot.handle(query))
        return

    # أو وضع محادثة تفاعلي بسيط
    print("Assistant ready. اكتب 'exit' للخروج.")
    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye.")
            break
        if not text:
            continue
        if text.lower() in ("exit", "quit"):
            break
        print(bot.handle(text))


if __name__ == "__main__":
    main()
