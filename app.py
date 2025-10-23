#!/usr/bin/env python3
import yaml
from pathlib import Path


def load_config(path="config.yaml"):
    cfg = {}
    if Path(path).exists():
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    # قيم افتراضية آمنة
    cfg.setdefault("db_path", "./data/memory.sqlite")
    cfg.setdefault("embedding_model", "tfidf")  # خفيف كبداية
    Path("./data").mkdir(parents=True, exist_ok=True)
    return cfg


def main():
    cfg = load_config()
    print("OK:", cfg["db_path"], cfg["embedding_model"])


if __name__ == "__main__":
    main()
