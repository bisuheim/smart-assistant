# -*- coding: utf-8 -*-
import sqlite3
import json
import time
from pathlib import Path
from typing import Optional, List, Tuple

DEFAULT_TTL = 24 * 3600  # 24 ساعة


class SimpleCache:
    def __init__(self, db_path: str = "./data/webcache.sqlite"):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init()

    def _init(self):
        with sqlite3.connect(self.db_path) as con:
            con.execute(
                """CREATE TABLE IF NOT EXISTS pages(
                url TEXT PRIMARY KEY,
                text TEXT,
                updated_at INTEGER
            )"""
            )
            con.execute(
                """CREATE TABLE IF NOT EXISTS queries(
                q TEXT PRIMARY KEY,
                results TEXT,
                updated_at INTEGER
            )"""
            )
            con.commit()

    # صفحات
    def get_page(self, url: str, max_age_sec: int = DEFAULT_TTL) -> Optional[str]:
        with sqlite3.connect(self.db_path) as con:
            cur = con.execute("SELECT text, updated_at FROM pages WHERE url=?", (url,))
            row = cur.fetchone()
            if not row:
                return None
            text, ts = row
            if int(time.time()) - int(ts) > max_age_sec:
                return None
            return text

    def set_page(self, url: str, text: str) -> None:
        with sqlite3.connect(self.db_path) as con:
            con.execute(
                "REPLACE INTO pages(url,text,updated_at) VALUES (?,?,?)",
                (url, text, int(time.time())),
            )
            con.commit()

    # استعلامات
    def get_query(
        self, query: str, max_age_sec: int = DEFAULT_TTL
    ) -> Optional[List[Tuple[str, str, str]]]:
        with sqlite3.connect(self.db_path) as con:
            cur = con.execute(
                "SELECT results, updated_at FROM queries WHERE q=?", (query,)
            )
            row = cur.fetchone()
            if not row:
                return None
            data, ts = row
            if int(time.time()) - int(ts) > max_age_sec:
                return None
            return json.loads(data)

    def set_query(self, query: str, results: List[Tuple[str, str, str]]) -> None:
        with sqlite3.connect(self.db_path) as con:
            con.execute(
                "REPLACE INTO queries(q,results,updated_at) VALUES (?,?,?)",
                (query, json.dumps(results, ensure_ascii=False), int(time.time())),
            )
            con.commit()
