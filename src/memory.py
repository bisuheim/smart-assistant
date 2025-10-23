# -*- coding: utf-8 -*-
import sqlite3
from pathlib import Path
from typing import Optional


class MemoryStore:
    def __init__(self, db_path: str):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS kv (
                    k TEXT PRIMARY KEY,
                    v TEXT
                )"""
            )
            con.commit()

    def set(self, key: str, value: str) -> None:
        with sqlite3.connect(self.db_path) as con:
            con.execute("REPLACE INTO kv(k,v) VALUES (?,?)", (key, value))
            con.commit()

    def get(self, key: str) -> Optional[str]:
        with sqlite3.connect(self.db_path) as con:
            cur = con.execute("SELECT v FROM kv WHERE k=?", (key,))
            row = cur.fetchone()
            return row[0] if row else None
