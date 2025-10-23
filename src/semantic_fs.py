# -*- coding: utf-8 -*-
# semantic_fs.py - semantic file index with purge of missing paths and ignore support

import sqlite3
from pathlib import Path
from typing import List, Tuple, Optional, Iterable, Set


class SemanticFS:
    def __init__(self, db_path: str = "./data/semfs.sqlite"):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init()

    def _init(self) -> None:
        with sqlite3.connect(self.db_path) as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS files(
                  path TEXT PRIMARY KEY,
                  title TEXT,
                  tags TEXT,
                  content TEXT
                )
                """
            )
            con.commit()

    # ---------- utilities ----------
    @staticmethod
    def _norm(p: str) -> str:
        try:
            return str(Path(p).resolve())
        except Exception:
            return str(Path(p))

    def _db_all_under(self, root: str) -> List[str]:
        rootn = self._norm(root)
        like = rootn if rootn.endswith("/") else rootn + "/"
        like += "%"
        with sqlite3.connect(self.db_path) as con:
            cur = con.execute("SELECT path FROM files WHERE path LIKE ?", (like,))
            return [row[0] for row in cur.fetchall()]

    def purge_missing_under(self, root: str) -> int:
        """Remove DB records whose files no longer exist under root."""
        rootn = self._norm(root)
        like = rootn if rootn.endswith("/") else rootn + "/"
        like += "%"
        removed = 0
        with sqlite3.connect(self.db_path) as con:
            cur = con.execute("SELECT path FROM files WHERE path LIKE ?", (like,))
            rows = cur.fetchall()
            for (p,) in rows:
                if not Path(p).exists():
                    con.execute("DELETE FROM files WHERE path=?", (p,))
                    removed += 1
            con.commit()
        return removed

    # ---------- CRUD ----------
    def upsert_file(
        self, path: str, title: Optional[str], tags: Optional[str], content: str
    ) -> None:
        with sqlite3.connect(self.db_path) as con:
            con.execute(
                "REPLACE INTO files(path,title,tags,content) VALUES(?,?,?,?)",
                (self._norm(path), title or "", tags or "", content or ""),
            )
            con.commit()

    def scan_dir(
        self,
        root: str,
        exts: Tuple[str, ...] = (".txt", ".md", ".py"),
        ignore: Iterable[str] = (),
    ) -> int:
        """
        Index files under root; purge stale DB records; support ignore list (names or paths).
        - ignore: iterable of names or path fragments; if any part of a path matches, it's skipped.
        """
        rootp = Path(root)
        if not rootp.exists():
            return 0

        # Normalize & prepare ignore set
        ignore_set: Set[str] = set()
        for item in ignore:
            item = item.strip()
            if not item:
                continue
            if "/" in item or "\\" in item:
                # treat as path (normalize)
                try:
                    ignore_set.add(str(Path(item).resolve()))
                except Exception:
                    ignore_set.add(item)
            else:
                # treat as directory/file name
                ignore_set.add(item)

        def _is_ignored(path: Path) -> bool:
            # ignore if any part name matches, or full normalized path is in set
            if any(part in ignore_set for part in path.parts):
                return True
            try:
                if str(path.resolve()) in ignore_set:
                    return True
            except Exception:
                pass
            return False

        # First purge missing records under root
        self.purge_missing_under(str(rootp))

        visited: Set[str] = set()
        count = 0
        for p in rootp.rglob("*"):
            if p.is_dir():
                # we still rely on file-level checks; rglob will descend anyway
                continue
            if _is_ignored(p):
                continue
            if p.is_file() and p.suffix.lower() in exts:
                try:
                    text = p.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    text = ""
                self.upsert_file(str(p), p.name, "", text)
                try:
                    visited.add(str(p.resolve()))
                except Exception:
                    visited.add(str(p))
                count += 1

        # Remove DB rows under root that were not visited in this pass (stale)
        db_paths = set(self._db_all_under(str(rootp)))
        stale = db_paths - visited
        if stale:
            with sqlite3.connect(self.db_path) as con:
                for s in stale:
                    con.execute("DELETE FROM files WHERE path=?", (s,))
                con.commit()

        return count

    def search_keyword(self, q: str, top_k: int = 10) -> List[Tuple[str, str]]:
        with sqlite3.connect(self.db_path) as con:
            cur = con.execute(
                "SELECT path, title FROM files WHERE content LIKE ? OR title LIKE ? LIMIT ?",
                (f"%{q}%", f"%{q}%", int(top_k)),
            )
            return cur.fetchall()

    def get_content(self, path: str) -> str:
        with sqlite3.connect(self.db_path) as con:
            cur = con.execute(
                "SELECT content FROM files WHERE path=?", (self._norm(path),)
            )
            row = cur.fetchone()
            return row[0] if row else ""
