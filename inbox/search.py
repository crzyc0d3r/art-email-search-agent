"""SQLite-backed inbox with full-text search -- the environment the agent acts in.

Two operations are exposed, mirroring the two read-only tools the agent gets:

``search_inbox(keywords, sender=None, date_from=None, date_to=None, max_results=10)``
    Keyword search over subject + body (SQLite FTS5 with BM25 ranking when the
    build supports it, a LIKE-based scorer otherwise).  Returns light-weight
    hits -- id, date, sender, subject, snippet -- so the agent has to decide
    which email is worth opening.

``read_email(message_id)``
    Returns the full email.  Reading is a separate step on purpose: it costs a
    turn, so a policy that searches well and reads only what it needs is
    rewarded over one that opens everything.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Union

from .corpus import Email, generate_inbox

_TOKEN = re.compile(r"[A-Za-z0-9$.,#-]+")


@dataclass
class SearchHit:
    message_id: str
    date: str
    sender: str
    subject: str
    snippet: str

    def as_dict(self) -> dict:
        return asdict(self)


class InboxDB:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        self.conn.row_factory = sqlite3.Row
        self.fts_enabled = self._has_fts5()

    # ------------------------------------------------------------------ setup
    @classmethod
    def build(cls, emails: Iterable[Email], path: Union[str, Path] = ":memory:") -> "InboxDB":
        conn = sqlite3.connect(str(path))
        db = cls(conn)
        db._create_schema()
        db._insert(emails)
        return db

    @classmethod
    def from_generator(cls, seed: int = 0, path: Union[str, Path] = ":memory:") -> "InboxDB":
        emails, _ = generate_inbox(seed)
        return cls.build(emails, path)

    @classmethod
    def open(cls, path: Union[str, Path]) -> "InboxDB":
        return cls(sqlite3.connect(str(path)))

    def _has_fts5(self) -> bool:
        try:
            self.conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS _fts_probe USING fts5(x)")
            self.conn.execute("DROP TABLE IF EXISTS _fts_probe")
            return True
        except sqlite3.OperationalError:
            return False

    def _create_schema(self) -> None:
        c = self.conn
        c.execute(
            """CREATE TABLE IF NOT EXISTS emails (
                   message_id TEXT PRIMARY KEY,
                   date TEXT NOT NULL,
                   sender TEXT NOT NULL,
                   sender_name TEXT NOT NULL,
                   recipient TEXT NOT NULL,
                   subject TEXT NOT NULL,
                   body TEXT NOT NULL)"""
        )
        c.execute("CREATE INDEX IF NOT EXISTS idx_emails_date ON emails(date)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_emails_sender ON emails(sender)")
        if self.fts_enabled:
            c.execute(
                """CREATE VIRTUAL TABLE IF NOT EXISTS emails_fts
                   USING fts5(message_id UNINDEXED, subject, body, tokenize='porter unicode61')"""
            )
        c.commit()

    def _insert(self, emails: Iterable[Email]) -> None:
        rows = [(e.message_id, e.date.isoformat(), e.sender, e.sender_name, e.to, e.subject, e.body) for e in emails]
        self.conn.executemany("INSERT OR REPLACE INTO emails VALUES (?,?,?,?,?,?,?)", rows)
        if self.fts_enabled:
            self.conn.executemany(
                "INSERT INTO emails_fts(message_id, subject, body) VALUES (?,?,?)",
                [(r[0], r[5], r[6]) for r in rows],
            )
        self.conn.commit()

    # ------------------------------------------------------------------ stats
    def count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM emails").fetchone()[0])

    def date_range(self) -> tuple[str, str]:
        row = self.conn.execute("SELECT MIN(date), MAX(date) FROM emails").fetchone()
        return row[0], row[1]

    # ------------------------------------------------------------------ tools
    def search_inbox(
        self,
        keywords: Union[str, Sequence[str]],
        sender: Optional[str] = None,
        date_from: Optional[Union[str, date]] = None,
        date_to: Optional[Union[str, date]] = None,
        max_results: int = 10,
    ) -> List[SearchHit]:
        """Keyword search (all keywords must match) with optional sender / date filters."""
        terms = self._normalise_keywords(keywords)
        if not terms:
            return []
        max_results = max(1, min(int(max_results), 25))
        params: list = []
        filters = []
        if sender:
            filters.append("(e.sender LIKE ? OR e.sender_name LIKE ?)")
            params += [f"%{sender}%", f"%{sender}%"]
        if date_from:
            filters.append("e.date >= ?")
            params.append(str(date_from))
        if date_to:
            filters.append("e.date <= ?")
            params.append(str(date_to))
        where = (" AND " + " AND ".join(filters)) if filters else ""

        if self.fts_enabled:
            match = " AND ".join('"' + t.replace('"', '""') + '"' for t in terms)
            sql = (
                "SELECT e.message_id, e.date, e.sender, e.subject, "
                "snippet(emails_fts, 2, '[', ']', ' ... ', 14) AS snippet "
                "FROM emails_fts JOIN emails e ON e.message_id = emails_fts.message_id "
                f"WHERE emails_fts MATCH ?{where} ORDER BY bm25(emails_fts), e.date DESC LIMIT ?"
            )
            try:
                rows = self.conn.execute(sql, [match, *params, max_results]).fetchall()
                return [SearchHit(r["message_id"], r["date"], r["sender"], r["subject"], r["snippet"]) for r in rows]
            except sqlite3.OperationalError:
                pass  # malformed FTS query -> fall through to the LIKE scorer

        # Fallback: every term must appear (case-insensitive) in subject or body.
        like_clauses = " AND ".join("(LOWER(e.subject) LIKE ? OR LOWER(e.body) LIKE ?)" for _ in terms)
        like_params: list = []
        for t in terms:
            like_params += [f"%{t.lower()}%", f"%{t.lower()}%"]
        sql = (
            "SELECT e.message_id, e.date, e.sender, e.subject, e.body FROM emails e "
            f"WHERE {like_clauses}{where} ORDER BY e.date DESC LIMIT ?"
        )
        rows = self.conn.execute(sql, [*like_params, *params, max_results]).fetchall()
        return [
            SearchHit(r["message_id"], r["date"], r["sender"], r["subject"], self._snippet(r["body"], terms))
            for r in rows
        ]

    def read_email(self, message_id: str) -> Optional[dict]:
        row = self.conn.execute("SELECT * FROM emails WHERE message_id = ?", (message_id.strip(),)).fetchone()
        if row is None:
            return None
        return {
            "message_id": row["message_id"],
            "date": row["date"],
            "from": f"{row['sender_name']} <{row['sender']}>",
            "to": row["recipient"],
            "subject": row["subject"],
            "body": row["body"],
        }

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _normalise_keywords(keywords: Union[str, Sequence[str]]) -> List[str]:
        if isinstance(keywords, str):
            raw = [keywords] if " " not in keywords.strip() else _TOKEN.findall(keywords)
        else:
            raw = []
            for k in keywords:
                raw.extend(_TOKEN.findall(str(k)))
        seen, out = set(), []
        for t in raw:
            t = t.strip(".,")
            if len(t) >= 2 and t.lower() not in seen:
                seen.add(t.lower())
                out.append(t)
        return out[:8]

    @staticmethod
    def _snippet(body: str, terms: Sequence[str], width: int = 110) -> str:
        low = body.lower()
        pos = min((low.find(t.lower()) for t in terms if low.find(t.lower()) >= 0), default=0)
        start = max(0, pos - width // 3)
        text = body[start : start + width].replace("\n", " ")
        return ("... " if start else "") + text + (" ..." if start + width < len(body) else "")
