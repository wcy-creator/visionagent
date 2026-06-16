"""
Two-zone memory: episodic (short-term) + semantic (long-term).
Mem0-inspired architecture with SQLite backend.
"""
import json
import time
import os
import hashlib
import sqlite3


class Memory:
    """
    Agent memory with episodic (events) and semantic (knowledge) zones.

    Usage:
        mem = Memory()
        mem.remember("Target found at (320, 240)", tags=["detection"])
        mem.know("Pi IP is 10.93.111.126", source="config")
        results = mem.search("target")
    """

    def __init__(self, db_path=None):
        if db_path is None:
            db_path = os.path.join(os.path.expanduser("~"), ".visionagent", "memory.db")
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS episodic (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                tags TEXT DEFAULT '',
                timestamp REAL NOT NULL,
                ttl_days INTEGER DEFAULT 14
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS semantic (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                source TEXT DEFAULT '',
                hash TEXT UNIQUE NOT NULL,
                timestamp REAL NOT NULL
            )
        """)
        conn.commit()
        conn.close()

    def remember(self, content, tags=None, ttl_days=14):
        """Store episodic memory (auto-expires)."""
        tags_str = ",".join(tags) if tags else ""
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            "INSERT INTO episodic (content, tags, timestamp, ttl_days) VALUES (?, ?, ?, ?)",
            (content, tags_str, time.time(), ttl_days)
        )
        conn.commit()
        conn.close()

    def know(self, content, source=""):
        """Store semantic memory (permanent, deduplicated)."""
        h = hashlib.md5(content.encode()).hexdigest()
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute(
                "INSERT INTO semantic (content, source, hash, timestamp) VALUES (?, ?, ?, ?)",
                (content, source, h, time.time())
            )
            conn.commit()
        except sqlite3.IntegrityError:
            pass  # Already exists
        finally:
            conn.close()

    def search(self, query, limit=10):
        """Search both zones."""
        results = []
        conn = sqlite3.connect(self.db_path)

        # Search episodic (not expired)
        now = time.time()
        for row in conn.execute(
            "SELECT content, tags, timestamp, ttl_days FROM episodic ORDER BY timestamp DESC LIMIT ?",
            (limit * 2,)
        ):
            content, tags, ts, ttl = row
            if now - ts < ttl * 86400:
                if query.lower() in content.lower() or query.lower() in tags.lower():
                    results.append({"type": "episodic", "content": content,
                                    "tags": tags, "age": self._age(ts)})

        # Search semantic
        for row in conn.execute(
            "SELECT content, source, timestamp FROM semantic ORDER BY timestamp DESC LIMIT ?",
            (limit * 2,)
        ):
            content, source, ts = row
            if query.lower() in content.lower():
                results.append({"type": "semantic", "content": content,
                                "source": source, "age": self._age(ts)})

        conn.close()
        return results[:limit]

    def recent(self, n=10):
        """Get recent episodic memories."""
        conn = sqlite3.connect(self.db_path)
        rows = conn.execute(
            "SELECT content, tags, timestamp FROM episodic ORDER BY timestamp DESC LIMIT ?",
            (n,)
        ).fetchall()
        conn.close()
        return [{"content": r[0], "tags": r[1], "age": self._age(r[2])} for r in rows]

    def facts(self):
        """Get all semantic knowledge."""
        conn = sqlite3.connect(self.db_path)
        rows = conn.execute(
            "SELECT content, source, timestamp FROM semantic ORDER BY timestamp DESC"
        ).fetchall()
        conn.close()
        return [{"content": r[0], "source": r[1], "age": self._age(r[2])} for r in rows]

    def cleanup(self):
        """Remove expired episodic memories."""
        conn = sqlite3.connect(self.db_path)
        now = time.time()
        conn.execute("""
            DELETE FROM episodic
            WHERE (? - timestamp) > (ttl_days * 86400)
        """, (now,))
        conn.commit()
        conn.close()

    def stats(self):
        conn = sqlite3.connect(self.db_path)
        ep = conn.execute("SELECT COUNT(*) FROM episodic").fetchone()[0]
        sem = conn.execute("SELECT COUNT(*) FROM semantic").fetchone()[0]
        conn.close()
        return {"episodic": ep, "semantic": sem}

    @staticmethod
    def _age(ts):
        diff = time.time() - ts
        if diff < 60:
            return "%ds ago" % diff
        elif diff < 3600:
            return "%dm ago" % (diff / 60)
        elif diff < 86400:
            return "%dh ago" % (diff / 3600)
        else:
            return "%dd ago" % (diff / 86400)
