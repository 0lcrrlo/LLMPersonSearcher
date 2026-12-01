"""SQLite cache for decomposed fashion terms (the self-learning dictionary)."""

import json
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional


class TermDecompositionStore:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path

    def initialize(self) -> None:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.database_path) as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS term_decomposition (
                    term TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    base_type TEXT NOT NULL,
                    modifiers TEXT NOT NULL,
                    clip_prompt TEXT NOT NULL,
                    knowledge_certainty REAL NOT NULL
                        CHECK (knowledge_certainty >= 0 AND knowledge_certainty <= 1),
                    agreement REAL NOT NULL,
                    head_check TEXT NOT NULL,
                    schema_valid INTEGER NOT NULL,
                    verbalized_confidence REAL NOT NULL,
                    votes TEXT NOT NULL,
                    learning_status TEXT NOT NULL
                        CHECK (learning_status IN ('verified', 'pending', 'rejected')),
                    source TEXT NOT NULL,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS idx_term_decomposition_status
                    ON term_decomposition(learning_status);
                """
            )

    def get(self, term: str) -> Optional[Dict[str, object]]:
        with sqlite3.connect(self.database_path) as connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute(
                "SELECT * FROM term_decomposition WHERE term = ?",
                (term,),
            ).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["modifiers"] = json.loads(result["modifiers"])
        result["votes"] = json.loads(result["votes"])
        result["schema_valid"] = bool(result["schema_valid"])
        return result

    def put(self, record: Dict[str, object]) -> None:
        with sqlite3.connect(self.database_path) as connection:
            connection.execute(
                """
                INSERT INTO term_decomposition
                (term, category, base_type, modifiers, clip_prompt,
                 knowledge_certainty, agreement, head_check, schema_valid,
                 verbalized_confidence, votes, learning_status, source)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(term) DO UPDATE SET
                    category=excluded.category,
                    base_type=excluded.base_type,
                    modifiers=excluded.modifiers,
                    clip_prompt=excluded.clip_prompt,
                    knowledge_certainty=excluded.knowledge_certainty,
                    agreement=excluded.agreement,
                    head_check=excluded.head_check,
                    schema_valid=excluded.schema_valid,
                    verbalized_confidence=excluded.verbalized_confidence,
                    votes=excluded.votes,
                    learning_status=excluded.learning_status,
                    source=excluded.source,
                    updated_at=CURRENT_TIMESTAMP
                """,
                (
                    record["term"],
                    record["category"],
                    record["base_type"],
                    json.dumps(record["modifiers"], ensure_ascii=False),
                    record["clip_prompt"],
                    record["knowledge_certainty"],
                    record["agreement"],
                    record["head_check"],
                    int(bool(record["schema_valid"])),
                    record["verbalized_confidence"],
                    json.dumps(record["votes"], ensure_ascii=False),
                    record["learning_status"],
                    record["source"],
                ),
            )

    def rollback(self, term: str) -> bool:
        with sqlite3.connect(self.database_path) as connection:
            cursor = connection.execute(
                """
                UPDATE term_decomposition
                SET learning_status='rejected', source='manual_rollback',
                    knowledge_certainty=0.0
                WHERE term = ?
                """,
                (term,),
            )
            return cursor.rowcount > 0

    def fetch_all(self) -> List[Dict[str, object]]:
        with sqlite3.connect(self.database_path) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                "SELECT term FROM term_decomposition ORDER BY learning_status, term"
            ).fetchall()
        return [self.get(row["term"]) for row in rows]
