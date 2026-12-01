import json
import sqlite3
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from person_searcher.domain.models import FashionTermInference


BASE_TERMS: tuple[Dict[str, object], ...] = (
    {
        "term": "반팔티",
        "canonical_name": "t_shirt",
        "category": "upper_body",
        "confidence": 1.0,
        "aliases": ["반팔티", "티셔츠", "t_shirt", "shirt"],
        "learning_status": "verified",
        "source": "base",
    },
    {
        "term": "청바지",
        "canonical_name": "jeans",
        "category": "lower_body",
        "confidence": 1.0,
        "aliases": ["청바지", "jeans", "팬츠", "pants"],
        "learning_status": "verified",
        "source": "base",
    },
    {
        "term": "아노락",
        "canonical_name": "anorak",
        "category": "outerwear",
        "confidence": 1.0,
        "aliases": ["아노락", "anorak"],
        "learning_status": "verified",
        "source": "base",
    },
)


def normalize_alias(value: str) -> str:
    import re

    normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
    normalized = re.sub(r"_+", "_", normalized)
    return normalized.strip("_")


def normalize_aliases(term: str, aliases: Iterable[str]) -> List[str]:
    values = [term, *aliases]
    normalized: List[str] = []
    for value in values:
        alias = value.strip()
        if alias:
            canonical_alias = normalize_alias(alias)
            for candidate in (alias, canonical_alias):
                if candidate not in normalized:
                    normalized.append(candidate)
    return normalized


class KnowledgeDictionary:
    """SQLite-backed fashion term aliases and canonical mappings."""

    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path

    def initialize(self) -> None:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.database_path) as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS knowledge_dictionary (
                    term TEXT PRIMARY KEY,
                    canonical_name TEXT NOT NULL,
                    category TEXT NOT NULL,
                    confidence REAL NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
                    aliases TEXT NOT NULL,
                    learning_status TEXT NOT NULL
                        CHECK (learning_status IN ('verified', 'pending', 'rejected')),
                    source TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_knowledge_status
                    ON knowledge_dictionary(learning_status);
                CREATE INDEX IF NOT EXISTS idx_knowledge_category
                    ON knowledge_dictionary(category);
                """
            )
            columns = {
                row[1]
                for row in connection.execute(
                    "PRAGMA table_info(knowledge_dictionary)"
                )
            }
            if "evidence_count" not in columns:
                connection.execute(
                    "ALTER TABLE knowledge_dictionary "
                    "ADD COLUMN evidence_count INTEGER NOT NULL DEFAULT 0"
                )
            for term in BASE_TERMS:
                connection.execute(
                    """
                    INSERT OR IGNORE INTO knowledge_dictionary
                    (term, canonical_name, category, confidence, aliases,
                     learning_status, source)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        term["term"],
                        term["canonical_name"],
                        term["category"],
                        term["confidence"],
                        json.dumps(term["aliases"], ensure_ascii=False),
                        term["learning_status"],
                        term["source"],
                    ),
                )

    def known_terms(self) -> set[str]:
        with sqlite3.connect(self.database_path) as connection:
            rows = connection.execute(
                "SELECT term, aliases FROM knowledge_dictionary "
                "WHERE learning_status = 'verified'"
            ).fetchall()
        terms: set[str] = set()
        for term, aliases_json in rows:
            terms.add(term)
            terms.update(json.loads(aliases_json))
        return terms

    def resolve(self, term: str) -> Optional[Dict[str, object]]:
        with sqlite3.connect(self.database_path) as connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute(
                """
                SELECT term, canonical_name, category, confidence, aliases,
                       learning_status, source
                FROM knowledge_dictionary
                WHERE learning_status = 'verified'
                  AND (term = ? OR aliases LIKE ?)
                """,
                (term, f'%"{term}"%'),
            ).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["aliases"] = json.loads(result["aliases"])
        return result

    def add_inferred(
        self,
        inference: FashionTermInference,
        *,
        threshold: float = 0.9,
        pending_threshold: float = 0.7,
        pending_evidence_count: int = 2,
    ) -> Dict[str, object]:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1.")
        if not 0.0 <= pending_threshold <= threshold:
            raise ValueError("pending_threshold must be between 0 and threshold.")
        if pending_evidence_count < 1:
            raise ValueError("pending_evidence_count must be greater than zero.")

        aliases = normalize_aliases(inference.term, inference.aliases)
        canonical_name = normalize_alias(inference.canonical_name)
        with sqlite3.connect(self.database_path) as connection:
            existing = connection.execute(
                "SELECT evidence_count, learning_status "
                "FROM knowledge_dictionary WHERE term = ?",
                (inference.term,),
            ).fetchone()
        evidence_count = int(existing[0]) + 1 if existing is not None else 1
        existing_status = existing[1] if existing is not None else None

        if inference.confidence >= threshold:
            status = "verified"
        elif inference.confidence >= pending_threshold:
            status = (
                "verified"
                if existing_status == "pending"
                and evidence_count >= pending_evidence_count
                else "pending"
            )
        else:
            status = "rejected"

        with sqlite3.connect(self.database_path) as connection:
            connection.execute(
                """
                INSERT INTO knowledge_dictionary
                (term, canonical_name, category, confidence, aliases,
                 learning_status, source, evidence_count)
                VALUES (?, ?, ?, ?, ?, ?, 'ollama', ?)
                ON CONFLICT(term) DO UPDATE SET
                    canonical_name=excluded.canonical_name,
                    category=excluded.category,
                    confidence=excluded.confidence,
                    aliases=excluded.aliases,
                    learning_status=excluded.learning_status,
                    source='ollama',
                    evidence_count=excluded.evidence_count
                """,
                (
                    inference.term,
                    canonical_name,
                    inference.category,
                    inference.confidence,
                    json.dumps(aliases, ensure_ascii=False),
                    status,
                    evidence_count,
                ),
            )
        return {
            "term": inference.term,
            "canonical_name": canonical_name,
            "category": inference.category,
            "confidence": inference.confidence,
            "aliases": aliases if status == "verified" else [],
            "learning_status": status,
            "evidence_count": evidence_count,
        }

    def update_mapping(
        self,
        term: str,
        *,
        canonical_name: str,
        category: str,
        aliases: Iterable[str] = (),
        learning_status: str = "verified",
        confidence: float = 1.0,
    ) -> Dict[str, object]:
        if learning_status not in {"verified", "pending", "rejected"}:
            raise ValueError("Invalid learning_status.")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1.")
        normalized_aliases = normalize_aliases(term, aliases)
        with sqlite3.connect(self.database_path) as connection:
            connection.execute(
                """
                INSERT INTO knowledge_dictionary
                (term, canonical_name, category, confidence, aliases,
                 learning_status, source, evidence_count)
                VALUES (?, ?, ?, ?, ?, ?, 'manual', 0)
                ON CONFLICT(term) DO UPDATE SET
                    canonical_name=excluded.canonical_name,
                    category=excluded.category,
                    confidence=excluded.confidence,
                    aliases=excluded.aliases,
                    learning_status=excluded.learning_status,
                    source='manual',
                    evidence_count=excluded.evidence_count
                """,
                (
                    term,
                    normalize_alias(canonical_name),
                    category,
                    confidence,
                    json.dumps(normalized_aliases, ensure_ascii=False),
                    learning_status,
                ),
            )
        return {
            "term": term,
            "canonical_name": normalize_alias(canonical_name),
            "category": category,
            "confidence": confidence,
            "aliases": normalized_aliases,
            "learning_status": learning_status,
        }

    def rollback(self, term: str) -> bool:
        with sqlite3.connect(self.database_path) as connection:
            cursor = connection.execute(
                """
                UPDATE knowledge_dictionary
                SET learning_status='rejected',
                    source='manual_rollback',
                    confidence=0.0,
                    evidence_count=0
                WHERE term = ?
                """,
                (term,),
            )
            return cursor.rowcount > 0

    def fetch_all(self) -> List[Dict[str, object]]:
        with sqlite3.connect(self.database_path) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """
                SELECT term, canonical_name, category, confidence, aliases,
                       learning_status, source
                FROM knowledge_dictionary
                ORDER BY learning_status DESC, term
                """
            ).fetchall()
        results = []
        for row in rows:
            result = dict(row)
            result["aliases"] = json.loads(result["aliases"])
            results.append(result)
        return results
