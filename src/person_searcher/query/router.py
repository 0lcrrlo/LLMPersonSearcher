import sqlite3
import time
from enum import Enum
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from person_searcher.domain.models import PersonSearchCondition
from person_searcher.storage.knowledge_dictionary import KnowledgeDictionary


class SearchRoute(str, Enum):
    STANDARD_SQL = "standard_sql"
    DICTIONARY_SQL = "dictionary_sql"
    MULTIMODAL_FALLBACK = "multimodal_fallback"


class SearchRouter:
    """Confidence-aware router for SQL and multimodal person search."""

    def __init__(
        self,
        database_path: Path,
        dictionary: Optional[KnowledgeDictionary] = None,
    ) -> None:
        self.database_path = database_path
        self.dictionary = dictionary or KnowledgeDictionary(database_path)
        self.dictionary.initialize()
        self._initialize_log()

    def _initialize_log(self) -> None:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.database_path) as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS search_router_log (
                    id INTEGER PRIMARY KEY,
                    query TEXT NOT NULL,
                    route TEXT NOT NULL,
                    unknown_terms TEXT NOT NULL,
                    resolved_terms TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    result_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                """
            )

    def route(
        self,
        query: str,
        condition: PersonSearchCondition,
        *,
        unknown_terms: Iterable[str] = (),
        resolved_terms: Iterable[Dict[str, object]] = (),
        force_multimodal: bool = False,
    ) -> SearchRoute:
        unknown = [term for term in unknown_terms if term]
        resolved = [term for term in resolved_terms if term]
        item_count = len(condition.clothing) + len(condition.accessories)

        if force_multimodal:
            return SearchRoute.MULTIMODAL_FALLBACK
        if unknown and not resolved:
            return SearchRoute.MULTIMODAL_FALLBACK
        if unknown and resolved:
            return SearchRoute.DICTIONARY_SQL
        if item_count == 0:
            return SearchRoute.MULTIMODAL_FALLBACK
        return SearchRoute.STANDARD_SQL

    def execute(
        self,
        query: str,
        route: SearchRoute,
        *,
        result_count: int,
        unknown_terms: Iterable[str] = (),
        resolved_terms: Iterable[Dict[str, object]] = (),
        latency_ms: float,
    ) -> None:
        with sqlite3.connect(self.database_path) as connection:
            connection.execute(
                """
                INSERT INTO search_router_log
                (query, route, unknown_terms, resolved_terms,
                 latency_ms, result_count)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    query,
                    route.value,
                    str(list(unknown_terms)),
                    str(list(resolved_terms)),
                    round(latency_ms, 3),
                    result_count,
                ),
            )

    def route_history(self, limit: int = 20) -> List[Dict[str, object]]:
        if limit <= 0:
            raise ValueError("limit must be greater than zero.")
        with sqlite3.connect(self.database_path) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """
                SELECT id, query, route, unknown_terms, resolved_terms,
                       latency_ms, result_count, created_at
                FROM search_router_log
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]
