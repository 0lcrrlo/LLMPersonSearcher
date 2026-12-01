import sqlite3
from pathlib import Path

from person_searcher.domain.models import ItemCondition, PersonSearchCondition
from person_searcher.query.router import SearchRoute, SearchRouter
from person_searcher.query.translation import translate_fashion_query
from person_searcher.vision.multimodal import (
    EmbeddingCache,
    hybrid_score,
    rank_multimodal,
    TextImageEmbedder,
)


class FakeEmbedder(TextImageEmbedder):
    def embed_text(self, text: str):
        return [1.0, 0.0]

    def embed_image(self, image_path: Path):
        return [1.0, 0.0] if "one" in image_path.name else [0.0, 1.0]


def test_router_selects_standard_sql(tmp_path):
    router = SearchRouter(tmp_path / "router.db")
    route = router.route(
        "파란 상의를 입은 사람",
        PersonSearchCondition(
            clothing=[
                ItemCondition(category="upper_body", colors=["blue"])
            ]
        ),
    )
    assert route is SearchRoute.STANDARD_SQL


def test_router_selects_dictionary_sql(tmp_path):
    router = SearchRouter(tmp_path / "router.db")
    route = router.route(
        "크롭톱을 입은 사람",
        PersonSearchCondition(
            clothing=[
                ItemCondition(category="upper_body", item_type="crop_top")
            ]
        ),
        unknown_terms=["크롭톱"],
        resolved_terms=[{"canonical_name": "crop_top"}],
    )
    assert route is SearchRoute.DICTIONARY_SQL


def test_router_selects_multimodal_for_ambiguous_query(tmp_path):
    router = SearchRouter(tmp_path / "router.db")
    route = router.route(
        "어두운 분위기의 사람",
        PersonSearchCondition(),
    )
    assert route is SearchRoute.MULTIMODAL_FALLBACK


def test_router_logs_route_history(tmp_path):
    router = SearchRouter(tmp_path / "router.db")
    route = router.route(
        "파란 상의를 입은 사람",
        PersonSearchCondition(
            clothing=[
                ItemCondition(category="upper_body", colors=["blue"])
            ]
        ),
    )
    router.execute(
        "파란 상의를 입은 사람",
        route,
        result_count=3,
        latency_ms=12.5,
    )
    history = router.route_history()
    assert history[0]["route"] == "standard_sql"
    assert history[0]["result_count"] == 3


def test_translation_preprocessor_maps_korean_fashion_terms():
    translated = translate_fashion_query(
        "크롭톱과 버뮤다 팬츠를 입은 파란 상의 사람 찾아줘"
    )
    assert "cropped top" in translated
    assert "bermuda shorts" in translated
    assert "blue upper body" in translated


def test_clip_ranker_uses_cache_and_cosine(tmp_path):
    database = tmp_path / "cache.db"
    cache = EmbeddingCache(database)
    cache.initialize()
    candidates = [
        {"id": 1, "crop_path": str(tmp_path / "one.jpg")},
        {"id": 2, "crop_path": str(tmp_path / "two.jpg")},
    ]

    ranked = rank_multimodal(
        "blue cropped top",
        candidates,
        FakeEmbedder(),
        cache,
    )

    assert ranked[0]["id"] == 1
    assert ranked[0]["multimodal_similarity"] == 1.0
    with sqlite3.connect(database) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM crop_embedding"
        ).fetchone()[0] == 2


def test_hybrid_score_favors_exact_schema_and_vision_evidence():
    exact = hybrid_score(
        sql_exact_match=True,
        multimodal_similarity=0.8,
        reid_similarity=0.7,
    )
    fallback = hybrid_score(
        sql_exact_match=False,
        multimodal_similarity=0.8,
        reid_similarity=0.7,
    )
    assert exact > fallback
    assert 0.0 <= fallback <= 1.0
