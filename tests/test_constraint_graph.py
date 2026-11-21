import json
import sqlite3
from types import SimpleNamespace

import pytest

from person_searcher.domain.constraint_graph import ConstraintGraph, ItemNode, Relation
from person_searcher.domain.fashion_graph import FashionConceptGraph
from person_searcher.query.graph_parser import OllamaGraphParser
from person_searcher.query.hedge import analyze_span, split_clauses
from person_searcher.query.term_decomposer import TermDecomposer
from person_searcher.retrieval import EdgeRoute, ExecutorConfig, GraphSearchExecutor
from person_searcher.storage.term_store import TermDecompositionStore


class FakeClient:
    """Returns queued JSON payloads in order and records each call."""

    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        payload = self.payloads.pop(0) if len(self.payloads) > 1 else self.payloads[0]
        content = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
        return SimpleNamespace(message=SimpleNamespace(content=content))


# --------------------------------------------------------------------- hedge
@pytest.mark.parametrize(
    "text, level, polarity",
    [
        ("검은 바지를 입은 사람", "plain", "positive"),
        ("아마 남색 패딩이었던 것 같은데", "probable", "positive"),
        ("검정일 수도 있어요", "possible", "positive"),
        ("확실하지 않지만 흰 셔츠", "possible", "positive"),
        ("분명 빨간 모자였어요", "certain", "positive"),
        ("모자는 안 썼고", "plain", "negative"),
        ("가방은 메지 않았어요", "plain", "negative"),
        ("가방은 기억이 안 나요", "plain", "unknown"),
    ],
)
def test_analyze_span_levels(text, level, polarity):
    analysis = analyze_span(text)
    assert analysis.level == level
    assert analysis.polarity == polarity


def test_split_clauses_separates_items():
    clauses = split_clauses("모자는 안 썼고 아마 흰 셔츠를 입은 것 같아요")
    assert clauses[0] == "모자는 안 썼고"
    assert "흰 셔츠" in clauses[1]


# ------------------------------------------------------------- concept graph
def test_relaxation_chain_walks_is_a():
    graph = FashionConceptGraph()
    assert graph.relaxation_chain("padded_coat") == ["padded_coat", "coat", ""]
    assert graph.relaxation_chain("jeans") == ["jeans", "pants", ""]
    assert "jeans" in graph.descendants_and_self("pants")


def test_head_noun_consistency_detects_wrong_category():
    graph = FashionConceptGraph()
    assert graph.head_noun("롱패딩").item_type == "padded_coat"
    assert graph.head_consistency("니트 스웨터", "upper_body") is True
    assert graph.head_consistency("버뮤다 팬츠", "upper_body") is False
    assert graph.head_consistency("보디수트", "upper_body") is None


# ---------------------------------------------------------------- decomposer
def _decomposition(category, base_type, modifiers=(), confidence=0.97, term="롱패딩"):
    return {
        "term": term,
        "category": category,
        "base_type": base_type,
        "modifiers": list(modifiers),
        "clip_prompt": "long puffer coat",
        "confidence": confidence,
    }


def test_decomposer_verifies_consistent_majority(tmp_path):
    client = FakeClient([_decomposition("outerwear", "padded_coat", ["long"])])
    decomposer = TermDecomposer(
        TermDecompositionStore(tmp_path / "t.db"), samples=3, client=client
    )
    resolved = decomposer.resolve("롱패딩")
    assert resolved.learning_status == "verified"
    assert resolved.base_type == "padded_coat"
    assert resolved.modifiers == ["long"]
    assert resolved.knowledge_certainty == 1.0
    assert resolved.details["head_check"] == "consistent"
    # Adaptive self-consistency: two agreeing votes are enough.
    assert len(client.calls) == 2

    cached = decomposer.resolve("롱패딩")
    assert cached.cache_hit is True
    assert len(client.calls) == 2


def test_verify_only_rejects_head_noun_conflict_despite_high_llm_confidence(tmp_path):
    # LLM is confident (0.99) but maps a 팬츠 compound to upper_body.
    client = FakeClient([_decomposition("upper_body", "t_shirt", confidence=0.99, term="버뮤다 팬츠")])
    decomposer = TermDecomposer(
        TermDecompositionStore(tmp_path / "t.db"), samples=3, anchor_head=False, client=client
    )
    resolved = decomposer.resolve("버뮤다 팬츠")
    assert resolved.details["head_check"] == "conflict"
    assert resolved.learning_status == "rejected"
    assert resolved.details["verbalized_confidence"] == 0.99


def test_head_anchoring_corrects_contradicting_llm_answer(tmp_path):
    client = FakeClient([_decomposition("upper_body", "t_shirt", confidence=0.99, term="버뮤다 팬츠")])
    decomposer = TermDecomposer(TermDecompositionStore(tmp_path / "t.db"), client=client)
    resolved = decomposer.resolve("버뮤다 팬츠")
    assert resolved.details["head_check"] == "corrected"
    assert (resolved.category, resolved.base_type) == ("lower_body", "pants")
    assert resolved.knowledge_certainty == 0.9


def test_head_anchoring_accepts_confident_refinement_under_head():
    decomposer = TermDecomposer.__new__(TermDecomposer)
    decomposer.graph = FashionConceptGraph()
    decomposer.anchor_head, decomposer.head_prior = True, 0.9
    decomposer.verify_threshold, decomposer.pending_threshold = 0.8, 0.5
    refined = decomposer.aggregate(
        "스키니 팬츠", [_decomposition("lower_body", "jeans", term="스키니 팬츠")] * 3
    )
    assert refined["head_check"] == "refined" and refined["base_type"] == "jeans"
    unsure = decomposer.aggregate(
        "스키니 팬츠",
        [_decomposition("lower_body", "jeans"), _decomposition("lower_body", "leggings"),
         _decomposition("lower_body", "jeans")],
    )
    # 2/3 agreement is not enough to go below the head: fall back to pants.
    assert unsure["head_check"] == "corrected" and unsure["base_type"] == "pants"


def test_decomposer_pending_term_accumulates_votes(tmp_path):
    client = FakeClient(
        [
            _decomposition("upper_body", "t_shirt", term="보디수트"),
            _decomposition("upper_body", "t_shirt", term="보디수트"),
            _decomposition("outerwear", "jacket", term="보디수트"),
            _decomposition("upper_body", "t_shirt", term="보디수트"),
        ]
    )
    decomposer = TermDecomposer(
        TermDecompositionStore(tmp_path / "t.db"), samples=3, early_stop=False, client=client
    )
    first = decomposer.resolve("보디수트")
    # agreement 2/3 x unverifiable head 0.85 = 0.567 -> pending
    assert first.learning_status == "pending"
    second = decomposer.resolve("보디수트")
    assert second.llm_calls == 1
    assert second.details["votes"] == 4
    assert second.knowledge_certainty > first.knowledge_certainty


def test_decomposer_uses_lexicon_without_llm(tmp_path):
    client = FakeClient([_decomposition("outerwear", "coat")])
    decomposer = TermDecomposer(TermDecompositionStore(tmp_path / "t.db"), client=client)
    resolved = decomposer.resolve("청바지")
    assert resolved.source == "lexicon"
    assert resolved.base_type == "jeans"
    assert client.calls == []


# -------------------------------------------------------------------- parser
def test_parser_fuses_rule_and_llm_certainty():
    llm_payload = {
        "items": [
            {"surface": "패딩", "category": "outerwear", "item_type": "padded_coat",
             "colors": ["navy", "black"], "polarity": "positive", "certainty": "plain",
             "evidence": "아마 남색 패딩이었던 것 같은데 검정일 수도", "worn_inside": ""},
            {"surface": "모자", "category": "hat", "item_type": "hat", "colors": [],
             "polarity": "positive", "certainty": "plain",
             "evidence": "모자는 안 썼고", "worn_inside": ""},
            {"surface": "가방", "category": "bag", "item_type": "bag", "colors": [],
             "polarity": "positive", "certainty": "plain",
             "evidence": "가방은 기억 안 나요", "worn_inside": ""},
        ]
    }
    query = "아마 남색 패딩이었던 것 같은데 검정일 수도 있어요, 모자는 안 썼고 가방은 기억 안 나요"
    parser = OllamaGraphParser(client=FakeClient([llm_payload]), fusion="symmetric")
    graph, trace = parser.parse_with_trace(query)
    padding, hat, bag = graph.items
    assert padding.speaker_certainty == 0.4  # rule found "일 수도" -> possible
    assert padding.knowledge_certainty == 1.0  # 패딩 is in the fixed lexicon
    assert hat.speaker_certainty <= 0.6 and "polarity_conflict" in hat.notes
    assert bag.polarity == "unknown"
    # The LLM-only view keeps the unfused values for ablation.
    assert trace.llm_only_graph.items[0].speaker_certainty == 0.9

    # Asymmetric (default): rules only add hedge evidence; polarity stays the LLM's.
    graph = OllamaGraphParser(client=FakeClient([llm_payload])).parse(query)
    padding, hat, bag = graph.items
    assert padding.speaker_certainty == 0.4
    assert hat.polarity == "positive" and "polarity_disagreement_ignored" in hat.notes
    assert hat.speaker_certainty == 0.9 and bag.polarity == "positive"


def test_parser_resolves_unknown_term_through_decomposer(tmp_path):
    llm_payload = {
        "items": [
            {"surface": "검은 롱패딩", "category": "outerwear", "item_type": "coat",
             "colors": ["black"], "polarity": "positive", "certainty": "plain",
             "evidence": "검은 롱패딩", "worn_inside": ""}
        ]
    }
    decomposer = TermDecomposer(
        TermDecompositionStore(tmp_path / "t.db"),
        samples=1,
        client=FakeClient([_decomposition("outerwear", "padded_coat", ["long"])]),
    )
    parser = OllamaGraphParser(client=FakeClient([llm_payload]), decomposer=decomposer)
    graph = parser.parse("검은 롱패딩 입은 사람")
    item = graph.items[0]
    assert item.surface == "롱패딩"
    assert item.item_type == "padded_coat"
    assert item.modifiers == ["long"]
    assert item.knowledge_certainty == 1.0


def test_parser_rejects_invalid_json():
    parser = OllamaGraphParser(client=FakeClient(["not json"]))
    with pytest.raises(ValueError):
        parser.parse("검은 바지")


# ------------------------------------------------------------------ executor
def _gallery(path):
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE person_detection (
            id INTEGER PRIMARY KEY, video_id TEXT, frame_number INTEGER,
            category TEXT, crop_path TEXT);
        CREATE TABLE person_attribute (
            id INTEGER PRIMARY KEY, detection_id INTEGER, attribute_group TEXT,
            category TEXT, color TEXT, item_type TEXT, confidence REAL, source TEXT);
        """
    )
    people = {
        1: [("outerwear", "black", "padded_coat", 0.9), ("lower_body", "blue", "jeans", 0.9)],
        2: [("outerwear", "navy", "padded_coat", 0.9), ("lower_body", "black", "pants", 0.9),
            ("hat", "red", "hat", 0.9)],
        3: [("upper_body", "white", "shirt", 0.9), ("lower_body", "black", "skirt", 0.9)],
    }
    for detection_id, rows in people.items():
        connection.execute(
            "INSERT INTO person_detection VALUES (?, 'v', ?, 'person', ?)",
            (detection_id, detection_id, f"{detection_id}.jpg"),
        )
        for category, color, item_type, confidence in rows:
            connection.execute(
                "INSERT INTO person_attribute (detection_id, attribute_group, category, "
                "color, item_type, confidence, source) VALUES (?, 'clothing', ?, ?, ?, ?, 'test')",
                (detection_id, category, color, item_type, confidence),
            )
    connection.commit()
    connection.close()


def _item(node_id, category, item_type="", colors=(), polarity="positive", c_s=0.9, c_k=1.0):
    group = "accessories" if category in {"bag", "hat", "shoes"} else "clothing"
    return ItemNode(
        node_id=node_id, group=group, category=category, item_type=item_type,
        colors=list(colors), polarity=polarity, speaker_certainty=c_s, knowledge_certainty=c_k,
    )


def test_hedged_wrong_color_is_soft_and_keeps_target(tmp_path):
    db = tmp_path / "g.db"
    _gallery(db)
    # Witness: "아마 남색 패딩" but the target (id 1) actually wore black.
    graph = ConstraintGraph(items=[
        _item("i0", "outerwear", "padded_coat", ["navy"], c_s=0.6),
        _item("i1", "lower_body", "jeans", ["blue"]),
    ])
    legacy = GraphSearchExecutor(db, config=ExecutorConfig(legacy_all_hard=True, use_relaxation=False))
    assert legacy.search(graph).results == []

    outcome = GraphSearchExecutor(db).search(graph)
    routes = {edge.item.node_id: edge.route for edge in outcome.plan}
    assert routes == {"i0": EdgeRoute.SOFT_SCORE, "i1": EdgeRoute.HARD_FILTER}
    assert outcome.results[0]["id"] == 1


def test_negative_edge_excludes_candidates(tmp_path):
    db = tmp_path / "g.db"
    _gallery(db)
    graph = ConstraintGraph(items=[
        _item("i0", "outerwear", "padded_coat"),
        _item("i1", "hat", "hat", polarity="negative"),
    ])
    outcome = GraphSearchExecutor(db).search(graph)
    ids = [row["id"] for row in outcome.results]
    # Person 2 wears a hat -> excluded.  Person 3 (upper-body shirt) stays a
    # candidate because types no longer filter, but ranks below the match.
    assert 2 not in ids
    assert ids[0] == 1


def test_unknown_edge_is_ignored_and_inner_layer_is_soft(tmp_path):
    db = tmp_path / "g.db"
    _gallery(db)
    graph = ConstraintGraph(
        items=[
            _item("i0", "outerwear", "padded_coat"),
            _item("i1", "upper_body", "shirt", ["white"]),
            _item("i2", "bag", "bag", polarity="unknown"),
        ],
        relations=[Relation(source="i0", target="i1")],
    )
    plan = {edge.item.node_id: edge.route for edge in GraphSearchExecutor(db).plan(graph)}
    assert plan["i1"] is EdgeRoute.SOFT_SCORE
    assert plan["i2"] is EdgeRoute.IGNORED


def test_relaxation_walks_up_is_a_before_dropping_constraint(tmp_path):
    db = tmp_path / "g.db"
    _gallery(db)
    # Nobody has an anorak; is-a relaxation anorak -> jacket -> outerwear.
    graph = ConstraintGraph(items=[_item("i0", "outerwear", "anorak", ["navy"])])
    outcome = GraphSearchExecutor(db, config=ExecutorConfig(type_in_filter=True)).search(graph)
    assert outcome.relaxation_steps[0].startswith("i0: is_a relax anorak -> jacket")
    assert [row["id"] for row in outcome.results] == [2]


def test_perception_aware_filter_keeps_low_confidence_contradiction(tmp_path):
    db = tmp_path / "g.db"
    _gallery(db)
    connection = sqlite3.connect(db)
    # The extractor saw person 3's skirt as gray, but only with c_p = 0.4.
    connection.execute(
        "UPDATE person_attribute SET color='gray', confidence=0.4 "
        "WHERE detection_id=3 AND category='lower_body'"
    )
    connection.commit()
    connection.close()
    graph = ConstraintGraph(items=[_item("i0", "lower_body", "skirt", ["black"])])

    kept = GraphSearchExecutor(db).search(graph)
    assert 3 in [row["id"] for row in kept.results]

    strict = GraphSearchExecutor(
        db, config=ExecutorConfig(use_perception=False, use_relaxation=False, type_in_filter=True)
    ).search(graph)
    assert strict.results == []


def test_type_disagreement_no_longer_excludes_target(tmp_path):
    db = tmp_path / "g.db"
    _gallery(db)
    connection = sqlite3.connect(db)
    # The extractor called person 2's padded coat a "coat" (confidently).
    connection.execute(
        "UPDATE person_attribute SET item_type='coat' WHERE detection_id=2 AND category='outerwear'"
    )
    connection.commit()
    connection.close()
    graph = ConstraintGraph(items=[_item("i0", "outerwear", "padded_coat", ["navy"])])

    default = GraphSearchExecutor(db).search(graph)
    assert default.results[0]["id"] == 2
    assert default.results[0]["explanation"][0]["match"] < 0.9  # partial type credit

    typed = GraphSearchExecutor(
        db, config=ExecutorConfig(type_in_filter=True, use_relaxation=False)
    ).search(graph)
    assert typed.results == []


def test_subtype_only_negation_is_a_penalty_not_an_exclusion(tmp_path):
    db = tmp_path / "g.db"
    _gallery(db)
    graph = ConstraintGraph(items=[
        _item("i0", "lower_body", colors=["black"]),
        _item("i1", "lower_body", "skirt", polarity="negative"),
    ])
    outcome = GraphSearchExecutor(db).search(graph)
    routes = {edge.item.node_id: edge.route for edge in outcome.plan}
    assert routes["i1"] is EdgeRoute.NEGATIVE_PENALTY
    ids = [row["id"] for row in outcome.results]
    assert ids.index(2) < ids.index(3)  # black pants above black skirt


class _NameEmbedder:
    """Text always [1, 0]; image 3.jpg looks most like the text."""

    def embed_text(self, text):
        return [1.0, 0.0]

    def embed_image(self, path):
        return {"1.jpg": [0.0, 1.0], "2.jpg": [0.5, 0.5], "3.jpg": [1.0, 0.0]}[path.name]


def test_clip_tiebreak_orders_only_equal_attribute_scores(tmp_path):
    from person_searcher.vision.multimodal import EmbeddingCache

    db = tmp_path / "g.db"
    _gallery(db)
    cache = EmbeddingCache(db)
    cache.initialize()
    # Persons 2 and 3 both wear black lower garments -> tied attribute score.
    graph = ConstraintGraph(items=[_item("i0", "lower_body", colors=["black"])])
    tiebreak = GraphSearchExecutor(
        db, config=ExecutorConfig(clip_mode="tiebreak"), embedder=_NameEmbedder(), embedding_cache=cache
    ).search(graph)
    ids = [row["id"] for row in tiebreak.results]
    assert ids[:2] == [3, 2]  # tie broken by CLIP
    assert "black pants" in tiebreak.clip_prompt
    assert tiebreak.results[0]["attribute_score"] == tiebreak.results[1]["attribute_score"]


def test_clip_modifiers_mode_skips_plain_queries(tmp_path):
    db = tmp_path / "g.db"
    _gallery(db)
    graph = ConstraintGraph(items=[_item("i0", "lower_body", colors=["black"])])
    outcome = GraphSearchExecutor(db, embedder=_NameEmbedder()).search(graph)
    assert outcome.clip_prompt == ""
