"""Apparent gender / age-group cues: lexicon, parser, extractor, executor, storage."""

import json
import sqlite3
from types import SimpleNamespace

import pytest
from PIL import Image

from person_searcher.domain.constraint_graph import ConstraintGraph, ItemNode
from person_searcher.domain.fashion_graph import FashionConceptGraph
from person_searcher.domain.models import PersonAttribute
from person_searcher.query.graph_parser import OllamaGraphParser
from person_searcher.query.person_cues import find_person_cues
from person_searcher.retrieval import ExecutorConfig, GraphSearchExecutor
from person_searcher.retrieval.graph_executor import person_subject
from person_searcher.storage.sqlite import SQLiteStore
from person_searcher.vision.vlm_attributes import VLMPersonExtractor


class FakeClient:
    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        payload = self.payloads.pop(0) if len(self.payloads) > 1 else self.payloads[0]
        content = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
        return SimpleNamespace(message=SimpleNamespace(content=content))


def _cues(query):
    return [(cue.category, cue.value) for cue in find_person_cues(query)]


# ------------------------------------------------------------------ lexicon
@pytest.mark.parametrize("query, expected", [
    ("40대 남자", [("age_group", "middle_aged"), ("gender", "male")]),
    ("젊은 여자였어요", [("age_group", "young_adult"), ("gender", "female")]),
    ("할머니 같았어요", [("gender", "female"), ("age_group", "older")]),
    ("아이보리 코트", []),  # colour word, not a child
    ("70대쯤", [("age_group", "older")]),
])
def test_person_lexicon(query, expected):
    assert _cues(query) == expected


# ------------------------------------------------------------------- parser
def _payload(person=None, items=()):
    return {"person": person or {"gender": "", "age_group": "", "certainty": "plain", "evidence": ""},
            "items": list(items)}


COAT = {"surface": "코트", "category": "outerwear", "item_type": "coat", "colors": ["black"],
        "polarity": "positive", "certainty": "plain", "evidence": "검은 코트", "worn_inside": ""}


def test_parser_reads_person_from_llm_and_hedge_lowers_certainty():
    query = "40대쯤 남자 같았고 검은 코트 입었어요"
    person = {"gender": "male", "age_group": "middle_aged", "certainty": "plain", "evidence": "40대쯤 남자 같았고"}
    graph = OllamaGraphParser(client=FakeClient([_payload(person, [COAT])])).parse(query)
    nodes = {item.category: item for item in graph.items}
    assert nodes["gender"].item_type == "male" and nodes["gender"].group == "person"
    assert nodes["age_group"].item_type == "middle_aged"
    assert nodes["gender"].speaker_certainty == pytest.approx(0.6)  # "같았고" hedge
    assert nodes["outerwear"].item_type == "coat"


def test_parser_fills_person_from_lexicon_when_llm_misses_it():
    query = "20대 여자, 검은 코트"
    graph, trace = OllamaGraphParser(client=FakeClient([_payload(items=[COAT])])).parse_with_trace(query)
    nodes = {item.category: item for item in graph.items}
    assert nodes["gender"].item_type == "female"
    assert nodes["age_group"].item_type == "young_adult"
    assert "person:lexicon_fill" in nodes["gender"].notes
    assert {item.category for item in trace.llm_only_graph.items} == {"outerwear"}


def test_parser_reads_negated_gender_as_negative():
    graph = OllamaGraphParser(client=FakeClient([_payload(items=[COAT])])).parse("여자는 아니고, 검은 코트")
    node = next(item for item in graph.items if item.category == "gender")
    assert (node.item_type, node.polarity) == ("female", "negative")


def test_parser_without_person_words_adds_no_person_node():
    graph = OllamaGraphParser(client=FakeClient([_payload(items=[COAT])])).parse("검은 코트")
    assert [item.category for item in graph.items] == ["outerwear"]


# ---------------------------------------------------------------- extractor
@pytest.fixture
def crop(tmp_path):
    path = tmp_path / "crop.jpg"
    Image.new("RGB", (120, 300), (20, 20, 20)).save(path)
    return path


def test_person_extractor_rows_and_agreement(crop):
    answers = [{"apparent_gender": "female", "age_group": "teen"},
               {"apparent_gender": "female", "age_group": "young_adult"},
               {"apparent_gender": "female", "age_group": "teen"}]
    details = VLMPersonExtractor(client=FakeClient(answers)).extract_with_details(5, crop)
    rows = {(a.attribute_group, a.category, a.item_type, a.confidence) for a in details.attributes}
    assert rows == {("person", "gender", "female", 1.0), ("person", "age_group", "teen", 0.6667)}
    assert all(a.source == "vlm-person:qwen2.5vl:3b" for a in details.attributes)


def test_person_extractor_skips_unknown(crop):
    answer = {"apparent_gender": "unknown", "age_group": "unknown"}
    assert VLMPersonExtractor(client=FakeClient([answer])).extract(5, crop) == []


# ----------------------------------------------------------------- executor
def _gallery(path):
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE person_detection (id INTEGER PRIMARY KEY, video_id TEXT, frame_number INTEGER,
            category TEXT, crop_path TEXT);
        CREATE TABLE person_attribute (id INTEGER PRIMARY KEY, detection_id INTEGER, attribute_group TEXT,
            category TEXT, color TEXT, item_type TEXT, confidence REAL, source TEXT);
        """
    )
    people = {  # same black coat; only the person differs
        1: [("clothing", "outerwear", "black", "coat"), ("person", "gender", None, "male"),
            ("person", "age_group", None, "middle_aged")],
        2: [("clothing", "outerwear", "black", "coat"), ("person", "gender", None, "female"),
            ("person", "age_group", None, "young_adult")],
        3: [("clothing", "outerwear", "black", "coat")],  # person not read
    }
    for detection_id, rows in people.items():
        connection.execute("INSERT INTO person_detection VALUES (?, 'v', ?, 'person', ?)",
                           (detection_id, detection_id, f"{detection_id}.jpg"))
        for group, category, color, item_type in rows:
            connection.execute(
                "INSERT INTO person_attribute (detection_id, attribute_group, category, color, item_type, "
                "confidence, source) VALUES (?, ?, ?, ?, ?, 0.9, 'test')",
                (detection_id, group, category, color, item_type))
    connection.commit()
    connection.close()


def _node(node_id, category, item_type, colors=()):
    group = "person" if category in {"gender", "age_group"} else "clothing"
    return ItemNode(node_id=node_id, group=group, category=category, item_type=item_type, colors=list(colors))


def test_person_cue_breaks_clothing_tie_and_unread_person_keeps_prior(tmp_path):
    db = tmp_path / "g.db"
    _gallery(db)
    graph = ConstraintGraph(items=[_node("i0", "outerwear", "coat", ["black"]),
                                   _node("p_gender", "gender", "female"),
                                   _node("p_age_group", "age_group", "young_adult")])
    executor = GraphSearchExecutor(db, config=ExecutorConfig(hard_threshold=9.0, unknown_as_prior=True))
    order = [row["id"] for row in executor.search(graph).results]
    assert order == [2, 3, 1]  # unread person (3) sits between match and mismatch


def test_adjacent_age_group_gets_partial_credit():
    graph = FashionConceptGraph()
    assert graph.type_similarity("young_adult", "middle_aged") == 0.5
    assert graph.type_similarity("young_adult", "older") == 0.0
    assert graph.type_similarity("female", "male") == 0.0


def test_person_subject_for_clip_prompt():
    assert person_subject([_node("a", "gender", "male"), _node("b", "age_group", "middle_aged")]) == "middle-aged man"
    assert person_subject([_node("a", "gender", "female"), _node("b", "age_group", "child")]) == "girl"
    assert person_subject([]) == "person"


# ------------------------------------------------------------------ storage
def test_old_database_is_migrated_to_allow_person_rows(tmp_path):
    db = tmp_path / "old.db"
    with sqlite3.connect(db) as connection:
        connection.executescript(
            """
            CREATE TABLE person_attribute (
                id INTEGER PRIMARY KEY, detection_id INTEGER NOT NULL,
                attribute_group TEXT NOT NULL CHECK (attribute_group IN ('clothing', 'accessories')),
                category TEXT NOT NULL, color TEXT, item_type TEXT,
                confidence REAL CHECK (confidence IS NULL OR (confidence >= 0 AND confidence <= 1)),
                source TEXT NOT NULL,
                UNIQUE (detection_id, attribute_group, category, color, item_type, source));
            INSERT INTO person_attribute (detection_id, attribute_group, category, color, item_type, confidence, source)
                VALUES (1, 'clothing', 'outerwear', 'black', 'coat', 0.9, 'vlm');
            """
        )
    store = SQLiteStore(db)
    store.initialize()
    store.add_attributes([PersonAttribute(detection_id=1, attribute_group="person", category="gender",
                                          item_type="male", confidence=1.0, source="vlm-person")])
    with sqlite3.connect(db) as connection:
        rows = connection.execute("SELECT attribute_group, category FROM person_attribute ORDER BY id").fetchall()
    assert rows == [("clothing", "outerwear"), ("person", "gender")]


def test_confusion_calibration_scores_by_posterior(tmp_path):
    from person_searcher.retrieval.calibration import ConfusionCalibration

    ages = ["young_adult", "middle_aged"]
    # the camera says middle_aged for 8 young adults and 2 middle-aged people
    observations = [("age_group", "middle_aged", 1.0, "young_adult")] * 8 + \
                   [("age_group", "middle_aged", 1.0, "middle_aged")] * 2
    confusion = ConfusionCalibration.fit(observations, {"age_group": ages}, min_count=5)
    posterior = confusion.posterior("age_group", "middle_aged", 1.0)
    assert posterior["young_adult"] == pytest.approx(9 / 12)
    assert confusion.posterior("age_group", "teen", 1.0) is None  # unseen reading

    db = tmp_path / "g.db"
    _gallery(db)  # person 1 read middle_aged, person 2 read young_adult
    graph = ConstraintGraph(items=[_node("p", "age_group", "young_adult")])
    config = dict(hard_threshold=9.0, unknown_as_prior=True, perception_confusion=confusion)
    executor = GraphSearchExecutor(db, config=ExecutorConfig(**config))
    rows = executor._attributes_for([1])[1]
    edge = executor.plan(graph)[0]
    assert executor._expected_match(edge, rows) == pytest.approx(9 / 12 + 0.5 * 3 / 12)
