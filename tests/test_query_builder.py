from pathlib import Path

from person_searcher.domain.models import ItemCondition, PersonSearchCondition
from person_searcher.domain.attribute_mapping import condition_to_attributes
from person_searcher.domain.taxonomy import normalize_condition
from person_searcher.query.builder import build_mongo_query
from person_searcher.query.ollama_parser import OllamaQueryParser
from person_searcher.evaluation.queries import generate_tracking_queries
from person_searcher.storage.few_shot import FewShotStore
from person_searcher.ingestion.annotations import AnnotationReader
from person_searcher.ingestion.attributes import load_manual_attributes
from person_searcher.ingestion.cropper import CropWriter
from person_searcher.storage.sqlite import SQLiteStore
from person_searcher.storage.detection_repository import DetectionRepository
from person_searcher.vision.yolo import detection_to_record
from person_searcher.vision.reid import (
    ColorHistogramEmbedder,
    cosine_similarity,
    rank_similar_crops,
)
from person_searcher.domain.models import FashionTermInference
from person_searcher.query.knowledge_resolver import (
    OllamaFashionTermResolver,
    UnknownFashionTermDetector,
)
from person_searcher.storage.knowledge_dictionary import KnowledgeDictionary


def test_query_uses_elem_match_for_each_item():
    condition = PersonSearchCondition(
        clothing=[
            ItemCondition(category="upper_body", colors=["blue"], item_type="t_shirt")
        ]
    )
    assert build_mongo_query(condition) == {
        "$and": [
            {
                "clothing": {
                    "$elemMatch": {
                        "category": "upper_body",
                        "color": {"$in": ["blue"]},
                        "type": "t_shirt",
                    }
                }
            }
        ]
    }


def test_taxonomy_normalizes_existing_korean_parser_output():
    condition = PersonSearchCondition(
        clothing=[ItemCondition(category="상의", colors=["파란색"], item_type="반팔티")]
    )
    normalized = normalize_condition(condition)
    assert normalized.clothing[0].model_dump() == {
        "category": "upper_body",
        "colors": ["blue"],
        "item_type": "t_shirt",
    }


def test_taxonomy_normalizes_generic_llm_item_types():
    normalized = normalize_condition(
        PersonSearchCondition(
            clothing=[
                ItemCondition(category="upper_body", item_type="shirt"),
                ItemCondition(category="lower_body", item_type="pants"),
            ]
        )
    )
    assert [item.item_type for item in normalized.clothing] == ["t_shirt", "jeans"]


def test_few_shot_store_round_trip(tmp_path):
    store = FewShotStore(tmp_path / "examples.db")
    store.initialize()
    examples = store.fetch()
    assert len(examples) == 3
    assert examples[0][1].clothing or examples[0][1].accessories


def test_generated_queries_are_reproducible():
    first = generate_tracking_queries(5, seed=7)
    assert first == generate_tracking_queries(5, seed=7)
    assert len(first) == 5


def test_ollama_parser_validates_and_normalizes_response(tmp_path):
    class FakeClient:
        def chat(self, **kwargs):
            class Message:
                content = (
                    '{"clothing":[{"category":"상의","colors":["파란색"],'
                    '"item_type":"반팔티"}],"accessories":[]}'
                )

            class Response:
                message = Message()

            return Response()

    store = FewShotStore(tmp_path / "examples.db")
    store.initialize()
    parsed = OllamaQueryParser(client=FakeClient(), examples=store).parse("파란 상의")
    assert parsed.clothing[0].category == "upper_body"
    assert parsed.clothing[0].colors == ["blue"]


def test_ollama_parser_prompt_preserves_explicit_color_terms(tmp_path):
    class FakeClient:
        def chat(self, **kwargs):
            assert "파란" in kwargs["messages"][0]["content"]
            assert "검은" in kwargs["messages"][0]["content"]

            class Message:
                content = '{"clothing":[],"accessories":[]}'

            class Response:
                message = Message()

            return Response()

    store = FewShotStore(tmp_path / "examples.db")
    store.initialize()
    OllamaQueryParser(client=FakeClient(), examples=store).parse("파란 상의")


def test_legacy_prototype_field_names_are_accepted():
    condition = PersonSearchCondition.model_validate(
        {
            "clothing": [
                {"category": "상의", "color": ["파란색"], "type": "반팔티"}
            ]
        }
    )
    assert condition.clothing[0].colors == ["파란색"]
    assert condition.clothing[0].item_type == "반팔티"


def test_event_ingestion_preserves_event_metadata_and_indexes(tmp_path):
    root = tmp_path / "Training" / "배회"
    labels = root / "[라벨]배회_1"
    images = root / "[원천]배회_1" / "1"
    labels.mkdir(parents=True)
    images.mkdir(parents=True)
    from PIL import Image

    image_name = "frame_1.jpg"
    Image.new("RGB", (100, 100), "white").save(images / image_name)
    (labels / "annotation_1.json").write_text(
        '{"file":"video-1.mp4","frames":[{"number":1,"image":"frame_1.jpg",'
        '"annotations":[{"label":{"x":10,"y":20,"width":30,"height":40},'
        '"category":{"code":"person","attributes":[]}}]}]}',
        encoding="utf-8",
    )

    record = next(AnnotationReader(root, root).records())
    assert record["split"] == "training"
    assert record["event_class"] == "배회"
    crop = CropWriter(tmp_path / "crops").write(record)
    store = SQLiteStore(tmp_path / "search.db")
    store.initialize()
    store.add_detection(record, crop)
    store.add_detection(record, crop)

    import sqlite3

    with sqlite3.connect(tmp_path / "search.db") as db:
        assert db.execute("SELECT COUNT(*) FROM person_detection").fetchone()[0] == 1
        assert db.execute(
            "SELECT event_class, split, category FROM person_detection"
        ).fetchone() == ("배회", "training", "person")

    results = DetectionRepository(tmp_path / "search.db").find(
        event_class="배회",
        category="person",
        limit=10,
    )
    assert len(results) == 1
    assert results[0]["crop_path"] == str(crop)


def test_yolo_detection_maps_to_common_record():
    record = detection_to_record(
        Path("frame_12.jpg"),
        {
            "detection_index": 2,
            "confidence": 0.91,
            "x": 10,
            "y": 20,
            "x2": 50,
            "y2": 80,
        },
        split="inference",
        event_class="loitering",
        video_id="camera-1",
        frame_number=12,
    )
    assert record["category"] == "person"
    assert record["width"] == 40
    assert record["height"] == 60
    assert record["global_id"] == "yolo:camera-1:12:2"


def test_llm_condition_maps_to_indexable_attribute_rows():
    attributes = condition_to_attributes(
        7,
        PersonSearchCondition(
            clothing=[
                ItemCondition(
                    category="상의",
                    colors=["파란색"],
                    item_type="반팔티",
                ),
                ItemCondition(
                    category="하의",
                    colors=["검은색"],
                    item_type="청바지",
                ),
            ]
        ),
        source="llm",
    )
    assert [attribute.model_dump() for attribute in attributes] == [
        {
            "detection_id": 7,
            "attribute_group": "clothing",
            "category": "upper_body",
            "color": "blue",
            "item_type": "t_shirt",
            "confidence": 1.0,
            "source": "llm",
        },
        {
            "detection_id": 7,
            "attribute_group": "clothing",
            "category": "lower_body",
            "color": "black",
            "item_type": "jeans",
            "confidence": 1.0,
            "source": "llm",
        },
    ]


def test_attributes_persist_with_detection(tmp_path):
    root = tmp_path / "Training" / "배회"
    labels = root / "[라벨]배회_1"
    images = root / "[원천]배회_1" / "1"
    labels.mkdir(parents=True)
    images.mkdir(parents=True)
    from PIL import Image

    Image.new("RGB", (100, 100), "white").save(images / "frame_1.jpg")
    (labels / "annotation_1.json").write_text(
        '{"file":"video-1.mp4","frames":[{"number":1,"image":"frame_1.jpg",'
        '"annotations":[{"label":{"x":10,"y":20,"width":30,"height":40},'
        '"category":{"code":"person","attributes":[]}}]}]}',
        encoding="utf-8",
    )
    record = next(AnnotationReader(root, root).records())
    crop = CropWriter(tmp_path / "crops").write(record)
    store = SQLiteStore(tmp_path / "search.db")
    store.initialize()
    store.add_detection(record, crop)
    detection_id = DetectionRepository(tmp_path / "search.db").find(limit=1)[0]["id"]
    store.add_attributes(
        condition_to_attributes(
            detection_id,
            PersonSearchCondition(
                clothing=[
                    ItemCondition(
                        category="upper_body",
                        colors=["blue"],
                        item_type="t_shirt",
                    )
                ]
            ),
        )
    )
    assert DetectionRepository(tmp_path / "search.db").attributes_for(detection_id)[0][
        "color"
    ] == "blue"


def test_attribute_search_requires_all_items_on_same_detection(tmp_path):
    store = SQLiteStore(tmp_path / "search.db")
    store.initialize()
    records = [
        {
            "split": "inference",
            "event_class": "test",
            "video_id": "video-1",
            "source_video": "video-1.mp4",
            "frame_number": index,
            "global_id": f"person-{index}",
            "category": "person",
            "annotation_index": 0,
            "image_path": f"frame-{index}.jpg",
            "x": 0,
            "y": 0,
            "width": 10,
            "height": 10,
        }
        for index in (1, 2)
    ]
    for record in records:
        store.add_detection(record, tmp_path / f"crop-{record['frame_number']}.jpg")

    repository = DetectionRepository(tmp_path / "search.db")
    detections = repository.find(limit=10)
    store.add_attributes(
        condition_to_attributes(
            detections[0]["id"],
            PersonSearchCondition(
                clothing=[
                    ItemCondition(category="upper_body", colors=["blue"]),
                    ItemCondition(category="lower_body", colors=["black"]),
                ]
            ),
        )
    )
    store.add_attributes(
        condition_to_attributes(
            detections[1]["id"],
            PersonSearchCondition(
                clothing=[ItemCondition(category="upper_body", colors=["blue"])]
            ),
        )
    )

    results = repository.search_attributes(
        PersonSearchCondition(
            clothing=[
                ItemCondition(category="상의", colors=["파란색"]),
                ItemCondition(category="하의", colors=["검은색"]),
            ]
        )
    )
    assert [result["id"] for result in results] == [detections[0]["id"]]


def test_attribute_search_rejects_unsupported_gender(tmp_path):
    store = SQLiteStore(tmp_path / "search.db")
    store.initialize()
    repository = DetectionRepository(tmp_path / "search.db")

    import pytest

    with pytest.raises(ValueError, match="gender"):
        repository.search_attributes(PersonSearchCondition(gender="male"))


def test_manual_attribute_json_maps_to_canonical_rows(tmp_path):
    attribute_file = tmp_path / "attributes.json"
    attribute_file.write_text(
        '[{"detection_id": 4, "confidence": 0.8, "clothing": ['
        '{"category": "상의", "colors": ["파란색"], "item_type": "반팔티"}]}]',
        encoding="utf-8",
    )

    attributes = load_manual_attributes(attribute_file)

    assert attributes[0].model_dump() == {
        "detection_id": 4,
        "attribute_group": "clothing",
        "category": "upper_body",
        "color": "blue",
        "item_type": "t_shirt",
        "confidence": 0.8,
        "source": "manual",
    }


def test_color_histogram_ranks_visually_similar_crops(tmp_path):
    from PIL import Image

    reference = tmp_path / "reference.jpg"
    similar = tmp_path / "similar.jpg"
    different = tmp_path / "different.jpg"
    Image.new("RGB", (32, 32), (220, 30, 30)).save(reference)
    Image.new("RGB", (32, 32), (210, 35, 35)).save(similar)
    Image.new("RGB", (32, 32), (30, 30, 220)).save(different)

    ranked = rank_similar_crops(
        reference,
        [
            {"id": 1, "crop_path": str(different)},
            {"id": 2, "crop_path": str(similar)},
        ],
        embedder=ColorHistogramEmbedder(),
    )

    assert ranked[0]["id"] == 2
    assert ranked[0]["similarity"] > ranked[1]["similarity"]
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == 1.0


def test_unknown_fashion_terms_are_detected_separately(tmp_path):
    dictionary = KnowledgeDictionary(tmp_path / "knowledge.db")
    dictionary.initialize()
    detector = UnknownFashionTermDetector(dictionary.known_terms())

    assert detector.detect("파란 반팔티를 입은 사람 찾아줘") == []
    assert detector.detect("크롭톱과 버뮤다 팬츠를 입은 사람 찾아줘") == [
        "크롭톱",
        "버뮤다 팬츠",
    ]


def test_low_confidence_inference_is_rejected(tmp_path):
    dictionary = KnowledgeDictionary(tmp_path / "knowledge.db")
    dictionary.initialize()
    inference = FashionTermInference(
        term="크롭톱",
        canonical_name="crop_top",
        category="upper_body",
        confidence=0.65,
        aliases=["크롭톱", "crop top"],
    )

    result = dictionary.add_inferred(inference, threshold=0.9)

    assert result["learning_status"] == "rejected"
    assert dictionary.resolve("크롭톱") is None


def test_verified_inference_is_cached_after_first_ollama_call(tmp_path):
    dictionary = KnowledgeDictionary(tmp_path / "knowledge.db")
    dictionary.initialize()

    class FakeClient:
        def __init__(self):
            self.call_count = 0

        def chat(self, **kwargs):
            self.call_count += 1

            class Message:
                content = (
                    '{"term":"크롭톱","canonical_name":"crop_top",'
                    '"category":"upper_body","confidence":0.96,'
                    '"aliases":["크롭톱","crop top"]}'
                )

            class Response:
                message = Message()

            return Response()

    fake = FakeClient()
    resolver = OllamaFashionTermResolver(
        dictionary,
        threshold=0.9,
        client=fake,
    )

    first = resolver.resolve("크롭톱")
    second = resolver.resolve("크롭톱")

    assert first["learning_status"] == "verified"
    assert first["cache_hit"] is False
    assert second["cache_hit"] is True
    assert fake.call_count == 1


def test_dictionary_evaluation_metrics_separate_precision_and_wrong_learning():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "evaluate_knowledge_dictionary",
        Path("scripts/evaluate_knowledge_dictionary.py"),
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    expected = [
        {"canonical_name": "crop_top", "category": "upper_body"},
        {"canonical_name": "bermuda_shorts", "category": "lower_body"},
    ]
    predicted = [
        {
            "canonical_name": "crop_top",
            "category": "upper_body",
            "learning_status": "verified",
        },
        {
            "canonical_name": "top",
            "category": "upper_body",
            "learning_status": "verified",
        },
    ]

    metrics = module.mapping_metrics(expected, predicted)

    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["wrong_learning"] == 1


def test_pending_evidence_promotes_to_verified(tmp_path):
    dictionary = KnowledgeDictionary(tmp_path / "knowledge.db")
    dictionary.initialize()
    inference = FashionTermInference(
        term="슬림핏 바지",
        canonical_name="slim_fit pants",
        category="lower_body",
        confidence=0.75,
        aliases=["슬림핏 바지", "slim fit pants"],
    )

    first = dictionary.add_inferred(
        inference,
        threshold=0.9,
        pending_threshold=0.7,
        pending_evidence_count=2,
    )
    second = dictionary.add_inferred(
        inference,
        threshold=0.9,
        pending_threshold=0.7,
        pending_evidence_count=2,
    )

    assert first["learning_status"] == "pending"
    assert second["learning_status"] == "verified"
    assert dictionary.resolve("슬림핏 바지") is not None


def test_manual_update_normalizes_aliases_and_rollback(tmp_path):
    dictionary = KnowledgeDictionary(tmp_path / "knowledge.db")
    dictionary.initialize()

    updated = dictionary.update_mapping(
        "버뮤다 팬츠",
        canonical_name="Bermuda Shorts",
        category="lower_body",
        aliases=["Bermuda pants"],
    )
    assert updated["canonical_name"] == "bermuda_shorts"
    assert "Bermuda pants" in updated["aliases"]
    assert dictionary.resolve("버뮤다 팬츠") is not None

    assert dictionary.rollback("버뮤다 팬츠") is True
    assert dictionary.resolve("버뮤다 팬츠") is None
