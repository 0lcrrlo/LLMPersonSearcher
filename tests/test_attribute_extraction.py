import json
import sqlite3
from types import SimpleNamespace

from person_searcher.domain.attribute_mapping import (
    extraction_to_attributes,
    extraction_to_demographic,
)
from person_searcher.domain.models import (
    ExtractedItem,
    PersonAttribute,
    PersonDemographicAttribute,
    VisualAttributeExtraction,
)
from person_searcher.storage.sqlite import SQLiteStore


def _detection_record():
    return {
        "split": "training",
        "event_class": "gate",
        "video_id": "camera-1",
        "source_video": "camera-1.mp4",
        "frame_number": 10,
        "global_id": "person-1",
        "category": "person",
        "annotation_index": 0,
        "image_path": "frame-10.jpg",
        "x": 1,
        "y": 2,
        "width": 30,
        "height": 60,
    }


def test_ollama_extractor_attaches_crop_and_parses_structured_predictions(tmp_path):
    from person_searcher.vision.attributes import OllamaVisionAttributeExtractor

    crop = tmp_path / "person.jpg"
    crop.write_bytes(b"test image bytes")
    content = json.dumps(
        {
            "clothing": [
                {
                    "category": "upper_body",
                    "colors": ["blue"],
                    "item_type": "t_shirt",
                    "confidence": 0.91,
                }
            ],
            "accessories": [],
            "apparent_gender": "masculine",
            "gender_confidence": 0.72,
            "age_group": "adult",
            "age_confidence": 0.65,
        }
    )

    class FakeVisionClient:
        def chat(self, **kwargs):
            self.request = kwargs
            return SimpleNamespace(message=SimpleNamespace(content=content))

    client = FakeVisionClient()
    result = OllamaVisionAttributeExtractor("vision-test", client=client).extract(crop)

    assert result.clothing[0].model_dump() == {
        "category": "upper_body",
        "colors": ["blue"],
        "item_type": "t_shirt",
        "confidence": 0.91,
    }
    assert result.apparent_gender == "masculine"
    assert result.age_group == "adult"
    assert client.request["model"] == "vision-test"
    assert client.request["messages"][0]["images"] == [str(crop)]
    assert client.request["options"] == {"temperature": 0}
    assert "properties" in client.request["format"]


def test_ollama_extractor_rejects_malformed_json_without_prediction(tmp_path):
    from person_searcher.vision.attributes import OllamaVisionAttributeExtractor

    crop = tmp_path / "person.jpg"
    crop.write_bytes(b"test image bytes")

    class FakeVisionClient:
        def chat(self, **kwargs):
            return SimpleNamespace(message=SimpleNamespace(content='{"clothing": ['))

    import pytest

    with pytest.raises(ValueError, match="valid attribute JSON"):
        OllamaVisionAttributeExtractor("vision-test", client=FakeVisionClient()).extract(crop)


def test_ollama_extractor_accepts_unknown_when_no_attribute_is_clear(tmp_path):
    from person_searcher.vision.attributes import OllamaVisionAttributeExtractor

    crop = tmp_path / "person.jpg"
    crop.write_bytes(b"test image bytes")

    class FakeVisionClient:
        def chat(self, **kwargs):
            return SimpleNamespace(message=SimpleNamespace(content="{}"))

    result = OllamaVisionAttributeExtractor(
        "vision-test", client=FakeVisionClient()
    ).extract(crop)

    assert result.clothing == []
    assert result.accessories == []
    assert result.apparent_gender is None
    assert result.age_group is None


def test_attribute_migration_preserves_existing_detection_and_manual_rows(tmp_path):
    database = tmp_path / "existing.db"
    store = SQLiteStore(database)
    store.initialize()
    crop = tmp_path / "person.jpg"
    crop.write_bytes(b"existing crop")
    store.add_detection(_detection_record(), crop)
    store.add_attributes(
        [
            PersonAttribute(
                detection_id=1,
                attribute_group="clothing",
                category="upper_body",
                color="blue",
                confidence=1.0,
                source="manual",
            )
        ]
    )

    with sqlite3.connect(database) as connection:
        connection.execute("DROP TABLE person_demographic_attribute")
        connection.execute("DROP TABLE person_attribute_extraction")

    store.initialize()

    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT COUNT(*) FROM person_detection").fetchone()[0] == 1
        assert connection.execute(
            "SELECT source, color FROM person_attribute"
        ).fetchone() == ("manual", "blue")
        table_names = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
    assert "person_demographic_attribute" in table_names
    assert "person_attribute_extraction" in table_names


def test_extraction_mapping_normalizes_items_and_preserves_confidence():
    extraction = VisualAttributeExtraction(
        clothing=[
            ExtractedItem(
                category="상의",
                colors=["파란색"],
                item_type="티셔츠",
                confidence=0.93,
            )
        ],
        accessories=[
            ExtractedItem(
                category="bag",
                colors=["black"],
                item_type="backpack",
                confidence=0.81,
            )
        ],
        apparent_gender="masculine",
        gender_confidence=0.72,
        age_group="adult",
        age_confidence=0.66,
    )

    attributes = extraction_to_attributes(
        7, extraction, source="ollama-vision:test-model"
    )
    demographic = extraction_to_demographic(
        7, extraction, source="ollama-vision:test-model"
    )

    assert [attribute.model_dump() for attribute in attributes] == [
        {
            "detection_id": 7,
            "attribute_group": "clothing",
            "category": "upper_body",
            "color": "blue",
            "item_type": "t_shirt",
            "confidence": 0.93,
            "source": "ollama-vision:test-model",
        },
        {
            "detection_id": 7,
            "attribute_group": "accessories",
            "category": "bag",
            "color": "black",
            "item_type": "backpack",
            "confidence": 0.81,
            "source": "ollama-vision:test-model",
        },
    ]
    assert demographic == PersonDemographicAttribute(
        detection_id=7,
        apparent_gender="masculine",
        age_group="adult",
        gender_confidence=0.72,
        age_confidence=0.66,
        source="ollama-vision:test-model",
    )


def test_extraction_save_is_atomic_idempotent_and_source_scoped(tmp_path):
    database = tmp_path / "attributes.db"
    store = SQLiteStore(database)
    store.initialize()
    crop = tmp_path / "person.jpg"
    crop.write_bytes(b"crop")
    store.add_detection(_detection_record(), crop)

    first = PersonAttribute(
        detection_id=1,
        attribute_group="clothing",
        category="upper_body",
        color="blue",
        confidence=0.93,
        source="ollama-vision:model-a",
    )
    other_model = PersonAttribute(
        detection_id=1,
        attribute_group="clothing",
        category="upper_body",
        color="red",
        confidence=0.84,
        source="ollama-vision:model-b",
    )
    demographic = PersonDemographicAttribute(
        detection_id=1,
        apparent_gender="feminine",
        age_group="adult",
        gender_confidence=0.78,
        age_confidence=0.64,
        source="ollama-vision:model-a",
    )

    store.save_extraction(1, "ollama-vision:model-a", [first], demographic)
    store.save_extraction(1, "ollama-vision:model-b", [other_model], None)
    assert store.has_extraction(1, "ollama-vision:model-a")
    assert store.has_extraction(1, "ollama-vision:model-b")
    assert not store.has_extraction(1, "ollama-vision:model-c")

    replacement = PersonAttribute(
        detection_id=1,
        attribute_group="clothing",
        category="upper_body",
        color="green",
        confidence=0.91,
        source="ollama-vision:model-a",
    )
    store.save_extraction(
        1,
        "ollama-vision:model-a",
        [replacement],
        None,
    )

    with sqlite3.connect(database) as connection:
        rows = connection.execute(
            "SELECT source, color FROM person_attribute "
            "WHERE source LIKE 'ollama-vision:%' ORDER BY source"
        ).fetchall()
        demographic_rows = connection.execute(
            "SELECT source, apparent_gender, age_group "
            "FROM person_demographic_attribute ORDER BY source"
        ).fetchall()
    assert rows == [
        ("ollama-vision:model-a", "green"),
        ("ollama-vision:model-b", "red"),
    ]
    assert demographic_rows == []


def test_empty_successful_extraction_is_recorded_for_idempotent_skip(tmp_path):
    database = tmp_path / "empty.db"
    store = SQLiteStore(database)
    store.initialize()
    crop = tmp_path / "person.jpg"
    crop.write_bytes(b"crop")
    store.add_detection(_detection_record(), crop)

    store.save_extraction(1, "ollama-vision:model", [], None)

    assert store.has_extraction(1, "ollama-vision:model")
    with sqlite3.connect(database) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM person_attribute"
        ).fetchone()[0] == 0
