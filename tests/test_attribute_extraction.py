import json
import sqlite3
from types import SimpleNamespace

import pytest
from PIL import Image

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


def _seed_extraction_database(tmp_path):
    database = tmp_path / "batch.db"
    store = SQLiteStore(database)
    store.initialize()
    for detection_id, video_id in ((1, "camera-a"), (2, "camera-a"), (3, "camera-b")):
        record = _detection_record()
        record.update(
            video_id=video_id,
            source_video=f"{video_id}.mp4",
            frame_number=detection_id * 10,
            global_id=f"person-{detection_id}",
        )
        crop = tmp_path / f"crop-{detection_id}.jpg"
        crop.write_bytes(f"crop-{detection_id}".encode())
        store.add_detection(record, crop)
    return database, store


def test_ollama_extractor_attaches_crop_and_parses_structured_predictions(tmp_path):
    from person_searcher.vision.attributes import OllamaVisionAttributeExtractor

    crop = tmp_path / "person.jpg"
    Image.new("RGB", (8, 8), "blue").save(crop)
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
        def list(self):
            return SimpleNamespace(models=[SimpleNamespace(model="vision-test")])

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
    Image.new("RGB", (8, 8), "blue").save(crop)

    class FakeVisionClient:
        def list(self):
            return SimpleNamespace(models=[SimpleNamespace(model="vision-test")])

        def chat(self, **kwargs):
            return SimpleNamespace(message=SimpleNamespace(content='{"clothing": ['))

    import pytest

    with pytest.raises(ValueError, match="valid attribute JSON"):
        OllamaVisionAttributeExtractor("vision-test", client=FakeVisionClient()).extract(crop)


def test_ollama_extractor_accepts_unknown_when_no_attribute_is_clear(tmp_path):
    from person_searcher.vision.attributes import OllamaVisionAttributeExtractor

    crop = tmp_path / "person.jpg"
    Image.new("RGB", (8, 8), "blue").save(crop)

    class FakeVisionClient:
        def list(self):
            return SimpleNamespace(models=[SimpleNamespace(model="vision-test")])

        def chat(self, **kwargs):
            return SimpleNamespace(message=SimpleNamespace(content="{}"))

    result = OllamaVisionAttributeExtractor(
        "vision-test", client=FakeVisionClient()
    ).extract(crop)

    assert result.clothing == []
    assert result.accessories == []
    assert result.apparent_gender is None
    assert result.age_group is None


def test_ollama_extractor_rejects_cloud_and_uninstalled_models_before_chat(tmp_path):
    from person_searcher.vision.attributes import OllamaVisionAttributeExtractor

    with pytest.raises(ValueError, match="cloud Ollama models"):
        OllamaVisionAttributeExtractor("vision:cloud", client=object())
    crop = tmp_path / "valid.png"
    Image.new("RGB", (4, 4)).save(crop)

    class Client:
        called = False

        def list(self):
            return {"models": [{"model": "some-other-model"}]}

        def chat(self, **kwargs):
            self.called = True

    client = Client()
    with pytest.raises(RuntimeError, match="not installed locally"):
        OllamaVisionAttributeExtractor("vision-test", client=client).extract(crop)
    assert not client.called


def test_ollama_extractor_rejects_corrupt_image_before_client_call(tmp_path):
    from person_searcher.vision.attributes import OllamaVisionAttributeExtractor

    crop = tmp_path / "broken.png"
    crop.write_bytes(b"not an image")

    class Client:
        def list(self):
            return SimpleNamespace(models=[SimpleNamespace(model="vision-test")])

        def chat(self, **kwargs):
            pytest.fail("corrupt image must not be sent")

    with pytest.raises(ValueError, match="not a valid image"):
        OllamaVisionAttributeExtractor("vision-test", client=Client()).extract(crop)


@pytest.mark.parametrize("payload", [
    '{"clothing":[{"category":"upper_body","confidence":true}]}',
    '{"clothing":[{"category":"   ","confidence":0.8}]}',
])
def test_extraction_rejects_boolean_confidence_and_blank_category(payload):
    with pytest.raises(Exception):
        VisualAttributeExtraction.model_validate_json(payload)


def test_mapping_deduplicates_normalized_rows_and_keeps_highest_confidence():
    extraction = VisualAttributeExtraction(clothing=[
        ExtractedItem(category="upper_body", colors=["blue", "blue"], confidence=0.6),
        ExtractedItem(category="upper_body", colors=["blue"], confidence=0.9),
    ])
    attributes = extraction_to_attributes(3, extraction, "ollama-vision:model")
    assert len(attributes) == 1
    assert attributes[0].confidence == 0.9


def test_existing_database_is_migrated_and_missing_path_is_not_created(tmp_path):
    database, store = _seed_extraction_database(tmp_path)
    with sqlite3.connect(database) as connection:
        connection.execute("DROP TABLE person_demographic_attribute")
        connection.execute("DROP TABLE person_attribute_extraction")
    store.ensure_attribute_schema()
    assert store.has_extraction(1, "ollama-vision:model") is False
    missing = tmp_path / "typo.db"
    with pytest.raises(FileNotFoundError):
        SQLiteStore(missing).ensure_attribute_schema()
    assert not missing.exists()


def test_service_rejects_extractor_model_mismatch_without_writes(tmp_path):
    from person_searcher.attribute_extraction import AttributeExtractionService

    database, _ = _seed_extraction_database(tmp_path)

    class Extractor:
        model = "model-a"

        def extract(self, path):
            pytest.fail("mismatch must be rejected before extraction")

    with pytest.raises(ValueError, match="match the model configured"):
        AttributeExtractionService(database, Extractor()).run(model="model-b")


def test_concurrent_non_force_save_preserves_first_completed_result(tmp_path):
    from person_searcher.attribute_extraction import AttributeExtractionService

    database, store = _seed_extraction_database(tmp_path)
    source = "ollama-vision:model-a"
    winner = PersonAttribute(
        detection_id=1, attribute_group="clothing", category="upper_body",
        color="blue", confidence=0.9, source=source,
    )

    class RacingExtractor:
        model = "model-a"
        raced = False

        def extract(self, path):
            if not self.raced:
                self.raced = True
                assert store.save_extraction(1, source, [winner], None)
            return VisualAttributeExtraction()

    report = AttributeExtractionService(database, RacingExtractor()).run(model="model-a", limit=1)
    assert report["processed_count"] == 0
    assert report["skipped_count"] == 1
    with sqlite3.connect(database) as connection:
        assert connection.execute(
            "SELECT color FROM person_attribute WHERE detection_id = 1 AND source = ?", (source,)
        ).fetchone() == ("blue",)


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
        force=True,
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


def test_batch_service_filters_and_skips_completed_model_source(tmp_path):
    from person_searcher.attribute_extraction import AttributeExtractionService

    database, store = _seed_extraction_database(tmp_path)
    existing = PersonAttribute(
        detection_id=1,
        attribute_group="clothing",
        category="upper_body",
        color="blue",
        confidence=0.9,
        source="ollama-vision:model-a",
    )
    store.save_extraction(1, "ollama-vision:model-a", [existing], None)

    class FakeExtractor:
        def __init__(self):
            self.paths = []

        def extract(self, image_path):
            self.paths.append(image_path.name)
            return VisualAttributeExtraction(
                clothing=[
                    ExtractedItem(
                        category="upper_body",
                        colors=["red"],
                        item_type="jacket",
                        confidence=0.88,
                    )
                ]
            )

    extractor = FakeExtractor()
    report = AttributeExtractionService(database, extractor).run(
        model="model-a", video_id="camera-a"
    )

    assert report == {
        "model": "model-a",
        "source": "ollama-vision:model-a",
        "candidate_count": 2,
        "processed_count": 1,
        "skipped_count": 1,
        "failed_count": 0,
        "errors": [],
    }
    assert extractor.paths == ["crop-2.jpg"]
    with sqlite3.connect(database) as connection:
        saved = connection.execute(
            "SELECT detection_id, color, source FROM person_attribute "
            "WHERE source = 'ollama-vision:model-a' ORDER BY detection_id"
        ).fetchall()
    assert saved == [(1, "blue", "ollama-vision:model-a"), (2, "red", "ollama-vision:model-a")]


def test_batch_service_reports_bad_crop_and_continues_to_next_detection(tmp_path):
    from person_searcher.attribute_extraction import AttributeExtractionService

    database, _ = _seed_extraction_database(tmp_path)

    class FakeExtractor:
        def extract(self, image_path):
            if image_path.name == "crop-1.jpg":
                raise ValueError("bad crop")
            return VisualAttributeExtraction()

    report = AttributeExtractionService(database, FakeExtractor()).run(
        model="model-a", video_id="camera-a"
    )

    assert report["processed_count"] == 1
    assert report["failed_count"] == 1
    assert report["errors"] == [{"detection_id": 1, "error": "bad crop"}]


def test_batch_service_force_replaces_only_selected_model_source(tmp_path):
    from person_searcher.attribute_extraction import AttributeExtractionService

    database, store = _seed_extraction_database(tmp_path)
    store.save_extraction(
        1,
        "ollama-vision:model-a",
        [
            PersonAttribute(
                detection_id=1,
                attribute_group="clothing",
                category="upper_body",
                color="blue",
                confidence=0.9,
                source="ollama-vision:model-a",
            )
        ],
        None,
    )
    store.save_extraction(
        1,
        "ollama-vision:model-b",
        [
            PersonAttribute(
                detection_id=1,
                attribute_group="clothing",
                category="upper_body",
                color="black",
                confidence=0.8,
                source="ollama-vision:model-b",
            )
        ],
        None,
    )

    class FakeExtractor:
        def extract(self, image_path):
            return VisualAttributeExtraction(
                clothing=[
                    ExtractedItem(
                        category="upper_body",
                        colors=["green"],
                        confidence=0.95,
                    )
                ]
            )

    report = AttributeExtractionService(database, FakeExtractor()).run(
        model="model-a", video_id="camera-a", limit=1, force=True
    )

    assert report["processed_count"] == 1
    with sqlite3.connect(database) as connection:
        rows = connection.execute(
            "SELECT source, color FROM person_attribute WHERE detection_id = 1 ORDER BY source"
        ).fetchall()
    assert rows == [
        ("ollama-vision:model-a", "green"),
        ("ollama-vision:model-b", "black"),
    ]


def test_attribute_cli_prints_json_summary_with_injected_vision_client(tmp_path, monkeypatch, capsys):
    import person_searcher.attribute_cli as attribute_cli

    database, _ = _seed_extraction_database(tmp_path)

    class FakeExtractor:
        def __init__(self, model):
            self.model = model

        def extract(self, image_path):
            return VisualAttributeExtraction()

    monkeypatch.setattr(attribute_cli, "OllamaVisionAttributeExtractor", FakeExtractor)

    result = attribute_cli.main(
        ["--database", str(database), "--model", "test-model", "--video-id", "camera-a", "--json"]
    )

    assert result == 0
    assert json.loads(capsys.readouterr().out) == {
        "model": "test-model",
        "source": "ollama-vision:test-model",
        "candidate_count": 2,
        "processed_count": 2,
        "skipped_count": 0,
        "failed_count": 0,
        "errors": [],
    }


def test_attribute_cli_help_does_not_require_ollama_package():
    from person_searcher.attribute_cli import main

    with pytest.raises(SystemExit) as exc_info:
        main(["--help"])

    assert exc_info.value.code == 0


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
