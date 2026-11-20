"""Batch extraction of visual attributes for already indexed person crops."""

from pathlib import Path
from typing import Protocol

from person_searcher.domain.attribute_mapping import (
    extraction_to_attributes,
    extraction_to_demographic,
)
from person_searcher.domain.models import VisualAttributeExtraction
from person_searcher.storage.detection_repository import DetectionRepository
from person_searcher.storage.sqlite import SQLiteStore


class AttributeExtractor(Protocol):
    model: str
    def extract(self, image_path: Path) -> VisualAttributeExtraction:
        """Extract validated attributes from one crop image."""


class AttributeExtractionService:
    """Process stored detection crops using one configured extraction model."""

    def __init__(self, database_path: Path, extractor: AttributeExtractor) -> None:
        self.database_path = Path(database_path)
        self.extractor = extractor
        self.store = SQLiteStore(self.database_path)
        self.repository = DetectionRepository(self.database_path)

    def run(
        self,
        *,
        model: str | None = None,
        split: str | None = None,
        event_class: str | None = None,
        video_id: str | None = None,
        limit: int | None = None,
        force: bool = False,
    ) -> dict[str, object]:
        """Extract and persist the selected detections; continue after crop failures."""

        configured_model = getattr(self.extractor, "model", None)
        model = model or configured_model
        if not model or not model.strip():
            raise ValueError("model name must not be empty")
        if configured_model and model.strip() != configured_model.strip():
            raise ValueError("model must match the model configured on the extractor")
        if limit is not None and limit <= 0:
            raise ValueError("limit must be greater than zero")
        model = model.strip()
        source = f"ollama-vision:{model}"
        self.store.ensure_attribute_schema()
        detections = self.repository.find(
            split=split,
            event_class=event_class,
            video_id=video_id,
            limit=limit,
        )
        processed_count = 0
        skipped_count = 0
        errors: list[dict[str, object]] = []

        for detection in detections:
            detection_id = int(detection["id"])
            if not force and self.store.has_extraction(detection_id, source):
                skipped_count += 1
                continue
            try:
                extraction = self.extractor.extract(Path(str(detection["crop_path"])))
                visual_attributes = extraction_to_attributes(
                    detection_id, extraction, source
                )
                demographic = extraction_to_demographic(
                    detection_id, extraction, source
                )
                saved = self.store.save_extraction(
                    detection_id, source, visual_attributes, demographic, force=force
                )
                if saved:
                    processed_count += 1
                else:
                    skipped_count += 1
            except Exception as exc:
                errors.append(
                    {"detection_id": detection_id, "error": str(exc)[:500]}
                )

        return {
            "model": model,
            "source": source,
            "candidate_count": len(detections),
            "processed_count": processed_count,
            "skipped_count": skipped_count,
            "failed_count": len(errors),
            "errors": errors,
        }
