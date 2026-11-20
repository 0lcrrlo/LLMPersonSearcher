import sqlite3
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from person_searcher.domain.models import PersonAttribute, PersonDemographicAttribute

class SQLiteStore:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path

    def initialize(self) -> None:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.database_path) as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS person_detection (
                    id INTEGER PRIMARY KEY,
                    split TEXT NOT NULL,
                    event_class TEXT NOT NULL,
                    video_id TEXT NOT NULL,
                    source_video TEXT NOT NULL,
                    frame_number INTEGER NOT NULL,
                    global_id TEXT,
                    category TEXT NOT NULL,
                    annotation_index INTEGER NOT NULL,
                    source_image TEXT NOT NULL,
                    crop_path TEXT NOT NULL,
                    x INTEGER NOT NULL,
                    y INTEGER NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_detection_video_frame
                    ON person_detection(video_id, frame_number);
                CREATE INDEX IF NOT EXISTS idx_detection_global_id
                    ON person_detection(global_id);
                CREATE INDEX IF NOT EXISTS idx_detection_event
                    ON person_detection(event_class, split);
                CREATE INDEX IF NOT EXISTS idx_detection_category
                    ON person_detection(category);
                CREATE UNIQUE INDEX IF NOT EXISTS idx_detection_unique
                    ON person_detection(video_id, frame_number, annotation_index);
                CREATE TABLE IF NOT EXISTS person_attribute (
                    id INTEGER PRIMARY KEY,
                    detection_id INTEGER NOT NULL,
                    attribute_group TEXT NOT NULL
                        CHECK (attribute_group IN ('clothing', 'accessories')),
                    category TEXT NOT NULL,
                    color TEXT,
                    item_type TEXT,
                    confidence REAL CHECK (
                        confidence IS NULL OR (confidence >= 0 AND confidence <= 1)
                    ),
                    source TEXT NOT NULL,
                    FOREIGN KEY (detection_id) REFERENCES person_detection(id),
                    UNIQUE (
                        detection_id, attribute_group, category, color, item_type, source
                    )
                );
                CREATE INDEX IF NOT EXISTS idx_attribute_detection
                    ON person_attribute(detection_id);
                CREATE INDEX IF NOT EXISTS idx_attribute_lookup
                    ON person_attribute(attribute_group, category, color, item_type);
                CREATE TABLE IF NOT EXISTS person_demographic_attribute (
                    detection_id INTEGER NOT NULL,
                    source TEXT NOT NULL,
                    apparent_gender TEXT CHECK (
                        apparent_gender IS NULL OR apparent_gender IN
                        ('feminine', 'masculine', 'androgynous')
                    ),
                    gender_confidence REAL CHECK (
                        gender_confidence IS NULL OR (gender_confidence >= 0 AND gender_confidence <= 1)
                    ),
                    age_group TEXT CHECK (
                        age_group IS NULL OR age_group IN
                        ('child', 'teen', 'adult', 'older_adult')
                    ),
                    age_confidence REAL CHECK (
                        age_confidence IS NULL OR (age_confidence >= 0 AND age_confidence <= 1)
                    ),
                    CHECK ((apparent_gender IS NULL) = (gender_confidence IS NULL)),
                    CHECK ((age_group IS NULL) = (age_confidence IS NULL)),
                    CHECK (apparent_gender IS NOT NULL OR age_group IS NOT NULL),
                    PRIMARY KEY (detection_id, source),
                    FOREIGN KEY (detection_id) REFERENCES person_detection(id)
                );
                CREATE INDEX IF NOT EXISTS idx_demographic_gender
                    ON person_demographic_attribute(apparent_gender);
                CREATE INDEX IF NOT EXISTS idx_demographic_age_group
                    ON person_demographic_attribute(age_group);
                CREATE TABLE IF NOT EXISTS person_attribute_extraction (
                    detection_id INTEGER NOT NULL,
                    source TEXT NOT NULL,
                    completed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (detection_id, source),
                    FOREIGN KEY (detection_id) REFERENCES person_detection(id)
                );
                """
            )

    def ensure_attribute_schema(self) -> None:
        """Add attribute tables to an existing LLMPersonSearcher database only."""
        if not self.database_path.is_file():
            raise FileNotFoundError(f"Database does not exist: {self.database_path}")
        with sqlite3.connect(self.database_path) as connection:
            tables = {
                row[0] for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
        if not {"person_detection", "person_attribute"}.issubset(tables):
            raise ValueError(f"Not an initialized LLMPersonSearcher database: {self.database_path}")
        self.initialize()

    def add_detection(self, record: Dict[str, object], crop_path: Path) -> None:
        self.add_detections([(record, crop_path)])

    def add_detections(
        self, detections: Iterable[Tuple[Dict[str, object], Path]]
    ) -> None:
        rows = [
            (
                record["split"],
                record["event_class"],
                record["video_id"],
                record["source_video"],
                record["frame_number"],
                record["global_id"],
                record["category"],
                record["annotation_index"],
                record["image_path"],
                str(crop_path),
                record["x"],
                record["y"],
                record["width"],
                record["height"],
            )
            for record, crop_path in detections
        ]
        if not rows:
            return
        with sqlite3.connect(self.database_path) as connection:
            connection.executemany(
                """
                INSERT OR IGNORE INTO person_detection
                (split, event_class, video_id, source_video, frame_number,
                 global_id, category, annotation_index, source_image, crop_path,
                 x, y, width, height)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def add_attributes(self, attributes: Iterable[PersonAttribute]) -> None:
        rows = [
            (
                attribute.detection_id,
                attribute.attribute_group,
                attribute.category,
                attribute.color,
                attribute.item_type,
                attribute.confidence,
                attribute.source,
            )
            for attribute in attributes
        ]
        if not rows:
            return
        with sqlite3.connect(self.database_path) as connection:
            connection.executemany(
                """
                INSERT OR IGNORE INTO person_attribute
                (detection_id, attribute_group, category, color, item_type,
                 confidence, source)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def has_extraction(self, detection_id: int, source: str) -> bool:
        self.ensure_attribute_schema()
        with sqlite3.connect(self.database_path) as connection:
            row = connection.execute(
                "SELECT 1 FROM person_attribute_extraction WHERE detection_id = ? AND source = ?",
                (detection_id, source),
            ).fetchone()
        return row is not None

    def save_extraction(
        self,
        detection_id: int,
        source: str,
        visual_attributes: Iterable[PersonAttribute],
        demographic: PersonDemographicAttribute | None,
        *,
        force: bool = False,
    ) -> bool:
        """Atomically replace one source's predictions and mark the run complete."""

        attributes = list(visual_attributes)
        for attribute in attributes:
            if attribute.detection_id != detection_id or attribute.source != source:
                raise ValueError("all visual attributes must match detection_id and source")
        if demographic is not None and (
            demographic.detection_id != detection_id or demographic.source != source
        ):
            raise ValueError("demographic attribute must match detection_id and source")

        self.ensure_attribute_schema()
        with sqlite3.connect(self.database_path, timeout=30) as connection:
            connection.execute("BEGIN IMMEDIATE")
            exists = connection.execute(
                "SELECT 1 FROM person_attribute_extraction WHERE detection_id = ? AND source = ?",
                (detection_id, source),
            ).fetchone()
            if exists and not force:
                return False
            connection.execute(
                "DELETE FROM person_attribute WHERE detection_id = ? AND source = ?",
                (detection_id, source),
            )
            connection.execute(
                "DELETE FROM person_demographic_attribute WHERE detection_id = ? AND source = ?",
                (detection_id, source),
            )
            connection.execute(
                "DELETE FROM person_attribute_extraction WHERE detection_id = ? AND source = ?",
                (detection_id, source),
            )
            if attributes:
                connection.executemany(
                    """
                    INSERT INTO person_attribute
                    (detection_id, attribute_group, category, color, item_type,
                     confidence, source)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            attribute.detection_id,
                            attribute.attribute_group,
                            attribute.category,
                            attribute.color,
                            attribute.item_type,
                            attribute.confidence,
                            attribute.source,
                        )
                        for attribute in attributes
                    ],
                )
            if demographic is not None:
                connection.execute(
                    """
                    INSERT INTO person_demographic_attribute
                    (detection_id, source, apparent_gender, gender_confidence,
                     age_group, age_confidence)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        demographic.detection_id,
                        demographic.source,
                        demographic.apparent_gender,
                        demographic.gender_confidence,
                        demographic.age_group,
                        demographic.age_confidence,
                    ),
                )
            connection.execute(
                """
                INSERT INTO person_attribute_extraction (detection_id, source)
                VALUES (?, ?)
                """,
                (detection_id, source),
            )
        return True
