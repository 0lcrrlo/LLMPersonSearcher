"""Search service behind the demo: text, image, and text + image queries.

Text queries use the evaluated system (constraint-graph parser, all-score
execution, IRRA blend 0.5) and the baselines it was compared with.  Image
queries rank gallery crops by IRRA image-image cosine similarity; text + image
blends the two min-max normalised scores 0.5 / 0.5.  The image paths are a demo
feature and were not part of the paper's evaluation.
"""

import io
import sqlite3
import tempfile
import time
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from person_searcher.domain.constraint_graph import ConstraintGraph
from person_searcher.domain.vocabulary import PERSON_CATEGORIES
from person_searcher.retrieval import ExecutorConfig, GraphSearchExecutor
from person_searcher.vision.reid import cosine_similarity

VLM_MODEL = "qwen2.5vl:7b"
CLOTHING_SOURCES = (f"vlm:{VLM_MODEL}", f"vlm-cues:{VLM_MODEL}")
PERSON_SOURCE = f"vlm-person:{VLM_MODEL}"
ALL_SOURCES = CLOTHING_SOURCES + (PERSON_SOURCE,)
NO_FILTER = 9.0
TEXT_IMAGE_WEIGHT = 0.5  # fixed a priori for the demo, not tuned

MODES = {
    "proposed": "제안 방식 (속성 점수 + IRRA)",
    "attributes": "속성 점수만",
    "irra": "IRRA 단독",
    "sql": "고정 스키마 (SQL 필터)",
}


def mode_config(mode: str) -> ExecutorConfig:
    score = dict(hard_threshold=NO_FILTER, unknown_as_prior=True, attribute_source=ALL_SOURCES)
    if mode == "proposed":
        return ExecutorConfig(**score, clip_mode="blend", clip_weight=0.5)
    if mode == "attributes":
        return ExecutorConfig(**score)
    if mode == "irra":
        return ExecutorConfig(**score, clip_mode="blend", clip_weight=1.0)
    if mode == "sql":
        return ExecutorConfig(legacy_all_hard=True, use_perception=False, use_relaxation=False,
                              attribute_source=CLOTHING_SOURCES)
    raise ValueError(f"unknown mode: {mode}")


def without_person(graph: ConstraintGraph) -> ConstraintGraph:
    return ConstraintGraph(query=graph.query, relations=list(graph.relations),
                           items=[i for i in graph.items if i.category not in PERSON_CATEGORIES])


def normalise(values: Dict[int, float]) -> Dict[int, float]:
    if not values:
        return {}
    low, high = min(values.values()), max(values.values())
    span = high - low
    return {k: (v - low) / span if span > 0 else 0.0 for k, v in values.items()}


def graph_view(graph: ConstraintGraph) -> List[Dict[str, object]]:
    return [{"id": i.node_id, "category": i.category, "item_type": i.item_type, "colors": list(i.colors),
             "polarity": i.polarity, "c_s": round(i.speaker_certainty, 2), "surface": i.surface}
            for i in graph.items]


@dataclass
class SearchResponse:
    mode: str
    elapsed_ms: float
    candidate_count: int
    gallery_size: int
    results: List[Dict[str, object]]
    graph: List[Dict[str, object]] = field(default_factory=list)
    irra_prompt: str = ""
    reference: Optional[Dict[str, object]] = None

    def to_dict(self) -> Dict[str, object]:
        return self.__dict__.copy()


class SearchService:
    """Loads the parser, IRRA and YOLO lazily so the page opens immediately."""

    def __init__(self, database: Path, *, parser_model: str = "qwen2.5:7b", term_db: Optional[Path] = None,
                 parser=None, embedder=None, detector=None) -> None:
        self.database = Path(database)
        if not self.database.exists():
            raise FileNotFoundError(f"gallery database not found: {self.database}")
        self.parser_model = parser_model
        self.term_db = term_db or self.database.with_name("demo-terms.db")
        self._parser, self._embedder, self._detector = parser, embedder, detector
        self._cache = None
        self._image_vectors: Optional[Dict[int, List[float]]] = None
        self._parses: Dict[str, ConstraintGraph] = {}  # same query, several modes: parse once
        with closing(sqlite3.connect(self.database)) as connection:
            self.crops = {int(i): p for i, p in connection.execute("SELECT id, crop_path FROM person_detection")}

    # ------------------------------------------------------------ components
    @property
    def parser(self):
        if self._parser is None:
            from person_searcher.query.graph_parser import OllamaGraphParser
            from person_searcher.query.term_decomposer import TermDecomposer
            from person_searcher.storage.term_store import TermDecompositionStore

            store = TermDecompositionStore(self.term_db)
            self._parser = OllamaGraphParser(model=self.parser_model,
                                             decomposer=TermDecomposer(store, model=self.parser_model))
        return self._parser

    @property
    def embedder(self):
        if self._embedder is None:
            from person_searcher.vision.irra import make_embedder

            self._embedder = make_embedder("irra")
        return self._embedder

    @property
    def cache(self):
        if self._cache is None:
            from person_searcher.vision.multimodal import EmbeddingCache

            self._cache = EmbeddingCache(self.database)
            self._cache.initialize()
        return self._cache

    def image_vectors(self) -> Dict[int, List[float]]:
        if self._image_vectors is None:
            key = getattr(self.embedder, "cache_key", "irra")
            vectors = {}
            for detection_id, crop in self.crops.items():
                vector = self.cache.get(Path(crop), key)
                if vector is None:
                    vector = self.embedder.embed_image(Path(crop))
                    self.cache.put(Path(crop), vector, key)
                vectors[detection_id] = vector
            self._image_vectors = vectors
        return self._image_vectors

    # --------------------------------------------------------------- queries
    def parse(self, query: str) -> ConstraintGraph:
        query = query.strip()
        if not query:
            raise ValueError("질의를 입력하세요")
        if query not in self._parses:
            if len(self._parses) > 64:
                self._parses.clear()
            self._parses[query] = self.parser.parse(query)
        return self._parses[query]

    def search_text(self, query: str, mode: str = "proposed", limit: int = 12) -> SearchResponse:
        started = time.perf_counter()
        graph = self.parse(query)
        outcome = self._execute(graph, mode)
        results = [self._result(row, row["score"]) for row in outcome.results[:limit]]
        return SearchResponse(mode=mode, elapsed_ms=self._since(started), candidate_count=outcome.candidate_count,
                              gallery_size=len(self.crops), results=results, graph=graph_view(graph),
                              irra_prompt=outcome.clip_prompt if mode in ("proposed", "irra") else "")

    def search_image(self, *, image: Optional[bytes] = None, detection_id: Optional[int] = None,
                     query: str = "", limit: int = 12) -> SearchResponse:
        started = time.perf_counter()
        reference, vector = self._reference(image, detection_id)
        vectors = self.image_vectors()
        image_scores = {i: cosine_similarity(vector, v) for i, v in vectors.items() if i != detection_id}
        graph_items: List[Dict[str, object]] = []
        prompt = ""
        if query.strip():
            graph = self.parse(query)
            outcome = self._execute(graph, "proposed")
            text_scores = {int(r["id"]): float(r["score"]) for r in outcome.results if int(r["id"]) in image_scores}
            text_norm, image_norm = normalise(text_scores), normalise(image_scores)
            combined = {i: (1 - TEXT_IMAGE_WEIGHT) * text_norm.get(i, 0.0) + TEXT_IMAGE_WEIGHT * image_norm[i]
                        for i in image_scores}
            rows = {int(r["id"]): r for r in outcome.results}
            graph_items, prompt, mode = graph_view(graph), outcome.clip_prompt, "text+image"
        else:
            combined, rows, mode = image_scores, {}, "image"
        ranked = sorted(combined, key=lambda i: (-combined[i], i))[:limit]
        results = [self._result(rows.get(i, {"id": i}), combined[i], image_similarity=image_scores[i])
                   for i in ranked]
        return SearchResponse(mode=mode, elapsed_ms=self._since(started), candidate_count=len(image_scores),
                              gallery_size=len(self.crops), results=results, graph=graph_items,
                              irra_prompt=prompt, reference=reference)

    # --------------------------------------------------------------- helpers
    def _execute(self, graph: ConstraintGraph, mode: str):
        config = mode_config(mode)
        uses_irra = mode in ("proposed", "irra")
        executor = GraphSearchExecutor(self.database, config=config,
                                       embedder=self.embedder if uses_irra else None,
                                       embedding_cache=self.cache if uses_irra else None)
        return executor.search(without_person(graph) if mode == "sql" else graph, limit=len(self.crops))

    def _reference(self, image: Optional[bytes], detection_id: Optional[int]):
        if detection_id is not None:
            if detection_id not in self.crops:
                raise ValueError(f"unknown detection id: {detection_id}")
            return {"detection_id": detection_id}, self.image_vectors()[detection_id]
        if not image:
            raise ValueError("an image or a detection id is required")
        from PIL import Image

        picture = Image.open(io.BytesIO(image)).convert("RGB")
        box = self._largest_person(picture)
        crop = picture.crop(box) if box else picture
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "query.jpg"
            crop.save(path, quality=92)
            vector = self.embedder.embed_image(path)
        return {"detected_box": list(box) if box else None, "size": list(picture.size)}, vector

    def _largest_person(self, picture) -> Optional[Sequence[int]]:
        """Crop the most confident person when the upload is a full frame; None keeps the whole image."""

        detector = self._get_detector()
        if detector is None:
            return None
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "frame.jpg"
            picture.save(path, quality=92)
            boxes = list(detector.detect(path))
        if not boxes:
            return None
        best = max(boxes, key=lambda b: float(b["confidence"]))
        x, y, x2, y2 = (int(best[k]) for k in ("x", "y", "x2", "y2"))
        area = (x2 - x) * (y2 - y)
        if area >= 0.8 * picture.size[0] * picture.size[1]:
            return None  # already a person crop
        return x, y, x2, y2

    def _get_detector(self):
        if self._detector is None:
            try:
                from person_searcher.vision.yolo import YOLOPersonDetector

                weights = Path("yolo11n.pt")
                self._detector = YOLOPersonDetector(str(weights)) if weights.exists() else False
            except Exception:  # ultralytics missing: use the whole image
                self._detector = False
        return self._detector or None

    def _result(self, row: Dict[str, object], score: float, image_similarity: Optional[float] = None):
        detection_id = int(row["id"])
        result = {"id": detection_id, "score": round(float(score), 4),
                  "attribute_score": row.get("attribute_score"), "irra_similarity": row.get("clip_similarity"),
                  "matches": row.get("explanation", []), "readings": self.readings(detection_id)}
        if image_similarity is not None:
            result["image_similarity"] = round(image_similarity, 4)
        return result

    def readings(self, detection_id: int) -> List[Dict[str, object]]:
        marks = ",".join("?" * len(ALL_SOURCES))
        with closing(sqlite3.connect(self.database)) as connection:
            rows = connection.execute(
                f"SELECT category, color, item_type, confidence FROM person_attribute "
                f"WHERE detection_id = ? AND source IN ({marks}) ORDER BY category",
                (detection_id, *ALL_SOURCES)).fetchall()
        return [{"category": c, "color": color, "item_type": t, "c_p": round(p or 0.0, 2)}
                for c, color, t, p in rows]

    def crop_path(self, detection_id: int) -> Path:
        return Path(self.crops[detection_id])

    def sample_ids(self, count: int = 24) -> List[int]:
        ids = sorted(self.crops)
        step = max(1, len(ids) // count)
        return ids[::step][:count]

    @staticmethod
    def _since(started: float) -> float:
        return round((time.perf_counter() - started) * 1000, 1)

