import sqlite3
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from person_searcher.vision.reid import cosine_similarity


class TextImageEmbedder:
    """Optional CLIP backend interface."""

    def embed_text(self, text: str) -> List[float]:
        raise NotImplementedError

    def embed_image(self, image_path: Path) -> List[float]:
        raise NotImplementedError


class OpenCLIPEmbedder(TextImageEmbedder):
    """Lazy OpenCLIP implementation; no dependency is imported at module load."""

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: Optional[str] = "laion2b_s34b_b79k",
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name
        self.pretrained = pretrained
        # embedding-cache key; the default model keeps the historical key "openclip"
        default = (model_name, pretrained) == ("ViT-B-32", "laion2b_s34b_b79k")
        self.cache_key = "openclip" if default else f"openclip:{model_name}:{pretrained}"
        self.device = device
        self._model = None
        self._preprocess = None
        self._tokenizer = None

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import open_clip
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "Multimodal fallback requires 'open-clip-torch'. "
                "Install with: pip install -e '.[clip]'"
            ) from exc
        model, _, preprocess = open_clip.create_model_and_transforms(
            self.model_name,
            pretrained=self.pretrained,
            device=self.device,
        )
        model.eval()
        self._model = model
        self._preprocess = preprocess
        self._tokenizer = open_clip.get_tokenizer(self.model_name)
        self._torch = torch

    def embed_text(self, text: str) -> List[float]:
        self._load()
        tokens = self._tokenizer([text])
        with self._torch.no_grad():
            embedding = self._model.encode_text(tokens.to(self.device))
            embedding /= embedding.norm(dim=-1, keepdim=True)
        return embedding[0].cpu().tolist()

    def embed_image(self, image_path: Path) -> List[float]:
        self._load()
        from PIL import Image

        image = self._preprocess(Image.open(image_path).convert("RGB"))
        with self._torch.no_grad():
            embedding = self._model.encode_image(image.unsqueeze(0).to(self.device))
            embedding /= embedding.norm(dim=-1, keepdim=True)
        return embedding[0].cpu().tolist()


class EmbeddingCache:
    """SQLite cache for reusable crop image embeddings."""

    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path

    def initialize(self) -> None:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.database_path) as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS crop_embedding (
                    crop_path TEXT PRIMARY KEY,
                    embedding TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    dimension INTEGER NOT NULL,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                """
            )

    def get(self, crop_path: Path, model_name: str) -> Optional[List[float]]:
        with sqlite3.connect(self.database_path) as connection:
            row = connection.execute(
                """
                SELECT embedding FROM crop_embedding
                WHERE crop_path = ? AND model_name = ?
                """,
                (str(crop_path), model_name),
            ).fetchone()
        return json.loads(row[0]) if row is not None else None

    def put(
        self,
        crop_path: Path,
        embedding: Sequence[float],
        model_name: str,
    ) -> None:
        values = list(embedding)
        with sqlite3.connect(self.database_path) as connection:
            connection.execute(
                """
                INSERT INTO crop_embedding
                (crop_path, embedding, model_name, dimension)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(crop_path) DO UPDATE SET
                    embedding=excluded.embedding,
                    model_name=excluded.model_name,
                    dimension=excluded.dimension,
                    updated_at=CURRENT_TIMESTAMP
                """,
                (str(crop_path), json.dumps(values), model_name, len(values)),
            )


def rank_multimodal(
    text: str,
    candidates: Iterable[Dict[str, object]],
    embedder: TextImageEmbedder,
    cache: EmbeddingCache,
    *,
    model_name: Optional[str] = None,
) -> List[Dict[str, object]]:
    model_name = model_name or getattr(embedder, "cache_key", "openclip")
    text_embedding = embedder.embed_text(text)
    ranked: List[Dict[str, object]] = []
    for candidate in candidates:
        crop_path = Path(str(candidate["crop_path"]))
        image_embedding = cache.get(crop_path, model_name)
        if image_embedding is None:
            image_embedding = embedder.embed_image(crop_path)
            cache.put(crop_path, image_embedding, model_name)
        similarity = cosine_similarity(text_embedding, image_embedding)
        ranked.append(
            {
                **candidate,
                "multimodal_similarity": round(similarity, 6),
            }
        )
    return sorted(
        ranked,
        key=lambda result: float(result["multimodal_similarity"]),
        reverse=True,
    )


def hybrid_score(
    *,
    sql_exact_match: bool,
    multimodal_similarity: float,
    reid_similarity: float = 0.0,
    sql_weight: float = 0.50,
    multimodal_weight: float = 0.35,
    reid_weight: float = 0.15,
) -> float:
    """Combine schema match, visual-text similarity, and Re-ID evidence."""

    weights = (sql_weight, multimodal_weight, reid_weight)
    if any(weight < 0.0 for weight in weights):
        raise ValueError("Hybrid weights must not be negative.")
    if sum(weights) <= 0.0:
        raise ValueError("At least one hybrid weight must be positive.")
    total = sum(weights)
    sql_score = 1.0 if sql_exact_match else 0.0
    return round(
        (
            sql_score * sql_weight
            + multimodal_similarity * multimodal_weight
            + reid_similarity * reid_weight
        )
        / total,
        6,
    )
