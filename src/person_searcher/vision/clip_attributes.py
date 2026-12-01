from pathlib import Path
import tempfile
from typing import Dict, Iterable, List, Sequence, Tuple

from PIL import Image

from person_searcher.domain.models import PersonAttribute
from person_searcher.vision.multimodal import TextImageEmbedder
from person_searcher.vision.reid import cosine_similarity


UPPER_TYPES = (
    "t_shirt",
    "shirt",
    "hoodie",
    "jacket",
    "coat",
    "sweater",
)
LOWER_TYPES = (
    "pants",
    "jeans",
    "shorts",
    "skirt",
)
COLORS = (
    "blue",
    "black",
    "red",
    "white",
    "gray",
    "yellow",
    "brown",
    "green",
    "pink",
    "purple",
    "orange",
    "navy",
)


COLOR_PROMPTS = {
    "blue": "a person wearing blue clothing",
    "black": "a person wearing black clothing",
    "red": "a person wearing red clothing",
    "white": "a person wearing white clothing",
    "gray": "a person wearing gray clothing",
    "yellow": "a person wearing yellow clothing",
    "brown": "a person wearing brown clothing",
    "green": "a person wearing green clothing",
    "pink": "a person wearing pink clothing",
    "purple": "a person wearing purple clothing",
    "orange": "a person wearing orange clothing",
    "navy": "a person wearing navy clothing",
}


def _prompt_candidates(values: Sequence[str], category: str) -> Dict[str, str]:
    if category == "color":
        return COLOR_PROMPTS
    if category == "upper":
        return {
            value: f"a person wearing a {value.replace('_', ' ')}"
            for value in UPPER_TYPES
        }
    if category == "lower":
        return {
            value: f"a person wearing {value.replace('_', ' ')}"
            for value in LOWER_TYPES
        }
    return {value: value for value in values}


def _best_match(
    image_embedding: Sequence[float],
    candidates: Dict[str, str],
    embedder: TextImageEmbedder,
) -> Tuple[str, float, float]:
    text_embeddings = {
        label: embedder.embed_text(prompt)
        for label, prompt in candidates.items()
    }
    scored = [
        (label, cosine_similarity(image_embedding, text_embedding))
        for label, text_embedding in text_embeddings.items()
    ]
    ranked = sorted(scored, key=lambda result: result[1], reverse=True)
    margin = ranked[0][1] - ranked[1][1] if len(ranked) > 1 else ranked[0][1]
    return ranked[0][0], ranked[0][1], margin


class CLIPZeroShotAttributeExtractor:
    """Use OpenCLIP as a temporary attribute extractor before a dedicated model."""

    def __init__(
        self,
        embedder: TextImageEmbedder,
        *,
        confidence_threshold: float = 0.20,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1.")
        self.embedder = embedder
        self.confidence_threshold = confidence_threshold

    def extract(
        self,
        detection_id: int,
        crop_path: Path,
    ) -> List[PersonAttribute]:
        if not crop_path.is_file():
            raise FileNotFoundError(f"Crop does not exist: {crop_path}")

        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_root = Path(temporary_directory)
            upper_path = temporary_root / "upper.jpg"
            lower_path = temporary_root / "lower.jpg"
            with Image.open(crop_path) as image:
                rgb = image.convert("RGB")
                width, height = rgb.size
                upper = rgb.crop((0, 0, width, int(height * 0.58)))
                lower = rgb.crop((0, int(height * 0.42), width, height))
                upper.save(upper_path)
                lower.save(lower_path)

            upper_embedding = self.embedder.embed_image(upper_path)
            lower_embedding = self.embedder.embed_image(lower_path)

            upper_type, upper_type_score, upper_type_margin = _best_match(
                upper_embedding,
                _prompt_candidates(UPPER_TYPES, "upper"),
                self.embedder,
            )
            upper_color, upper_color_score, upper_color_margin = _best_match(
                upper_embedding,
                _prompt_candidates(COLORS, "color"),
                self.embedder,
            )
            lower_type, lower_type_score, lower_type_margin = _best_match(
                lower_embedding,
                _prompt_candidates(LOWER_TYPES, "lower"),
                self.embedder,
            )
            lower_color, lower_color_score, lower_color_margin = _best_match(
                lower_embedding,
                _prompt_candidates(COLORS, "color"),
                self.embedder,
            )

        attributes: List[PersonAttribute] = []
        if (
            upper_type_score >= self.confidence_threshold
            and upper_type_margin >= 0.01
        ):
            attributes.append(
                PersonAttribute(
                    detection_id=detection_id,
                    attribute_group="clothing",
                    category="upper_body",
                    color=(
                        upper_color
                        if (
                            upper_color_score >= self.confidence_threshold
                            and upper_color_margin >= 0.01
                        )
                        else "unknown"
                    ),
                    item_type=upper_type,
                    confidence=max(0.0, min(1.0, upper_type_score)),
                    source="clip_zero_shot",
                )
            )
        if (
            lower_type_score >= self.confidence_threshold
            and lower_type_margin >= 0.01
        ):
            attributes.append(
                PersonAttribute(
                    detection_id=detection_id,
                    attribute_group="clothing",
                    category="lower_body",
                    color=(
                        lower_color
                        if (
                            lower_color_score >= self.confidence_threshold
                            and lower_color_margin >= 0.01
                        )
                        else "unknown"
                    ),
                    item_type=lower_type,
                    confidence=max(0.0, min(1.0, lower_type_score)),
                    source="clip_zero_shot",
                )
            )
        return attributes
