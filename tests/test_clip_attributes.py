from pathlib import Path

from person_searcher.vision.clip_attributes import (
    CLIPZeroShotAttributeExtractor,
)
from person_searcher.vision.multimodal import TextImageEmbedder


class FakeClipEmbedder(TextImageEmbedder):
    def embed_text(self, text: str):
        if "t shirt" in text:
            return [1.0, 0.0]
        if "pants" in text:
            return [1.0, 0.0]
        if "jeans" in text:
            return [0.9, 0.0]
        if "blue clothing" in text:
            return [1.0, 0.0]
        if "black clothing" in text:
            return [0.0, 1.0]
        return [0.5, 0.5]

    def embed_image(self, image_path: Path):
        return [1.0, 0.0]


def test_clip_zero_shot_extractor_returns_canonical_attributes(tmp_path):
    crop = tmp_path / "crop.jpg"
    from PIL import Image

    Image.new("RGB", (100, 200), "yellow").save(crop)
    extractor = CLIPZeroShotAttributeExtractor(
        FakeClipEmbedder(),
        confidence_threshold=0.0,
    )

    attributes = extractor.extract(7, crop)

    upper = next(
        attribute
        for attribute in attributes
        if attribute.category == "upper_body"
    )
    lower = next(
        attribute
        for attribute in attributes
        if attribute.category == "lower_body"
    )
    assert upper.item_type == "t_shirt"
    assert upper.color == "blue"
    assert lower.item_type in {"pants", "jeans", "shorts", "skirt"}
    assert lower.color in {"blue", "black"}
    assert upper.source == "clip_zero_shot"


def test_clip_zero_shot_rejects_missing_crop(tmp_path):
    extractor = CLIPZeroShotAttributeExtractor(
        FakeClipEmbedder(),
        confidence_threshold=0.2,
    )

    try:
        extractor.extract(1, tmp_path / "missing.jpg")
    except FileNotFoundError:
        return
    raise AssertionError("Missing crop should raise FileNotFoundError.")
