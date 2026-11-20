import json
from types import SimpleNamespace

import pytest
from PIL import Image

from person_searcher.vision.vlm_attributes import VLMAttributeExtractor


class FakeVLM:
    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        payload = self.payloads.pop(0) if len(self.payloads) > 1 else self.payloads[0]
        content = payload if isinstance(payload, str) else json.dumps(payload)
        return SimpleNamespace(message=SimpleNamespace(content=content))


def answer(upper=("black", "padded_coat", True), lower=("blue", "jeans", True), bag=(False, "unknown", "")):
    return {
        "upper": {"visible": upper[2], "color": upper[0], "item_type": upper[1]},
        "lower": {"visible": lower[2], "color": lower[0], "item_type": lower[1]},
        "bag": {"present": bag[0], "color": bag[1], "item_type": bag[2]},
    }


@pytest.fixture
def crop(tmp_path):
    path = tmp_path / "crop.jpg"
    Image.new("RGB", (120, 300), (20, 20, 20)).save(path)
    return path


def test_two_clothing_attributes_from_one_crop(crop):
    client = FakeVLM([answer()])
    extractor = VLMAttributeExtractor(samples=3, client=client)
    details = extractor.extract_with_details(7, crop)
    rows = {(a.category, a.color, a.item_type, a.confidence) for a in details.attributes}
    # padded_coat is outerwear; agreement 2/2 -> c_p 1.0; early stop after two calls
    assert rows == {("outerwear", "black", "padded_coat", 1.0), ("lower_body", "blue", "jeans", 1.0)}
    assert details.llm_calls == 2
    assert all(a.source == "vlm:qwen2.5vl:3b" and a.detection_id == 7 for a in details.attributes)
    assert "images" in client.calls[0]["messages"][0]


def test_lower_only_when_upper_hidden(crop):
    client = FakeVLM([answer(upper=("unknown", "", False))])
    attributes = VLMAttributeExtractor(client=client).extract(1, crop)
    assert [a.category for a in attributes] == ["lower_body"]


def test_no_accessory_gives_no_bag_row(crop):
    attributes = VLMAttributeExtractor(client=FakeVLM([answer()])).extract(1, crop)
    assert all(a.category != "bag" for a in attributes)


def test_bag_row_when_present(crop):
    client = FakeVLM([answer(bag=(True, "yellow", "backpack"))])
    attributes = VLMAttributeExtractor(client=client).extract(1, crop)
    bag = [a for a in attributes if a.category == "bag"][0]
    assert (bag.attribute_group, bag.item_type, bag.color) == ("accessories", "backpack", "yellow")


def test_disagreement_lowers_perception_confidence(crop):
    client = FakeVLM([
        answer(upper=("navy", "coat", True)),
        answer(upper=("black", "coat", True)),
        answer(upper=("navy", "coat", True)),
    ])
    details = VLMAttributeExtractor(samples=3, client=client).extract_with_details(1, crop)
    coat = [a for a in details.attributes if a.category == "outerwear"][0]
    assert coat.color == "navy"
    assert coat.confidence == pytest.approx(0.6667, abs=1e-3)
    assert details.agreement["upper.item_type"] == 1.0


def test_unknown_color_is_stored_as_null(crop):
    client = FakeVLM([answer(upper=("unknown", "hoodie", True))])
    attributes = VLMAttributeExtractor(client=client).extract(1, crop)
    hoodie = [a for a in attributes if a.item_type == "hoodie"][0]
    assert hoodie.category == "upper_body" and hoodie.color is None


def test_confidence_threshold_filters_rows(crop):
    client = FakeVLM([answer(lower=("gray", "pants", True)), answer(lower=("black", "skirt", True)),
                      answer(lower=("blue", "jeans", True))])
    attributes = VLMAttributeExtractor(samples=3, confidence_threshold=0.5, client=client).extract(1, crop)
    assert all(a.category != "lower_body" for a in attributes)


def test_invalid_json_is_rejected(crop):
    with pytest.raises(ValueError):
        VLMAttributeExtractor(samples=2, client=FakeVLM(["not json"])).extract(1, crop)


def test_missing_crop_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        VLMAttributeExtractor(client=FakeVLM([answer()])).extract(1, tmp_path / "missing.jpg")


def test_image_is_downscaled_before_sending(tmp_path):
    path = tmp_path / "big.jpg"
    Image.new("RGB", (400, 1000)).save(path)
    client = FakeVLM([answer()])
    VLMAttributeExtractor(max_side=256, samples=1, client=client).extract(1, path)
    from io import BytesIO

    sent = client.calls[0]["messages"][0]["images"][0]
    assert max(Image.open(BytesIO(sent)).size) == 256


def test_small_crop_scales_down_perception_confidence(tmp_path):
    path = tmp_path / "tiny.jpg"
    Image.new("RGB", (40, 80)).save(path)
    details = VLMAttributeExtractor(reference_height=160, client=FakeVLM([answer()])).extract_with_details(1, path)
    assert details.agreement["resolution_factor"] == 0.5
    assert all(a.confidence == 0.5 for a in details.attributes)


def test_cue_extractor_stores_pattern_shoes_and_hat_rows(crop):
    from person_searcher.vision.vlm_attributes import VLMCueExtractor

    cue = {"upper_pattern": "logo_text", "shoes_visible": True, "shoes_color": "white",
           "hat": "cap", "hat_color": "navy"}
    details = VLMCueExtractor(client=FakeVLM([cue])).extract_with_details(3, crop)
    rows = {(a.category, a.item_type, a.color) for a in details.attributes}
    assert rows == {("upper_pattern", "logo_text", None), ("shoes", "shoes", "white"), ("hat", "cap", "navy")}
    assert all(a.source == "vlm-cues:qwen2.5vl:3b" for a in details.attributes)
    assert details.llm_calls == 2  # early stop on identical cue answers


def test_cue_extractor_skips_unknown_and_absent(crop):
    from person_searcher.vision.vlm_attributes import VLMCueExtractor

    cue = {"upper_pattern": "unknown", "shoes_visible": False, "shoes_color": "unknown",
           "hat": "none", "hat_color": "unknown"}
    assert VLMCueExtractor(client=FakeVLM([cue])).extract(3, crop) == []
