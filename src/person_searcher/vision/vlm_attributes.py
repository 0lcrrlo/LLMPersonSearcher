"""Clothing attribute extraction from person crops with a local VLM (Ollama).

Only the attributes the search pipeline consumes are extracted:

* upper  - the outermost upper-body garment (coat/jacket if worn): color, type
* lower  - what covers the legs: color, type
* bag    - presence, type, color

The perception certainty ``c_p`` stored in ``person_attribute.confidence`` is
*not* the model's self-reported confidence.  The crop is sampled k times and
c_p is the agreement of the majority answer (the same self-consistency idea
used for the knowledge certainty c_k).  Sampling stops after two identical
answers.  A row's confidence is the minimum agreement of its fields, scaled
by a resolution factor min(1, crop height / reference_height): a model can be
consistently wrong on a tiny, blurry crop, which agreement alone cannot see.
"""

import io
import json
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from PIL import Image
from pydantic import BaseModel

from person_searcher.domain.models import PersonAttribute
from person_searcher.domain.vocabulary import COLORS

ColorOrUnknown = Literal[(*COLORS, "unknown")]  # type: ignore[valid-type]
UpperType = Literal[
    "", "t_shirt", "shirt", "hoodie", "sweater", "dress",
    "jacket", "coat", "padded_coat", "anorak",
]
LowerType = Literal["", "pants", "jeans", "leggings", "shorts", "skirt"]
BagType = Literal["", "backpack", "cross_body_bag", "tote_bag", "bag"]

OUTERWEAR_TYPES = {"jacket", "coat", "padded_coat", "anorak"}


class UpperGarment(BaseModel):
    visible: bool
    color: ColorOrUnknown
    item_type: UpperType


class LowerGarment(BaseModel):
    visible: bool
    color: ColorOrUnknown
    item_type: LowerType


class Bag(BaseModel):
    present: bool
    color: ColorOrUnknown
    item_type: BagType


class VLMPersonAttributes(BaseModel):
    upper: UpperGarment
    lower: LowerGarment
    bag: Bag


PROMPT = (
    "This is a cropped image of one person from a subway CCTV camera. "
    "Describe their clothing using only the JSON schema.\n"
    "- upper: the OUTERMOST garment on the upper body. If a coat, padded coat or "
    "jacket is worn, report that, not the shirt underneath. A one-piece dress is 'dress'.\n"
    "- lower: what covers the legs. The skirt part of a dress counts as 'skirt'.\n"
    "- bag: any bag the person carries or wears.\n"
    "- color: the dominant color of that garment itself. Ignore bags, hands, "
    "held objects and the background when judging clothing color.\n"
    "- Use color 'unknown' and an empty item_type when the part is hidden or you "
    "are not sure. Set visible/present to false when it cannot be seen."
)


@dataclass
class ExtractionDetails:
    attributes: List[PersonAttribute]
    samples: List[Dict[str, Any]] = field(default_factory=list)
    agreement: Dict[str, float] = field(default_factory=dict)
    llm_calls: int = 0
    latency_ms: float = 0.0


class VLMAttributeExtractor:
    """``PersonAttributeExtractor`` implementation backed by an Ollama VLM."""

    def __init__(
        self,
        *,
        model: str = "qwen2.5vl:3b",
        samples: int = 3,
        temperature: float = 0.6,
        max_side: int = 448,
        confidence_threshold: float = 0.0,
        early_stop: bool = True,
        reference_height: int = 160,
        client: Any = None,
    ) -> None:
        if samples < 1:
            raise ValueError("samples must be at least 1.")
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1.")
        self.model = model
        self.samples = samples
        self.temperature = temperature if samples > 1 else 0.0
        self.max_side = max_side
        self.confidence_threshold = confidence_threshold
        self.early_stop = early_stop
        self.reference_height = reference_height
        self._client = client

    @property
    def source(self) -> str:
        return f"vlm:{self.model}"

    @property
    def client(self) -> Any:
        if self._client is None:
            import ollama

            self._client = ollama
        return self._client

    def extract(self, detection_id: int, crop_path: Path) -> List[PersonAttribute]:
        return self.extract_with_details(detection_id, crop_path).attributes

    def extract_with_details(self, detection_id: int, crop_path: Path) -> ExtractionDetails:
        if not crop_path.is_file():
            raise FileNotFoundError(f"Crop does not exist: {crop_path}")
        started = time.perf_counter()
        image_bytes, height = self._load(crop_path)
        quality = min(1.0, height / self.reference_height) if self.reference_height else 1.0
        samples: List[Dict[str, Any]] = []
        calls = 0
        for index in range(self.samples):
            calls += 1
            sample = self._sample(image_bytes, seed=index)
            if sample is not None:
                samples.append(sample)
            if self.early_stop and len(samples) == 2 and self._core_key(samples[0]) == self._core_key(samples[1]):
                break
        if not samples:
            raise ValueError(f"VLM returned no valid attributes for: {crop_path}")
        attributes, agreement = self._aggregate(detection_id, samples, quality)
        agreement["resolution_factor"] = round(quality, 4)
        return ExtractionDetails(
            attributes=[a for a in attributes if (a.confidence or 0.0) >= self.confidence_threshold],
            samples=samples,
            agreement=agreement,
            llm_calls=calls,
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
        )

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _core_key(sample: Dict[str, Any]) -> Tuple:
        return _core(sample)

    def _load(self, crop_path: Path) -> Tuple[bytes, int]:
        with Image.open(crop_path) as image:
            rgb = image.convert("RGB")
            height = rgb.height
            rgb.thumbnail((self.max_side, self.max_side))
            buffer = io.BytesIO()
            rgb.save(buffer, format="JPEG", quality=92)
        return buffer.getvalue(), height

    def _sample(self, image_bytes: bytes, *, seed: int) -> Optional[Dict[str, Any]]:
        try:
            response = self.client.chat(
                model=self.model,
                messages=[{"role": "user", "content": PROMPT, "images": [image_bytes]}],
                format=VLMPersonAttributes.model_json_schema(),
                options={"temperature": self.temperature, "seed": seed},
            )
            parsed = VLMPersonAttributes.model_validate(json.loads(response.message.content))
        except (json.JSONDecodeError, TypeError, ValueError, AttributeError):
            return None
        return parsed.model_dump()

    def _aggregate(
        self, detection_id: int, samples: List[Dict[str, Any]], quality: float = 1.0
    ) -> Tuple[List[PersonAttribute], Dict[str, float]]:
        attributes: List[PersonAttribute] = []
        agreement: Dict[str, float] = {}
        for slot, flag in (("upper", "visible"), ("lower", "visible"), ("bag", "present")):
            parts = [sample[slot] for sample in samples]
            present, present_agree = _majority([part[flag] for part in parts])
            agreement[f"{slot}.{flag}"] = present_agree
            if not present:
                continue
            kept = [part for part in parts if part[flag]]
            color, color_agree = _majority([part["color"] for part in kept])
            item_type, type_agree = _majority([part["item_type"] for part in kept])
            agreement[f"{slot}.color"] = color_agree
            agreement[f"{slot}.item_type"] = type_agree
            if slot == "bag":
                category, group = "bag", "accessories"
                confidence = min(present_agree, type_agree)
            else:
                category = (
                    "outerwear" if item_type in OUTERWEAR_TYPES
                    else "upper_body" if slot == "upper" else "lower_body"
                )
                group = "clothing"
                confidence = min(present_agree, color_agree, type_agree)
            attributes.append(
                PersonAttribute(
                    detection_id=detection_id,
                    attribute_group=group,
                    category=category,
                    color=None if color == "unknown" else color,
                    item_type=item_type or None,
                    confidence=round(confidence * quality, 4),
                    source=self.source,
                )
            )
        return attributes, agreement


# PDF interface name (PersonAttribute_Extraction_Team_Handoff, section 7).
PersonAttributeExtractor = VLMAttributeExtractor


# ---------------------------------------------------------------- fine cues
# Winter Korean CCTV is dominated by black clothing, so colour alone leaves
# large ties.  These cues are what clarifying questions ask about.
Pattern = Literal["unknown", "solid", "striped", "checked", "logo_text", "print"]
HatType = Literal["none", "cap", "beanie", "other_hat"]


class CueAnswer(BaseModel):
    upper_pattern: Pattern
    shoes_visible: bool
    shoes_color: ColorOrUnknown
    hat: HatType
    hat_color: ColorOrUnknown


CUE_PROMPT = (
    "This is a cropped image of one person from a subway CCTV camera. "
    "Answer only with the JSON schema.\n"
    "- upper_pattern: pattern of the OUTERMOST upper garment: solid (plain), striped, "
    "checked, logo_text (a logo, letters or a small emblem), print (pictures or an "
    "all-over pattern). Use unknown if you cannot tell.\n"
    "- shoes_visible / shoes_color: the main color of the shoes; unknown if hidden.\n"
    "- hat: none, cap, beanie or other_hat; hat_color its color (unknown if none)."
)


class VLMCueExtractor(VLMAttributeExtractor):
    """Fine cues (upper pattern, shoe colour, hat) stored as extra rows:
    category ``upper_pattern`` (item_type = pattern), ``shoes`` (color) and
    ``hat`` (item_type = hat kind, color).  c_p uses the same agreement x
    resolution rule as the clothing extractor."""

    @property
    def source(self) -> str:
        return f"vlm-cues:{self.model}"

    @staticmethod
    def _core_key(sample: Dict[str, Any]) -> Tuple:
        return (sample["upper_pattern"], sample["shoes_visible"], sample["shoes_color"], sample["hat"])

    def _sample(self, image_bytes: bytes, *, seed: int) -> Optional[Dict[str, Any]]:
        try:
            response = self.client.chat(
                model=self.model,
                messages=[{"role": "user", "content": CUE_PROMPT, "images": [image_bytes]}],
                format=CueAnswer.model_json_schema(),
                options={"temperature": self.temperature, "seed": seed},
            )
            parsed = CueAnswer.model_validate(json.loads(response.message.content))
        except (json.JSONDecodeError, TypeError, ValueError, AttributeError):
            return None
        return parsed.model_dump()

    def _aggregate(
        self, detection_id: int, samples: List[Dict[str, Any]], quality: float = 1.0
    ) -> Tuple[List[PersonAttribute], Dict[str, float]]:
        attributes: List[PersonAttribute] = []
        agreement: Dict[str, float] = {}
        pattern, pattern_agree = _majority([s["upper_pattern"] for s in samples])
        agreement["upper_pattern"] = pattern_agree
        if pattern != "unknown":
            attributes.append(PersonAttribute(
                detection_id=detection_id, attribute_group="clothing", category="upper_pattern",
                color=None, item_type=pattern, confidence=round(pattern_agree * quality, 4),
                source=self.source,
            ))
        visible, visible_agree = _majority([s["shoes_visible"] for s in samples])
        agreement["shoes_visible"] = visible_agree
        if visible:
            color, color_agree = _majority([s["shoes_color"] for s in samples if s["shoes_visible"]])
            agreement["shoes_color"] = color_agree
            if color != "unknown":
                attributes.append(PersonAttribute(
                    detection_id=detection_id, attribute_group="accessories", category="shoes",
                    color=color, item_type="shoes",
                    confidence=round(min(visible_agree, color_agree) * quality, 4), source=self.source,
                ))
        hat, hat_agree = _majority([s["hat"] for s in samples])
        agreement["hat"] = hat_agree
        if hat != "none":
            color, _ = _majority([s["hat_color"] for s in samples if s["hat"] != "none"])
            attributes.append(PersonAttribute(
                detection_id=detection_id, attribute_group="accessories", category="hat",
                color=None if color == "unknown" else color, item_type=hat,
                confidence=round(hat_agree * quality, 4), source=self.source,
            ))
        return attributes, agreement


# ---------------------------------------------------------- person cues
# Apparent gender and age group: what a witness says first ("40대 남자"), and
# independent of the (mostly black) clothing.  Appearance only, never identity.
GenderOrUnknown = Literal["female", "male", "unknown"]
AgeOrUnknown = Literal["child", "teen", "young_adult", "middle_aged", "older", "unknown"]


class PersonAnswer(BaseModel):
    apparent_gender: GenderOrUnknown
    age_group: AgeOrUnknown


PERSON_PROMPT = (
    "This is a cropped image of one person from a subway CCTV camera. "
    "Answer only with the JSON schema, judging appearance only (hair, build, "
    "clothing style, posture).\n"
    "- apparent_gender: female or male as they appear; unknown if you cannot tell.\n"
    "- age_group: child (under about 13), teen (13-19), young_adult (20s-30s), "
    "middle_aged (40s-50s), older (60 and over); unknown if you cannot tell."
)


class VLMPersonExtractor(VLMAttributeExtractor):
    """Apparent gender / age group stored as rows of group ``person``:
    category ``gender`` or ``age_group`` with the value in item_type.
    c_p is the sample agreement x resolution factor, as for clothing."""

    @property
    def source(self) -> str:
        return f"vlm-person:{self.model}"

    @staticmethod
    def _core_key(sample: Dict[str, Any]) -> Tuple:
        return (sample["apparent_gender"], sample["age_group"])

    def _sample(self, image_bytes: bytes, *, seed: int) -> Optional[Dict[str, Any]]:
        try:
            response = self.client.chat(
                model=self.model,
                messages=[{"role": "user", "content": PERSON_PROMPT, "images": [image_bytes]}],
                format=PersonAnswer.model_json_schema(),
                options={"temperature": self.temperature, "seed": seed},
            )
            parsed = PersonAnswer.model_validate(json.loads(response.message.content))
        except (json.JSONDecodeError, TypeError, ValueError, AttributeError):
            return None
        return parsed.model_dump()

    def _aggregate(
        self, detection_id: int, samples: List[Dict[str, Any]], quality: float = 1.0
    ) -> Tuple[List[PersonAttribute], Dict[str, float]]:
        attributes: List[PersonAttribute] = []
        agreement: Dict[str, float] = {}
        for field_name, category in (("apparent_gender", "gender"), ("age_group", "age_group")):
            value, agree = _majority([s[field_name] for s in samples])
            agreement[category] = agree
            if value != "unknown":
                attributes.append(PersonAttribute(
                    detection_id=detection_id, attribute_group="person", category=category,
                    color=None, item_type=value, confidence=round(agree * quality, 4),
                    source=self.source,
                ))
        return attributes, agreement


def _core(sample: Dict[str, Any]) -> Tuple:
    """Fields that drive c_p; bag color does not, so it cannot block early stop."""

    upper, lower, bag = sample["upper"], sample["lower"], sample["bag"]
    return (
        upper["visible"], upper["color"], upper["item_type"],
        lower["visible"], lower["color"], lower["item_type"],
        bag["present"], bag["item_type"] if bag["present"] else "",
    )


def _majority(values: List[Any]) -> Tuple[Any, float]:
    counts = Counter(json.dumps(value, sort_keys=True) for value in values)
    key, count = counts.most_common(1)[0]
    return json.loads(key), round(count / len(values), 4)
