from typing import List

from .models import (
    ItemCondition,
    PersonAttribute,
    PersonDemographicAttribute,
    PersonSearchCondition,
    VisualAttributeExtraction,
)
from .taxonomy import normalize_condition


def condition_to_attributes(
    detection_id: int,
    condition: PersonSearchCondition,
    *,
    confidence: float = 1.0,
    source: str = "vision",
) -> List[PersonAttribute]:
    """Map normalized condition fields to rows in ``person_attribute``.

    ``ItemCondition.colors`` is a list for LLM queries, while the database
    stores one color per row so each attribute remains independently indexed.
    """

    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be between 0 and 1.")

    normalized = normalize_condition(condition)
    attributes: List[PersonAttribute] = []
    for group_name in ("clothing", "accessories"):
        for item in getattr(normalized, group_name):
            colors = item.colors or [None]
            for color in colors:
                attributes.append(
                    PersonAttribute(
                        detection_id=detection_id,
                        attribute_group=group_name,
                        category=item.category,
                        color=color,
                        item_type=item.item_type or None,
                        confidence=confidence,
                        source=source,
                    )
                )
    deduplicated = {}
    for attribute in attributes:
        key = (
            attribute.detection_id, attribute.attribute_group, attribute.category,
            attribute.color, attribute.item_type, attribute.source,
        )
        previous = deduplicated.get(key)
        if previous is None or (attribute.confidence or 0) > (previous.confidence or 0):
            deduplicated[key] = attribute
    return list(deduplicated.values())


def extraction_to_attributes(
    detection_id: int,
    extraction: VisualAttributeExtraction,
    source: str,
) -> List[PersonAttribute]:
    """Convert validated vision predictions into the existing attribute rows."""

    attributes: List[PersonAttribute] = []
    for group_name in ("clothing", "accessories"):
        for item in getattr(extraction, group_name):
            condition = PersonSearchCondition(
                **{
                    group_name: [
                        ItemCondition(
                            category=item.category,
                            colors=item.colors,
                            item_type=item.item_type,
                        )
                    ]
                }
            )
            attributes.extend(
                condition_to_attributes(
                    detection_id,
                    condition,
                    confidence=item.confidence,
                    source=source,
                )
            )
    deduplicated = {}
    for attribute in attributes:
        key = (
            attribute.detection_id, attribute.attribute_group, attribute.category,
            attribute.color, attribute.item_type, attribute.source,
        )
        previous = deduplicated.get(key)
        if previous is None or (attribute.confidence or 0) > (previous.confidence or 0):
            deduplicated[key] = attribute
    return list(deduplicated.values())


def extraction_to_demographic(
    detection_id: int,
    extraction: VisualAttributeExtraction,
    source: str,
) -> PersonDemographicAttribute | None:
    """Return a demographic row only when at least one estimate is confident enough to exist."""

    if extraction.apparent_gender is None and extraction.age_group is None:
        return None
    return PersonDemographicAttribute(
        detection_id=detection_id,
        apparent_gender=extraction.apparent_gender,
        age_group=extraction.age_group,
        gender_confidence=extraction.gender_confidence,
        age_confidence=extraction.age_confidence,
        source=source,
    )
