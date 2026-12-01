"""Uncertainty-weighted constraint graph produced from a witness-style query.

A query is a small graph rooted at the searched person::

    person --has--> item(outerwear, padded_coat, [navy|black], c_s=0.4)
    person --NOT--> item(hat)
    item(outerwear) --layered_over--> item(upper_body, shirt, white)

Every item node carries two query-side certainties:

* ``speaker_certainty`` (c_s): how sure the witness sounded
  (Korean hedge cues: 아마, ~것 같다, ~일 수도, 분명 ...).
* ``knowledge_certainty`` (c_k): how sure the system is about the meaning of
  the surface term (1.0 for the fixed lexicon, the verification score for a
  self-learned term).

The executor multiplies them into one edge weight ``w = c_s * c_k`` and
combines it with the perception confidence ``c_p`` stored on each
``person_attribute`` row.
"""

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from .models import ItemCondition, PersonSearchCondition

Polarity = Literal["positive", "negative", "unknown"]
CertaintyLevel = Literal["certain", "plain", "probable", "possible"]

CERTAINTY_VALUE: Dict[str, float] = {
    "certain": 1.0,
    "plain": 0.9,
    "probable": 0.6,
    "possible": 0.4,
}


def certainty_level(value: float) -> str:
    """Map a numeric certainty back to the nearest named level."""

    return min(CERTAINTY_VALUE, key=lambda level: abs(CERTAINTY_VALUE[level] - value))


class ItemNode(BaseModel):
    node_id: str
    group: Literal["clothing", "accessories", "person"]
    category: str
    item_type: str = ""
    colors: List[str] = Field(default_factory=list)
    modifiers: List[str] = Field(default_factory=list)
    surface: str = Field(default="", description="Original Korean expression")
    polarity: Polarity = "positive"
    speaker_certainty: float = Field(default=0.9, ge=0.0, le=1.0)
    knowledge_certainty: float = Field(default=1.0, ge=0.0, le=1.0)
    clip_prompt: str = Field(
        default="",
        description="English phrase for modifiers the schema cannot express",
    )
    evidence: str = ""
    notes: List[str] = Field(default_factory=list)

    @property
    def weight(self) -> float:
        return round(self.speaker_certainty * self.knowledge_certainty, 6)

    def has_attribute_constraint(self) -> bool:
        return bool(self.category or self.colors or self.item_type)


class Relation(BaseModel):
    source: str
    target: str
    type: Literal["layered_over"] = "layered_over"


class ConstraintGraph(BaseModel):
    query: str = ""
    items: List[ItemNode] = Field(default_factory=list)
    relations: List[Relation] = Field(default_factory=list)

    def item(self, node_id: str) -> Optional[ItemNode]:
        for item in self.items:
            if item.node_id == node_id:
                return item
        return None

    def inner_layers(self) -> List[str]:
        return [relation.target for relation in self.relations]

    def to_condition(self) -> PersonSearchCondition:
        """Flatten to the legacy schema (positive items only, certainty lost)."""

        clothing: List[ItemCondition] = []
        accessories: List[ItemCondition] = []
        for item in self.items:
            if item.polarity != "positive":
                continue
            condition = ItemCondition(
                category=item.category,
                colors=list(item.colors),
                item_type=item.item_type,
            )
            (clothing if item.group == "clothing" else accessories).append(condition)
        return PersonSearchCondition(clothing=clothing, accessories=accessories)

    def to_dot(self) -> str:
        """Graphviz source, handy for the paper's architecture figure."""

        lines = ["digraph query {", '  person [shape=doublecircle, label="person"];']
        for item in self.items:
            label = item.category
            if item.item_type:
                label += f"\\n{item.item_type}"
            if item.colors:
                label += f"\\n[{' | '.join(item.colors)}]"
            if item.modifiers:
                label += f"\\n+{','.join(item.modifiers)}"
            edge_label = {
                "positive": f"has w={item.weight:.2f}",
                "negative": f"NOT w={item.weight:.2f}",
                "unknown": "unknown",
            }[item.polarity]
            style = "dashed" if item.polarity == "unknown" else "solid"
            lines.append(f'  "{item.node_id}" [shape=box, label="{label}"];')
            lines.append(
                f'  person -> "{item.node_id}" [label="{edge_label}", style={style}];'
            )
        for relation in self.relations:
            lines.append(
                f'  "{relation.source}" -> "{relation.target}" '
                f'[label="{relation.type}", style=dotted];'
            )
        lines.append("}")
        return "\n".join(lines)
