"""Parse a Korean witness-style query into an uncertainty-weighted graph.

Pipeline for each query::

    LLM (qwen2.5) -> items with surface / colors / polarity / certainty
       |                                  ^
       |   rule cue analysis (hedge.py) --+  cross-check: min(certainty),
       |                                     unknown-cue override,
       |                                     polarity conflict -> soft cap
       v
    surface term -> fixed lexicon (c_k = 1.0)
                 -> self-learning decomposer (c_k = verified score)
       v
    ConstraintGraph (items + layered_over relations)
"""

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from person_searcher.domain.constraint_graph import (
    CERTAINTY_VALUE,
    ConstraintGraph,
    ItemNode,
    Relation,
)
from person_searcher.domain.fashion_graph import FashionConceptGraph
from person_searcher.domain.vocabulary import (
    GROUP_OF_CATEGORY,
    KOREAN_COLOR_LEXICON,
    Category,
    Color,
    ItemType,
    normalize_color,
)
from person_searcher.query.hedge import analyze_span, clauses_mentioning
from person_searcher.query.term_decomposer import TermDecomposer

POLARITY_CONFLICT_CAP = 0.6
UNRESOLVED_KNOWLEDGE_CERTAINTY = 0.5


class LLMItem(BaseModel):
    surface: str = Field(description="Garment or accessory word exactly as written")
    category: Category
    item_type: ItemType = ""
    colors: List[Color] = Field(default_factory=list)
    polarity: Literal["positive", "negative", "unknown"] = "positive"
    certainty: Literal["certain", "plain", "probable", "possible"] = "plain"
    evidence: str = Field(default="", description="Exact span copied from the query")
    worn_inside: str = Field(
        default="",
        description="surface of the outer item if this item is worn under it",
    )


class LLMGraph(BaseModel):
    items: List[LLMItem] = Field(default_factory=list)


FEW_SHOT = (
    (
        "회색 후드티 위에 검은 코트를 걸친 사람, 운동화는 흰색이었어요",
        {
            "items": [
                {"surface": "후드티", "category": "upper_body", "item_type": "hoodie",
                 "colors": ["gray"], "polarity": "positive", "certainty": "plain",
                 "evidence": "회색 후드티", "worn_inside": "코트"},
                {"surface": "코트", "category": "outerwear", "item_type": "coat",
                 "colors": ["black"], "polarity": "positive", "certainty": "plain",
                 "evidence": "검은 코트를 걸친", "worn_inside": ""},
                {"surface": "운동화", "category": "shoes", "item_type": "shoes",
                 "colors": ["white"], "polarity": "positive", "certainty": "plain",
                 "evidence": "운동화는 흰색이었어요", "worn_inside": ""},
            ]
        },
    ),
    (
        "아마 초록색 치마였던 것 같고 가방은 안 멨어요",
        {
            "items": [
                {"surface": "치마", "category": "lower_body", "item_type": "skirt",
                 "colors": ["green"], "polarity": "positive", "certainty": "probable",
                 "evidence": "아마 초록색 치마였던 것 같고", "worn_inside": ""},
                {"surface": "가방", "category": "bag", "item_type": "bag",
                 "colors": [], "polarity": "negative", "certainty": "plain",
                 "evidence": "가방은 안 멨어요", "worn_inside": ""},
            ]
        },
    ),
    (
        "베이지 셔츠였는지 흰 셔츠였는지 헷갈려요, 모자는 기억이 안 나요",
        {
            "items": [
                {"surface": "셔츠", "category": "upper_body", "item_type": "shirt",
                 "colors": ["beige", "white"], "polarity": "positive",
                 "certainty": "possible",
                 "evidence": "베이지 셔츠였는지 흰 셔츠였는지 헷갈려요", "worn_inside": ""},
                {"surface": "모자", "category": "hat", "item_type": "hat",
                 "colors": [], "polarity": "unknown", "certainty": "plain",
                 "evidence": "모자는 기억이 안 나요", "worn_inside": ""},
            ]
        },
    ),
)

SYSTEM_PROMPT = (
    "You parse Korean eyewitness descriptions of a person in CCTV footage into "
    "a list of clothing and accessory items. Return only the JSON schema.\n"
    "Rules:\n"
    "- One item per garment or accessory. If the witness hesitates between "
    "colors of the same garment, put all candidate colors in one item.\n"
    "- surface: the garment word as written in the query, without color words "
    "(e.g. '롱패딩', '버뮤다 팬츠', '상의').\n"
    "- item_type: the closest allowed generic type, or empty if only a body "
    "region is mentioned.\n"
    "- colors: only colors the witness mentions. '어두운' means black, navy, gray; "
    "'밝은' means white, beige.\n"
    "- polarity: negative if the witness says the person was NOT wearing it; "
    "unknown if the witness says they do not remember or did not see it.\n"
    "- certainty: certain (분명, 확실히), plain (no hedge), probable (아마, ~것 같다, "
    "~듯), possible (~일 수도, 헷갈려, 확실하지 않아).\n"
    "- evidence: copy the exact words of the query that describe the item.\n"
    "- worn_inside: surface of the outer garment when this item is worn under it.\n"
    "- Never add items that are not mentioned.\n"
    "Examples:\n"
    + "\n".join(
        f"Query: {query}\nJSON: {json.dumps(answer, ensure_ascii=False)}"
        for query, answer in FEW_SHOT
    )
)


@dataclass
class ParseTrace:
    raw_llm: Dict[str, object]
    llm_only_graph: ConstraintGraph
    latency_ms: float
    llm_calls: int
    term_resolutions: List[Dict[str, object]] = field(default_factory=list)


class OllamaGraphParser:
    def __init__(
        self,
        *,
        model: str = "qwen2.5:7b",
        decomposer: Optional[TermDecomposer] = None,
        graph: Optional[FashionConceptGraph] = None,
        client: Any = None,
        fusion: str = "asymmetric",
    ) -> None:
        # asymmetric: cue rules may only lower certainty (hedges); polarity is the LLM's.
        # symmetric (previous): rules may also override polarity and cap certainty on conflict.
        if fusion not in {"asymmetric", "symmetric"}:
            raise ValueError("fusion must be asymmetric or symmetric")
        self.fusion = fusion
        self.model = model
        self.decomposer = decomposer
        self.graph = graph or FashionConceptGraph()
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            import ollama

            self._client = ollama
        return self._client

    def parse(self, query: str) -> ConstraintGraph:
        return self.parse_with_trace(query)[0]

    def parse_with_trace(self, query: str) -> "tuple[ConstraintGraph, ParseTrace]":
        if not query.strip():
            raise ValueError("Search query must not be empty.")
        started = time.perf_counter()
        response = self.client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Query: {query}"},
            ],
            format=LLMGraph.model_json_schema(),
            options={"temperature": 0.0},
        )
        try:
            raw = json.loads(response.message.content)
            llm_graph = LLMGraph.model_validate(raw)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            raise ValueError("Ollama returned an invalid constraint graph.") from exc

        llm_calls = 1
        resolutions: List[Dict[str, object]] = []
        fused_items: List[ItemNode] = []
        llm_only_items: List[ItemNode] = []
        surface_to_id: Dict[str, str] = {}
        for index, llm_item in enumerate(llm_graph.items):
            node_id = f"i{index}"
            surface = _strip_colors(llm_item.surface) or llm_item.surface.strip()
            surface_to_id["".join(surface.split())] = node_id
            base = self._knowledge(surface, llm_item, resolutions)
            llm_calls += int(base.pop("llm_calls"))
            colors = _dedupe(
                color
                for color in (normalize_color(value) for value in llm_item.colors)
                if color
            )
            llm_certainty = CERTAINTY_VALUE[llm_item.certainty]

            llm_only_items.append(
                ItemNode(
                    node_id=node_id,
                    colors=colors,
                    surface=surface,
                    polarity=llm_item.polarity,
                    speaker_certainty=llm_certainty,
                    evidence=llm_item.evidence,
                    **base,
                )
            )

            speaker, polarity, notes = self._fuse_speaker(
                self.fusion,
                query, surface, llm_item, llm_certainty
            )
            fused_items.append(
                ItemNode(
                    node_id=node_id,
                    colors=colors,
                    surface=surface,
                    polarity=polarity,
                    speaker_certainty=speaker,
                    evidence=llm_item.evidence,
                    notes=notes + base.get("notes", []),
                    **{key: value for key, value in base.items() if key != "notes"},
                )
            )

        relations = []
        for index, llm_item in enumerate(llm_graph.items):
            outer = "".join(_strip_colors(llm_item.worn_inside).split())
            if outer and outer in surface_to_id and surface_to_id[outer] != f"i{index}":
                relations.append(Relation(source=surface_to_id[outer], target=f"i{index}"))

        fused = ConstraintGraph(query=query, items=fused_items, relations=relations)
        llm_only = ConstraintGraph(query=query, items=llm_only_items, relations=relations)
        trace = ParseTrace(
            raw_llm=raw,
            llm_only_graph=llm_only,
            latency_ms=round((time.perf_counter() - started) * 1000, 3),
            llm_calls=llm_calls,
            term_resolutions=resolutions,
        )
        return fused, trace

    # ---------------------------------------------------------------- helpers
    def _knowledge(
        self,
        surface: str,
        llm_item: LLMItem,
        resolutions: List[Dict[str, object]],
    ) -> Dict[str, object]:
        """Resolve the surface term; fills category/type/modifiers and c_k."""

        lexical = self.graph.lookup(surface)
        if lexical is not None:
            category, item_type, modifiers = lexical
            return {
                "group": GROUP_OF_CATEGORY[category],
                "category": category,
                "item_type": item_type,
                "modifiers": list(modifiers),
                "knowledge_certainty": 1.0,
                "clip_prompt": "",
                "llm_calls": 0,
                "notes": [],
            }

        if self.decomposer is not None and surface:
            try:
                resolved = self.decomposer.resolve(surface)
            except ValueError:
                resolved = None
            if resolved is not None:
                resolutions.append(
                    {
                        "term": surface,
                        "category": resolved.category,
                        "base_type": resolved.base_type,
                        "modifiers": resolved.modifiers,
                        "knowledge_certainty": resolved.knowledge_certainty,
                        "learning_status": resolved.learning_status,
                        "cache_hit": resolved.cache_hit,
                        "latency_ms": resolved.latency_ms,
                    }
                )
                category = resolved.category
                item_type = resolved.base_type
                certainty = resolved.knowledge_certainty
                notes = [f"term:{resolved.learning_status}"]
                if resolved.learning_status == "rejected":
                    head = self.graph.head_noun(surface)
                    if head is not None:
                        category, item_type, certainty = head.category, head.item_type, 0.8
                        notes.append(f"head_noun_fallback:{head.surface}")
                    else:
                        item_type = ""
                return {
                    "group": GROUP_OF_CATEGORY.get(category, "clothing"),
                    "category": category,
                    "item_type": item_type,
                    "modifiers": list(resolved.modifiers),
                    "knowledge_certainty": certainty,
                    "clip_prompt": resolved.clip_prompt,
                    "llm_calls": resolved.llm_calls,
                    "notes": notes,
                }

        # No dictionary: trust the parser's own guess only softly.
        return {
            "group": GROUP_OF_CATEGORY[llm_item.category],
            "category": llm_item.category,
            "item_type": llm_item.item_type,
            "modifiers": [],
            "knowledge_certainty": UNRESOLVED_KNOWLEDGE_CERTAINTY,
            "clip_prompt": surface,
            "llm_calls": 0,
            "notes": ["term:unresolved"],
        }

    @staticmethod
    def _fuse_speaker(
        fusion: str,
        query: str,
        surface: str,
        llm_item: LLMItem,
        llm_certainty: float,
    ) -> "tuple[float, str, List[str]]":
        spans = clauses_mentioning(query, [surface])
        if llm_item.evidence and llm_item.evidence in query:
            spans.append(llm_item.evidence)
        if not spans:
            return llm_certainty, llm_item.polarity, ["rule:no_span"]

        analyses = [analyze_span(span) for span in spans]
        rule_certainty = min(analysis.certainty for analysis in analyses)
        rule_polarities = {analysis.polarity for analysis in analyses}
        notes = [cue for analysis in analyses for cue in analysis.cues]

        certainty = min(llm_certainty, rule_certainty)
        polarity = llm_item.polarity
        if fusion == "asymmetric":
            # Hand-written regexes are brittle to spelling variants ("안 맸어요") and to
            # scope ("자켓 말고는 기억 안 나요"); they only contribute hedge evidence.
            if llm_item.polarity not in rule_polarities:
                notes.append("polarity_disagreement_ignored")
            return certainty, polarity, notes
        if "unknown" in rule_polarities:
            polarity = "unknown"
        elif llm_item.polarity not in rule_polarities:
            notes.append("polarity_conflict")
            certainty = min(certainty, POLARITY_CONFLICT_CAP)
        return certainty, polarity, notes


def _strip_colors(text: str) -> str:
    tokens = [token for token in re.split(r"\s+", text.strip()) if token]
    kept = [token for token in tokens if token not in KOREAN_COLOR_LEXICON]
    return " ".join(kept)


def _dedupe(values) -> List[str]:
    result: List[str] = []
    for value in values:
        if value not in result:
            result.append(value)
    return result
