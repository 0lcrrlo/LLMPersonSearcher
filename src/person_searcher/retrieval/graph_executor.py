"""Execute an uncertainty-weighted constraint graph against SQLite.

Edge weight  w = c_s (speaker) x c_k (knowledge)

    polarity unknown              -> IGNORED
    w <  soft_floor               -> IGNORED
    positive, w >= hard_threshold -> HARD_FILTER     (SQL)
    positive, otherwise           -> SOFT_SCORE      (ranking only)
    negative, w >= hard_threshold -> NEGATIVE_FILTER (SQL NOT EXISTS)
    negative, otherwise           -> NEGATIVE_PENALTY
    modifiers / unresolved term   -> + CLIP_RERANK

Perception-aware filtering: a candidate is excluded only when *both* sides
are confident - the witness (w >= hard_threshold) and the camera
(c_p >= perception_threshold).  A hard edge therefore keeps a detection when
a matching row exists OR when no confident row exists for that body region,
so a vision-extractor mistake cannot silently delete the true person.

Candidate score (perception confidence c_p from ``person_attribute``)::

    score = sum_pos(w * m) - sum_neg_soft(w * m) / sum_pos(w)
    m     = max over rows of field_match(row) * c_p(row)

Field reliability: garment *type* is unreliable even between human annotators
(upper-body type kappa 0.67 vs color kappa 0.96 on our labels), so by default
item types never filter candidates; they only contribute to the score.  A
negative condition that is distinguished only by a sub-type ("청바지는 아니고")
becomes a penalty instead of an exclusion.  ``type_in_filter=True`` restores
type filtering for comparison.

When the hard filters return nothing, the graph is relaxed step by step:
item types walk up the is-a chain, then the weakest hard edge is demoted
to a soft edge.  Every step is recorded so an operator can see *why* a
candidate was returned.
"""

import sqlite3
from contextlib import closing
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from person_searcher.domain.constraint_graph import ConstraintGraph, ItemNode
from person_searcher.domain.fashion_graph import FashionConceptGraph
from person_searcher.domain.vocabulary import CATEGORIES, CATEGORY_MATCH_GROUP, PERSON_CATEGORIES


class EdgeRoute(str, Enum):
    HARD_FILTER = "hard_filter"
    SOFT_SCORE = "soft_score"
    NEGATIVE_FILTER = "negative_filter"
    NEGATIVE_PENALTY = "negative_penalty"
    IGNORED = "ignored"


@dataclass
class ExecutorConfig:
    hard_threshold: float = 0.8
    soft_floor: float = 0.2
    inner_layer_cap: float = 0.7
    negative_evidence_confidence: float = 0.5
    perception_threshold: float = 0.7
    clip_weight: float = 0.2  # fixed a priori; other values are sensitivity analysis only
    clip_mode: str = "modifiers"  # modifiers | blend | tiebreak (needs an embedder)
    # e.g. "vlm:qwen2.5vl:7b" or ("vlm:qwen2.5vl:7b", "vlm-cues:qwen2.5vl:7b"); None = all rows
    attribute_source: Optional[object] = None

    def sources(self) -> Optional[Tuple[str, ...]]:
        if self.attribute_source is None:
            return None
        if isinstance(self.attribute_source, str):
            return (self.attribute_source,)
        return tuple(self.attribute_source)
    use_speaker: bool = True
    use_knowledge: bool = True
    use_perception: bool = True
    use_relaxation: bool = True
    use_relations: bool = True
    legacy_all_hard: bool = False  # baseline: flat schema, every item is hard
    type_in_filter: bool = False  # item_type in SQL filters (always on for legacy)
    # Missing evidence is not negative evidence: a crop whose colour the camera
    # could not read keeps the base rate instead of 0, and only a confidently
    # *read* value can exclude it.  match = c_p * m + (1 - c_p) * prior.
    unknown_as_prior: bool = False
    # per-field calibrated c_p (person_searcher.retrieval.calibration.PerceptionCalibration);
    # used by the unknown_as_prior scorer, separately for colour and type.
    perception_calibration: Optional[object] = None
    # posterior over true values for systematically confused categorical fields
    # (person_searcher.retrieval.calibration.ConfusionCalibration, e.g. age group);
    # replaces c_p mixing for the fields it covers.
    perception_confusion: Optional[object] = None

    def filters_on_type(self) -> bool:
        return self.type_in_filter or self.legacy_all_hard


@dataclass
class PlannedEdge:
    item: ItemNode
    weight: float
    route: EdgeRoute
    relax_level: int = 0
    use_clip: bool = False

    def type_at_level(self, graph: FashionConceptGraph) -> str:
        chain = graph.relaxation_chain(self.item.item_type)
        return chain[min(self.relax_level, len(chain) - 1)]


@dataclass
class SearchOutcome:
    results: List[Dict[str, object]]
    plan: List[PlannedEdge]
    relaxation_steps: List[str] = field(default_factory=list)
    candidate_count: int = 0
    latency_ms: float = 0.0
    clip_prompt: str = ""

    def route_summary(self) -> Dict[str, int]:
        summary: Dict[str, int] = {}
        for edge in self.plan:
            summary[edge.route.value] = summary.get(edge.route.value, 0) + 1
            if edge.use_clip:
                summary["clip_rerank"] = summary.get("clip_rerank", 0) + 1
        return summary


class GraphSearchExecutor:
    def __init__(
        self,
        database_path: Path,
        *,
        graph: Optional[FashionConceptGraph] = None,
        config: Optional[ExecutorConfig] = None,
        embedder=None,
        embedding_cache=None,
    ) -> None:
        self.database_path = database_path
        self.graph = graph or FashionConceptGraph()
        self.config = config or ExecutorConfig()
        self.embedder = embedder
        self.embedding_cache = embedding_cache

    # ----------------------------------------------------------------- plan
    def plan(self, constraint_graph: ConstraintGraph) -> List[PlannedEdge]:
        config = self.config
        inner = set(constraint_graph.inner_layers()) if config.use_relations else set()
        planned: List[PlannedEdge] = []
        for item in constraint_graph.items:
            if not item.has_attribute_constraint():
                continue
            if config.legacy_all_hard:
                route = (
                    EdgeRoute.HARD_FILTER
                    if item.polarity == "positive"
                    else EdgeRoute.IGNORED
                )
                planned.append(PlannedEdge(item=item, weight=1.0, route=route))
                continue

            speaker = item.speaker_certainty if config.use_speaker else 1.0
            knowledge = item.knowledge_certainty if config.use_knowledge else 1.0
            weight = speaker * knowledge
            if item.node_id in inner:
                # An inner layer is only partly visible on camera, so it is
                # never trusted enough to exclude candidates on its own.
                weight = min(weight, config.inner_layer_cap)
            weight = round(weight, 6)

            if item.polarity == "unknown" or weight < config.soft_floor:
                route = EdgeRoute.IGNORED
            elif item.polarity == "negative":
                # "모자 안 씀" (type == category) excludes; "백팩 없이" /
                # "치마가 아니라" differ only by an unreliable sub-type.
                type_only = (
                    not config.filters_on_type()
                    and not item.colors
                    and bool(item.item_type)
                    and item.item_type not in CATEGORIES
                )
                route = (
                    EdgeRoute.NEGATIVE_FILTER
                    if weight >= config.hard_threshold and not type_only
                    else EdgeRoute.NEGATIVE_PENALTY
                )
            else:
                route = (
                    EdgeRoute.HARD_FILTER
                    if weight >= config.hard_threshold
                    else EdgeRoute.SOFT_SCORE
                )
            use_clip = (
                item.polarity == "positive"
                and route is not EdgeRoute.IGNORED
                and bool(item.modifiers or item.clip_prompt)
            )
            planned.append(
                PlannedEdge(item=item, weight=weight, route=route, use_clip=use_clip)
            )
        return planned

    # --------------------------------------------------------------- search
    def search(
        self,
        constraint_graph: ConstraintGraph,
        *,
        limit: int = 20,
        candidate_limit: int = 5000,
    ) -> SearchOutcome:
        if limit <= 0:
            raise ValueError("limit must be greater than zero.")
        started = time.perf_counter()
        plan = self.plan(constraint_graph)
        steps: List[str] = []

        candidates = self._filter(plan, candidate_limit)
        while not candidates and self.config.use_relaxation:
            step = self._relax_once(plan)
            if step is None:
                break
            steps.append(step)
            candidates = self._filter(plan, candidate_limit)

        attributes = self._attributes_for([row["id"] for row in candidates])
        scored = [self._score(row, attributes.get(row["id"], []), plan) for row in candidates]

        clip_prompt = self._clip_prompt(plan)
        if clip_prompt and self.embedder is not None and scored:
            self._apply_clip(scored, clip_prompt)

        scored.sort(key=lambda row: (-float(row["score"]), int(row["id"])))
        return SearchOutcome(
            results=scored[:limit],
            plan=plan,
            relaxation_steps=steps,
            candidate_count=len(candidates),
            latency_ms=round((time.perf_counter() - started) * 1000, 3),
            clip_prompt=clip_prompt,
        )

    # -------------------------------------------------------------- filters
    def _filter(self, plan: Sequence[PlannedEdge], candidate_limit: int) -> List[Dict[str, object]]:
        clauses: List[str] = []
        parameters: List[object] = []
        for edge in plan:
            if edge.route is EdgeRoute.HARD_FILTER:
                sql, params = self._exists_clause(edge, min_confidence=None)
                if self.config.use_perception and not self.config.legacy_all_hard:
                    region_sql, region_params = self._exists_clause(
                        edge,
                        min_confidence=self.config.perception_threshold,
                        region_only=True,
                    )
                    clauses.append(f"(EXISTS ({sql}) OR NOT EXISTS ({region_sql}))")
                    parameters.extend(params + region_params)
                else:
                    clauses.append(f"EXISTS ({sql})")
                    parameters.extend(params)
            elif edge.route is EdgeRoute.NEGATIVE_FILTER:
                min_conf = (
                    self.config.negative_evidence_confidence
                    if self.config.use_perception
                    else None
                )
                sql, params = self._exists_clause(edge, min_confidence=min_conf)
                clauses.append(f"NOT EXISTS ({sql})")
                parameters.extend(params)

        query = (
            "SELECT detection.id, detection.video_id, detection.frame_number, "
            "detection.category, detection.crop_path FROM person_detection AS detection"
        )
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY detection.id LIMIT ?"
        parameters.append(candidate_limit)
        with closing(sqlite3.connect(self.database_path)) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(query, parameters).fetchall()
        return [dict(row) for row in rows]

    def _exists_clause(
        self,
        edge: PlannedEdge,
        *,
        min_confidence: Optional[float],
        region_only: bool = False,
    ) -> Tuple[str, List[object]]:
        item = edge.item
        categories = CATEGORY_MATCH_GROUP.get(item.category, (item.category,))
        match = ["attribute.detection_id = detection.id"]
        params: List[object] = []
        if self.config.sources() is not None:
            match.append(f"attribute.source IN ({_marks(self.config.sources())})")
            params.extend(self.config.sources())
        match.append(f"attribute.category IN ({_marks(categories)})")
        params.extend(categories)
        if region_only:
            match.append("COALESCE(attribute.confidence, 1.0) >= ?")
            params.append(min_confidence)
            if self.config.unknown_as_prior and item.colors:
                match.append("attribute.color IS NOT NULL")
            return (
                "SELECT 1 FROM person_attribute AS attribute WHERE " + " AND ".join(match),
                params,
            )
        if item.colors:
            match.append(f"attribute.color IN ({_marks(item.colors)})")
            params.extend(item.colors)
        item_type = edge.type_at_level(self.graph) if self.config.filters_on_type() else ""
        if item_type:
            types = self.graph.descendants_and_self(item_type)
            match.append(f"attribute.item_type IN ({_marks(types)})")
            params.extend(types)
        if min_confidence is not None:
            match.append("COALESCE(attribute.confidence, 1.0) >= ?")
            params.append(min_confidence)
        return (
            "SELECT 1 FROM person_attribute AS attribute WHERE " + " AND ".join(match),
            params,
        )

    def _relax_once(self, plan: List[PlannedEdge]) -> Optional[str]:
        hard = [edge for edge in plan if edge.route is EdgeRoute.HARD_FILTER]
        # 1) generalize item types along the is-a chain (most specific first);
        #    only meaningful when types are part of the filter.
        relaxable = sorted(hard, key=lambda edge: edge.weight) if self.config.filters_on_type() else []
        for edge in relaxable:
            chain = self.graph.relaxation_chain(edge.item.item_type)
            if edge.relax_level < len(chain) - 1:
                before = edge.type_at_level(self.graph) or edge.item.category
                edge.relax_level += 1
                after = edge.type_at_level(self.graph) or edge.item.category
                return f"{edge.item.node_id}: is_a relax {before} -> {after}"
        # 2) demote the weakest hard edge to a soft edge
        if hard:
            weakest = min(hard, key=lambda edge: edge.weight)
            weakest.route = EdgeRoute.SOFT_SCORE
            return f"{weakest.item.node_id}: hard -> soft (w={weakest.weight:.2f})"
        return None

    # -------------------------------------------------------------- scoring
    def _attributes_for(self, ids: Sequence[int]) -> Dict[int, List[Dict[str, object]]]:
        grouped: Dict[int, List[Dict[str, object]]] = {}
        if not ids:
            return grouped
        with closing(sqlite3.connect(self.database_path)) as connection:
            connection.row_factory = sqlite3.Row
            for start in range(0, len(ids), 900):
                chunk = list(ids[start : start + 900])
                query = (
                    "SELECT detection_id, category, color, item_type, confidence "
                    f"FROM person_attribute WHERE detection_id IN ({_marks(chunk)})"
                )
                params: List[object] = list(chunk)
                if self.config.sources() is not None:
                    query += f" AND source IN ({_marks(self.config.sources())})"
                    params.extend(self.config.sources())
                rows = connection.execute(query, params).fetchall()
                for row in rows:
                    grouped.setdefault(int(row["detection_id"]), []).append(dict(row))
        return grouped

    def _base_rate(self, item: ItemNode, field: str) -> float:
        """Share of confidently read values in this category group that satisfy the item."""

        cache = self.__dict__.setdefault("_base_rates", {})
        categories = CATEGORY_MATCH_GROUP.get(item.category, (item.category,))
        values = tuple(item.colors) if field == "color" else (item.item_type,)
        key = (categories, field, values)
        if key not in cache:
            query = (
                f"SELECT {field}, COUNT(*) FROM person_attribute WHERE category IN ({_marks(categories)}) "
                f"AND {field} IS NOT NULL"
            )
            params: List[object] = list(categories)
            if self.config.sources() is not None:
                query += f" AND source IN ({_marks(self.config.sources())})"
                params.extend(self.config.sources())
            with closing(sqlite3.connect(self.database_path)) as connection:
                counts = dict(connection.execute(query + f" GROUP BY {field}", params).fetchall())
            total = sum(counts.values())
            if field == "color":
                hit = sum(counts.get(value, 0) for value in values)
            else:
                hit = sum(n * self.graph.type_similarity(item.item_type, value) for value, n in counts.items())
            cache[key] = hit / total if total else 0.0
        return cache[key]

    def _edge_match(self, edge: PlannedEdge, rows: Sequence[Dict[str, object]]) -> float:
        if self.config.unknown_as_prior:
            return self._expected_match(edge, rows)
        item = edge.item
        best = 0.0
        for row in rows:
            if not self.graph.category_matches(item.category, str(row["category"])):
                continue
            components: List[float] = []
            if item.colors:
                components.append(1.0 if row["color"] in item.colors else 0.0)
            if item.item_type:
                components.append(self.graph.type_similarity(item.item_type, row["item_type"]))
            field_match = sum(components) / len(components) if components else 1.0
            perception = 1.0
            if self.config.use_perception and row["confidence"] is not None:
                perception = float(row["confidence"])
            best = max(best, field_match * perception)
        return best

    def _expected_match(self, edge: PlannedEdge, rows: Sequence[Dict[str, object]]) -> float:
        item = edge.item
        relevant = [row for row in rows if self.graph.category_matches(item.category, str(row["category"]))]
        priors: List[float] = []
        if item.colors:
            priors.append(self._base_rate(item, "color"))
        if item.item_type:
            priors.append(self._base_rate(item, "item_type"))
        prior = sum(priors) / len(priors) if priors else 1.0
        if not relevant:
            # accessories: no row is (weak) evidence of absence; clothing: extraction gap
            return 0.0 if item.category in ("bag", "hat", "shoes") else prior
        calibration = self.config.perception_calibration
        best = 0.0
        for row in relevant:
            raw = float(row["confidence"]) if row["confidence"] is not None else None
            parts: List[float] = []
            for attribute, prior_value in (("color", priors[0] if item.colors else None),
                                           ("item_type", priors[-1] if item.item_type else None)):
                if prior_value is None:
                    continue
                value = row[attribute]
                if value is None:
                    parts.append(prior_value)
                    continue
                if attribute == "item_type" and self.config.perception_confusion is not None:
                    posterior = self.config.perception_confusion.posterior(str(row["category"]), value, raw)
                    if posterior is not None:
                        parts.append(sum(p * self.graph.type_similarity(item.item_type, true)
                                         for true, p in posterior.items()))
                        continue
                match = (1.0 if value in item.colors else 0.0) if attribute == "color"                     else self.graph.type_similarity(item.item_type, value)
                confidence = 1.0
                if self.config.use_perception:
                    confidence = raw if raw is not None else 1.0
                    if calibration is not None:
                        confidence = calibration.confidence(str(row["category"]), attribute, raw)
                parts.append(confidence * match + (1 - confidence) * prior_value)
            best = max(best, sum(parts) / len(parts) if parts else 1.0)
        return best

    def _score(
        self,
        detection: Dict[str, object],
        rows: Sequence[Dict[str, object]],
        plan: Sequence[PlannedEdge],
    ) -> Dict[str, object]:
        positive_total = 0.0
        positive_score = 0.0
        penalty = 0.0
        explanation = []
        for edge in plan:
            if edge.route is EdgeRoute.IGNORED:
                continue
            match = self._edge_match(edge, rows)
            if edge.route in (EdgeRoute.HARD_FILTER, EdgeRoute.SOFT_SCORE):
                positive_total += edge.weight
                positive_score += edge.weight * match
            elif edge.route is EdgeRoute.NEGATIVE_PENALTY:
                penalty += edge.weight * match
            explanation.append(
                {
                    "node": edge.item.node_id,
                    "route": edge.route.value,
                    "weight": edge.weight,
                    "match": round(match, 4),
                }
            )
        score = (positive_score - penalty) / positive_total if positive_total else -penalty
        return {
            **detection,
            "attribute_score": round(score, 6),
            "score": round(score, 6),
            "explanation": explanation,
        }

    # ----------------------------------------------------------------- CLIP
    def _clip_prompt(self, plan: Sequence[PlannedEdge]) -> str:
        """Modifiers mode: only edges CLIP is needed for (cropped, oversized...).
        Blend/tiebreak modes: every positive edge in play describes the person."""

        everything = self.config.clip_mode != "modifiers"
        phrases = []
        person = []
        for edge in plan:
            item = edge.item
            in_play = item.polarity == "positive" and edge.route in (
                EdgeRoute.HARD_FILTER, EdgeRoute.SOFT_SCORE
            )
            if item.category in PERSON_CATEGORIES:
                if everything and in_play:
                    person.append(item)
                continue
            if not (edge.use_clip or (everything and in_play)):
                continue
            noun = item.clip_prompt or " ".join(
                [*item.modifiers, item.item_type or GENERIC_NOUN.get(item.category, item.category)]
            ).replace("_", " ")
            color = " or ".join(item.colors)
            phrases.append(f"{color} {noun}".strip())
        subject = person_subject(person)
        if phrases:
            return f"a {subject} wearing " + " and ".join(phrases)
        return f"a {subject}" if person else ""

    def _apply_clip(self, scored: List[Dict[str, object]], prompt: str) -> None:
        """blend: (1-a)*attribute + a*clip.  tiebreak: CLIP only orders
        candidates whose attribute scores are equal (a = 1e-4, below the
        smallest attribute-score difference)."""

        from person_searcher.vision.multimodal import rank_multimodal

        ranked = rank_multimodal(
            prompt,
            scored,
            self.embedder,
            self.embedding_cache,
        )
        similarities = {int(row["id"]): float(row["multimodal_similarity"]) for row in ranked}
        low, high = min(similarities.values()), max(similarities.values())
        span = high - low
        for row in scored:
            similarity = similarities[int(row["id"])]
            normalized = (similarity - low) / span if span > 0 else 0.0
            row["clip_similarity"] = round(similarity, 6)
            attribute = float(row["attribute_score"])
            if self.config.clip_mode == "tiebreak":
                row["score"] = round(attribute + 1e-4 * normalized, 8)
            else:
                alpha = self.config.clip_weight
                row["score"] = round((1 - alpha) * attribute + alpha * normalized, 6)


GENERIC_NOUN = {"upper_body": "top", "outerwear": "jacket", "lower_body": "pants", "bag": "bag",
                "hat": "hat", "shoes": "shoes"}


AGE_ADJECTIVE = {"child": "", "teen": "teenage", "young_adult": "young",
                 "middle_aged": "middle-aged", "older": "elderly"}
GENDER_NOUN = {"female": "woman", "male": "man"}
CHILD_NOUN = {"female": "girl", "male": "boy", "": "child"}


def person_subject(items: Sequence[ItemNode]) -> str:
    """'person' / 'middle-aged man' / 'young woman' / 'girl' from gender and age nodes."""

    gender = next((i.item_type for i in items if i.category == "gender" and i.polarity == "positive"), "")
    age = next((i.item_type for i in items if i.category == "age_group" and i.polarity == "positive"), "")
    if age == "child":
        return CHILD_NOUN.get(gender, "child")
    noun = GENDER_NOUN.get(gender, "person")
    return " ".join(word for word in (AGE_ADJECTIVE.get(age, ""), noun) if word)


def _marks(values: Sequence[object]) -> str:
    return ", ".join("?" for _ in values)
