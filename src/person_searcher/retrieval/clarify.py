"""Reliability-aware clarifying questions for attribute-based person search.

When many candidates remain (winter Korean CCTV: most people wear black),
the system asks the operator one more question.  It picks the field whose
answer is expected to shrink the candidate distribution the most, under a
noisy-channel model that accounts for two sources of unreliability:

* the camera  - a candidate's value is known only with its perception
  confidence c_p (VLM agreement x resolution); otherwise it is uniform;
* the witness - the answer is right with probability r_f (estimated from
  inter-annotator agreement), otherwise a random other value, and with
  probability ``unknown_rate`` the witness does not remember at all.

    P(a | i) = c_i [r_f if a = v_i else (1 - r_f)/(K - 1)] + (1 - c_i) / K
    EIG(f)   = (1 - u) * ( H(p) - sum_a P(a) H(p | a) )

Policies: ``reliable`` (above), ``perfect`` (r_f = 1 and c_i = 1, i.e. plain
information gain as in prior interactive retrieval work) and ``random``.

``camera_reliability`` (optional, per field) multiplies c_i by the extractor's
measured accuracy for that field.  Agreement-based c_p cannot see a model that
is *consistently* wrong (e.g. upper garment type), so the field accuracy is
calibrated on labeled crops that are disjoint from the evaluated targets.
The answer becomes one more uncertainty-weighted edge of the constraint graph.
"""

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from person_searcher.domain.constraint_graph import ConstraintGraph, ItemNode
from person_searcher.domain.vocabulary import COLORS, PATTERNS
from person_searcher.retrieval.graph_executor import GraphSearchExecutor, SearchOutcome

OUTER = {"jacket", "coat", "padded_coat", "anorak"}


@dataclass(frozen=True)
class ClarifyField:
    name: str
    question: str
    kind: str  # presence | color | type
    categories: Tuple[str, ...]
    domain: Tuple[str, ...]
    witness_reliability: float


# r_f: raw inter-annotator agreement where we measured it (upper colour 0.97,
# lower colour 0.84, upper type 0.72, lower type 0.91, bag 0.88); 0.8 is a
# prior for cues we have no double labels for.
DEFAULT_FIELDS: Tuple[ClarifyField, ...] = (
    ClarifyField("bag", "가방을 메거나 들고 있었나요?", "presence", ("bag",), ("yes", "no"), 0.88),
    ClarifyField("hat", "모자를 쓰고 있었나요?", "presence", ("hat",), ("yes", "no"), 0.80),
    ClarifyField("shoes_color", "신발은 무슨 색이었나요?", "color", ("shoes",), COLORS, 0.80),
    ClarifyField("upper_pattern", "겉옷에 무늬나 로고·글씨가 있었나요?", "type", ("upper_pattern",), PATTERNS, 0.80),
    ClarifyField("lower_type", "하의는 바지·청바지·치마 중 무엇이었나요?", "type", ("lower_body",),
                 ("pants", "jeans", "leggings", "shorts", "skirt"), 0.91),
    ClarifyField("upper_kind", "겉옷 종류는 무엇이었나요? (패딩·코트·재킷·후드티 등)", "type",
                 ("outerwear", "upper_body"),
                 ("t_shirt", "shirt", "hoodie", "sweater", "jacket", "coat", "padded_coat", "anorak"), 0.72),
    ClarifyField("upper_color", "상의(겉옷) 색은 무엇이었나요?", "color", ("outerwear", "upper_body"), COLORS, 0.97),
    ClarifyField("lower_color", "하의 색은 무엇이었나요?", "color", ("lower_body",), COLORS, 0.84),
)


@dataclass
class Choice:
    field: ClarifyField
    gain: float
    candidates: int


class ClarificationPlanner:
    def __init__(
        self,
        executor: GraphSearchExecutor,
        *,
        fields: Sequence[ClarifyField] = DEFAULT_FIELDS,
        policy: str = "reliable",
        temperature: float = 0.1,
        unknown_rate: float = 0.15,
        absence_confidence: float = 0.5,
        min_gain: float = 0.02,
        camera_reliability: Optional[Dict[str, float]] = None,
        seed: int = 0,
    ) -> None:
        if policy not in {"reliable", "perfect", "random"}:
            raise ValueError("policy must be reliable, perfect or random")
        self.executor = executor
        self.fields = list(fields)
        self.policy = policy
        self.temperature = temperature
        self.unknown_rate = unknown_rate
        self.absence_confidence = absence_confidence
        self.min_gain = min_gain
        self.camera_reliability = camera_reliability or {}
        self.rng = random.Random(seed)

    # ------------------------------------------------------------ inspection
    def distribution(self, outcome: SearchOutcome) -> Tuple[List[int], List[float]]:
        if not outcome.results:
            return [], []
        ids = [int(row["id"]) for row in outcome.results]
        scores = [float(row["score"]) for row in outcome.results]
        top = max(scores)
        weights = [math.exp((score - top) / self.temperature) for score in scores]
        total = sum(weights)
        return ids, [weight / total for weight in weights]

    def candidate_value(self, field: ClarifyField, rows: Sequence[Dict[str, object]]) -> Tuple[Optional[str], float]:
        relevant = [row for row in rows if row["category"] in field.categories]
        if field.kind == "presence":
            if relevant:
                return "yes", max(float(row["confidence"] or 1.0) for row in relevant)
            return "no", self.absence_confidence
        best = None
        for row in relevant:
            value = row["color"] if field.kind == "color" else row["item_type"]
            if value and value in field.domain:
                confidence = float(row["confidence"] if row["confidence"] is not None else 1.0)
                if best is None or confidence > best[1]:
                    best = (str(value), confidence)
        return best if best else (None, 0.0)

    # -------------------------------------------------------------- choosing
    def asked(self, graph: ConstraintGraph) -> set:
        """Fields the query (or an earlier answer) already covers."""

        covered = set()
        for item in graph.items:
            for field in self.fields:
                if item.category not in field.categories:
                    continue
                if field.kind == "presence" or (field.kind == "color" and item.colors) or (
                    field.kind == "type" and item.item_type
                ):
                    covered.add(field.name)
        return covered

    def expected_gain(self, field: ClarifyField, ids, probabilities, rows_by_id) -> float:
        reliable = self.policy == "reliable"
        values = []
        for detection_id in ids:
            value, confidence = self.candidate_value(field, rows_by_id.get(detection_id, []))
            if not reliable:
                confidence = 1.0 if value is not None else 0.0
            else:
                confidence *= self.camera_reliability.get(field.name, 1.0)
            values.append((value, confidence))
        r = field.witness_reliability if reliable else 1.0
        k = len(field.domain)
        prior_entropy = _entropy(probabilities)
        expected_posterior = 0.0
        for answer in field.domain:
            likelihoods = []
            for value, confidence in values:
                if value is None:
                    likelihoods.append(1.0 / k)
                    continue
                match = r if answer == value else (1 - r) / (k - 1)
                likelihoods.append(confidence * match + (1 - confidence) / k)
            joint = [p * l for p, l in zip(probabilities, likelihoods)]
            p_answer = sum(joint)
            if p_answer <= 0:
                continue
            expected_posterior += p_answer * _entropy([j / p_answer for j in joint])
        unknown = self.unknown_rate if reliable else 0.0
        return (1 - unknown) * max(0.0, prior_entropy - expected_posterior)

    def choose(self, graph: ConstraintGraph, outcome: SearchOutcome) -> Optional[Choice]:
        ids, probabilities = self.distribution(outcome)
        if len(ids) < 2:
            return None
        open_fields = [field for field in self.fields if field.name not in self.asked(graph)]
        if not open_fields:
            return None
        if self.policy == "random":
            return Choice(self.rng.choice(open_fields), float("nan"), len(ids))
        rows_by_id = self.executor._attributes_for(ids)
        scored = [(self.expected_gain(f, ids, probabilities, rows_by_id), f) for f in open_fields]
        gain, field = max(scored, key=lambda pair: pair[0])
        if gain < self.min_gain:
            return None
        return Choice(field, round(gain, 4), len(ids))

    # -------------------------------------------------------------- answering
    @staticmethod
    def apply_answer(
        graph: ConstraintGraph,
        field: ClarifyField,
        answer: Optional[str],
        *,
        speaker_certainty: float = 0.9,
    ) -> ConstraintGraph:
        """Add the operator's answer as one more edge (None = 'I don't know')."""

        node_id = f"q{len(graph.items)}"
        items = list(graph.items)
        if answer is None:
            category = field.categories[0]
            items.append(ItemNode(node_id=node_id, group=_group(category), category=category,
                                  item_type=category if field.kind == "presence" else "",
                                  polarity="unknown", surface=field.name))
        elif field.kind == "presence":
            category = field.categories[0]
            items.append(ItemNode(
                node_id=node_id, group=_group(category), category=category, item_type=category,
                polarity="positive" if answer == "yes" else "negative",
                speaker_certainty=speaker_certainty, surface=field.name,
            ))
        elif field.kind == "color":
            category = field.categories[0]
            items.append(ItemNode(
                node_id=node_id, group=_group(category), category=category,
                item_type=category if category == "shoes" else "", colors=[answer],
                speaker_certainty=speaker_certainty, surface=field.name,
            ))
        else:
            category = field.categories[0]
            if field.name == "upper_kind":
                category = "outerwear" if answer in OUTER else "upper_body"
            items.append(ItemNode(
                node_id=node_id, group=_group(category), category=category, item_type=answer,
                speaker_certainty=speaker_certainty, surface=field.name,
            ))
        return ConstraintGraph(query=graph.query, items=items, relations=list(graph.relations))


def _group(category: str) -> str:
    return "accessories" if category in {"bag", "hat", "shoes"} else "clothing"


def _entropy(probabilities: Sequence[float]) -> float:
    return -sum(p * math.log2(p) for p in probabilities if p > 0)
