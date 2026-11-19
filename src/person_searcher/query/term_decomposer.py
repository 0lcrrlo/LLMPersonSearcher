"""Self-learning dictionary: decompose unseen fashion terms and verify them.

An out-of-vocabulary term (롱패딩, 버뮤다 팬츠, 크롭 셔츠) is decomposed into

* ``category``  - closed enum, SQL-searchable
* ``base_type`` - closed item-type vocabulary, SQL-searchable
* ``modifiers`` - closed list of visual modifiers, routed to CLIP
* ``clip_prompt`` - short English phrase for the CLIP text encoder

The LLM's own (verbalized) confidence is recorded but *not* used for the
learning decision, because it is badly calibrated (it clustered at 0.95-0.99
in our 30-term run; see Xiong et al., ICLR 2024).  Instead the knowledge
certainty is

    c_k = agreement(self-consistency over k samples)
          x head_factor(Korean head-noun category agreement)
          x validity(base_type lies under category in the concept graph)

Pending terms accumulate one extra vote every time they are queried again,
so frequently used terms are verified or rejected by evidence over time.
"""

import json
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from person_searcher.domain.fashion_graph import FashionConceptGraph
from person_searcher.domain.vocabulary import MODIFIERS, Category, ItemType
from person_searcher.storage.term_store import TermDecompositionStore

Modifier = Literal[MODIFIERS]  # type: ignore[valid-type]

HEAD_FACTOR = {"consistent": 1.0, "unverifiable": 0.85, "conflict": 0.4}

# Few-shot examples.  They must stay disjoint from eval/ood_terms.json so the
# evaluation does not leak answers into the prompt.
FEW_SHOT_EXAMPLES: Tuple[Dict[str, object], ...] = (
    {
        "term": "데님 재킷",
        "category": "outerwear",
        "base_type": "jacket",
        "modifiers": ["denim"],
        "clip_prompt": "denim jacket",
    },
    {
        "term": "조거 팬츠",
        "category": "lower_body",
        "base_type": "pants",
        "modifiers": ["jogger"],
        "clip_prompt": "jogger pants",
    },
    {
        "term": "체크 셔츠",
        "category": "upper_body",
        "base_type": "shirt",
        "modifiers": ["checked"],
        "clip_prompt": "checked shirt",
    },
    {
        "term": "에코백",
        "category": "bag",
        "base_type": "tote_bag",
        "modifiers": ["canvas"],
        "clip_prompt": "canvas tote bag",
    },
)


class TermDecomposition(BaseModel):
    term: str
    category: Category
    base_type: ItemType
    modifiers: List[Modifier] = Field(default_factory=list)
    clip_prompt: str = ""
    confidence: float = Field(ge=0.0, le=1.0)


@dataclass
class ResolvedTerm:
    term: str
    category: str
    base_type: str
    modifiers: List[str]
    clip_prompt: str
    knowledge_certainty: float
    learning_status: str
    source: str  # lexicon | cache | ollama
    cache_hit: bool
    llm_calls: int
    latency_ms: float
    details: Dict[str, object]


class TermDecomposer:
    def __init__(
        self,
        store: TermDecompositionStore,
        *,
        graph: Optional[FashionConceptGraph] = None,
        model: str = "qwen2.5:7b",
        samples: int = 3,
        temperature: float = 0.7,
        verify_threshold: float = 0.8,
        pending_threshold: float = 0.5,
        max_votes: int = 9,
        client: Any = None,
    ) -> None:
        if samples < 1:
            raise ValueError("samples must be at least 1.")
        if not 0.0 <= pending_threshold <= verify_threshold <= 1.0:
            raise ValueError("0 <= pending_threshold <= verify_threshold <= 1 required.")
        self.store = store
        self.store.initialize()
        self.graph = graph or FashionConceptGraph()
        self.model = model
        self.samples = samples
        self.temperature = temperature
        self.verify_threshold = verify_threshold
        self.pending_threshold = pending_threshold
        self.max_votes = max_votes
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            import ollama

            self._client = ollama
        return self._client

    # ----------------------------------------------------------------- public
    def resolve(self, term: str, *, refresh: bool = False) -> ResolvedTerm:
        started = time.perf_counter()
        term = " ".join(term.split())

        lexical = self.graph.lookup(term)
        if lexical is not None:
            category, item_type, modifiers = lexical
            return ResolvedTerm(
                term=term,
                category=category,
                base_type=item_type,
                modifiers=list(modifiers),
                clip_prompt="",
                knowledge_certainty=1.0,
                learning_status="verified",
                source="lexicon",
                cache_hit=True,
                llm_calls=0,
                latency_ms=_elapsed(started),
                details={},
            )

        cached = None if refresh else self.store.get(term)
        if cached is not None and (
            cached["learning_status"] != "pending"
            or len(cached["votes"]) >= self.max_votes
        ):
            return self._from_record(cached, cache_hit=True, llm_calls=0, started=started)

        votes: List[Dict[str, object]] = list(cached["votes"]) if cached else []
        sample_count = 1 if cached else self.samples
        new_samples = [self.sample(term, seed=len(votes) + index) for index in range(sample_count)]
        votes.extend(sample for sample in new_samples if sample is not None)
        if not votes:
            raise ValueError(f"Ollama returned no valid decomposition for term: {term}")

        record = self.aggregate(term, votes)
        self.store.put(record)
        return self._from_record(
            record,
            cache_hit=False,
            llm_calls=sample_count,
            started=started,
        )

    # ---------------------------------------------------------------- helpers
    def _prompt(self) -> str:
        examples = "\n".join(
            json.dumps(example, ensure_ascii=False) for example in FEW_SHOT_EXAMPLES
        )
        return (
            "You map a Korean fashion term to a closed clothing schema used for "
            "CCTV person search. Return only the JSON schema.\n"
            "- category: the body region the garment occupies.\n"
            "- base_type: the closest generic garment in the allowed list; use "
            "an empty string if none fits.\n"
            "- modifiers: only visual properties from the allowed list that the "
            "term actually expresses (length, fit, material, pattern, style).\n"
            "- clip_prompt: a short plain English noun phrase for the garment.\n"
            "- confidence: your confidence between 0 and 1.\n"
            "Examples:\n" + examples
        )

    def sample(
        self, term: str, *, seed: int, temperature: Optional[float] = None
    ) -> Optional[Dict[str, object]]:
        if temperature is None:
            temperature = 0.0 if self.samples == 1 else self.temperature
        try:
            response = self.client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": self._prompt()},
                    {"role": "user", "content": f"Term: {term}"},
                ],
                format=TermDecomposition.model_json_schema(),
                options={"temperature": temperature, "seed": seed},
            )
            payload = json.loads(response.message.content)
            parsed = TermDecomposition.model_validate(payload)
        except (json.JSONDecodeError, TypeError, ValueError, AttributeError):
            return None
        return {
            "category": parsed.category,
            "base_type": parsed.base_type,
            "modifiers": sorted(set(parsed.modifiers)),
            "clip_prompt": parsed.clip_prompt.strip().lower(),
            "confidence": parsed.confidence,
        }

    def aggregate(self, term: str, votes: List[Dict[str, object]]) -> Dict[str, object]:
        keys = Counter((vote["category"], vote["base_type"]) for vote in votes)
        (category, base_type), majority = keys.most_common(1)[0]
        agreement = majority / len(votes)
        winners = [
            vote
            for vote in votes
            if (vote["category"], vote["base_type"]) == (category, base_type)
        ]
        modifier_counts = Counter(
            modifier for vote in winners for modifier in vote["modifiers"]
        )
        modifiers = sorted(
            modifier
            for modifier, count in modifier_counts.items()
            if count * 2 >= len(winners)
        )
        clip_prompt = next(
            (vote["clip_prompt"] for vote in winners if vote["clip_prompt"]), ""
        )

        head = self.graph.head_consistency(term, str(category))
        head_check = {True: "consistent", False: "conflict", None: "unverifiable"}[head]
        schema_valid = self.graph.is_consistent(str(category), str(base_type))
        knowledge_certainty = round(
            agreement * HEAD_FACTOR[head_check] * (1.0 if schema_valid else 0.5), 4
        )
        if knowledge_certainty >= self.verify_threshold:
            status = "verified"
        elif knowledge_certainty >= self.pending_threshold:
            status = "pending"
        else:
            status = "rejected"
        verbalized = sum(float(vote["confidence"]) for vote in votes) / len(votes)
        return {
            "term": term,
            "category": category,
            "base_type": base_type,
            "modifiers": modifiers,
            "clip_prompt": clip_prompt or term,
            "knowledge_certainty": knowledge_certainty,
            "agreement": round(agreement, 4),
            "head_check": head_check,
            "schema_valid": schema_valid,
            "verbalized_confidence": round(verbalized, 4),
            "votes": votes,
            "learning_status": status,
            "source": "ollama",
        }

    def _from_record(
        self,
        record: Dict[str, object],
        *,
        cache_hit: bool,
        llm_calls: int,
        started: float,
    ) -> ResolvedTerm:
        return ResolvedTerm(
            term=str(record["term"]),
            category=str(record["category"]),
            base_type=str(record["base_type"]),
            modifiers=list(record["modifiers"]),
            clip_prompt=str(record["clip_prompt"]),
            knowledge_certainty=float(record["knowledge_certainty"]),
            learning_status=str(record["learning_status"]),
            source="cache" if cache_hit else str(record["source"]),
            cache_hit=cache_hit,
            llm_calls=llm_calls,
            latency_ms=_elapsed(started),
            details={
                "agreement": record["agreement"],
                "head_check": record["head_check"],
                "schema_valid": record["schema_valid"],
                "verbalized_confidence": record["verbalized_confidence"],
                "votes": len(record["votes"]),
            },
        )


def _elapsed(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 3)
