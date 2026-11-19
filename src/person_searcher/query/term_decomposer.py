"""Self-learning dictionary: decompose unseen fashion terms and verify them.

An out-of-vocabulary term (롱패딩, 버뮤다 팬츠, 크롭 셔츠) is decomposed into

* ``category``  - closed enum, SQL-searchable
* ``base_type`` - closed item-type vocabulary, SQL-searchable
* ``modifiers`` - closed list of visual modifiers, routed to CLIP
* ``clip_prompt`` - short English phrase for the CLIP text encoder

The LLM's own (verbalized) confidence is recorded but *not* used for the
learning decision, because it is badly calibrated (only the values
0.7/0.8/0.9/1.0 appeared in E1; see Xiong et al., ICLR 2024).

Head-anchored decomposition (default):
  * known head noun (롱+패딩, 버뮤다+팬츠): the head fixes category/base type.
      LLM agrees with the head          -> c_k = max(agreement, head_prior)
      LLM refines under the head        -> c_k = agreement (needs >= verify)
      LLM contradicts / is uncertain    -> replaced by the head, c_k = head_prior
  * no known head (맨투맨, 슬립온): c_k = agreement x 0.85 x schema validity

``anchor_head=False`` keeps the earlier verify-only variant for ablation.
Sampling stops after two votes when they agree (adaptive self-consistency).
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
        anchor_head: bool = True,
        head_prior: float = 0.9,
        early_stop: bool = True,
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
        self.anchor_head = anchor_head
        self.head_prior = head_prior
        self.early_stop = early_stop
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
        if cached:
            new_votes = self.collect_votes(term, seed_base=len(votes), samples=1)
        else:
            new_votes = self.collect_votes(term)
        sample_count = len(new_votes)
        votes.extend(new_votes)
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

    def collect_votes(
        self,
        term: str,
        *,
        seed_base: int = 0,
        samples: Optional[int] = None,
    ) -> List[Dict[str, object]]:
        """Adaptive self-consistency: stop early when the first two samples agree."""

        limit = samples or self.samples
        votes: List[Dict[str, object]] = []
        for index in range(limit):
            vote = self.sample(term, seed=seed_base + index)
            if vote is not None:
                votes.append(vote)
            if (
                self.early_stop
                and len(votes) == 2
                and _key(votes[0]) == _key(votes[1])
            ):
                break
        return votes

    def aggregate(
        self,
        term: str,
        votes: List[Dict[str, object]],
        *,
        anchor_head: Optional[bool] = None,
    ) -> Dict[str, object]:
        """Majority vote, then head-anchored decomposition.

        Korean compounds are mostly [modifier]+[head noun].  When the head noun
        is a known lexicon node it fixes the skeleton (category, base type) and
        the LLM may only *refine* it (a subtype under the head, modifiers, the
        English phrase).  An LLM answer that contradicts the head is replaced by
        the head.  Terms without a known head rely on the verified LLM answer.
        """

        anchor = self.anchor_head if anchor_head is None else anchor_head
        keys = Counter(_key(vote) for vote in votes)
        (category, base_type), majority = keys.most_common(1)[0]
        agreement = majority / len(votes)
        winners = [vote for vote in votes if _key(vote) == (category, base_type)]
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
        schema_valid = self.graph.is_consistent(str(category), str(base_type))
        validity = 1.0 if schema_valid else 0.5
        head = self.graph.head_noun(term)

        if head is None:
            head_check = "unverifiable"
            knowledge_certainty = agreement * HEAD_FACTOR[head_check] * validity
        elif not anchor:
            consistent = self.graph.category_matches(head.category, str(category))
            head_check = "consistent" if consistent else "conflict"
            knowledge_certainty = agreement * HEAD_FACTOR[head_check] * validity
        else:
            category_ok = self.graph.category_matches(head.category, str(category))
            under_head = (
                bool(base_type)
                if not head.item_type
                else base_type in self.graph.descendants_and_self(head.item_type)
            )
            if schema_valid and category_ok and base_type == head.item_type:
                head_check = "consistent"
                knowledge_certainty = max(agreement, self.head_prior)
            elif (
                schema_valid
                and category_ok
                and under_head
                and agreement >= self.verify_threshold
            ):
                # LLM adds specificity under the head (팬츠 -> jeans, 톱 -> t_shirt).
                head_check = "refined"
                knowledge_certainty = agreement
            else:
                head_check = "corrected"
                category, base_type = head.category, head.item_type
                schema_valid = True
                knowledge_certainty = self.head_prior
        knowledge_certainty = round(knowledge_certainty, 4)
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


def _key(vote: Dict[str, object]) -> Tuple[str, str]:
    return str(vote["category"]), str(vote["base_type"])


def _elapsed(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 3)
