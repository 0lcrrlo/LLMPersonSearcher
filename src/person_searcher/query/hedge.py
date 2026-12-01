"""Rule-based Korean hedge / negation / forgetting cue analysis.

This is the classic cue-lexicon approach from hedge detection research
(BioScope, CoNLL-2010) adapted to Korean witness-style person descriptions.
It is deliberately simple and deterministic: its role in the pipeline is an
*independent second signal* that is cross-checked against the LLM parse, not
a replacement for it.
"""

import re
from dataclasses import dataclass, field
from typing import List, Tuple

from person_searcher.domain.constraint_graph import CERTAINTY_VALUE

# Order matters: more specific patterns are checked before generic ones
# ("확실하지 않" must not be read as the certainty booster "확실").
UNKNOWN_CUES: Tuple[str, ...] = (
    "기억 안",
    "기억이 안",
    "기억은 안",
    "기억 못",
    "기억이 잘 안",
    "기억나지 않",
    "기억이 나지 않",
    "못 봤",
    "못봤",
    "안 보였",
    "확인 못",
    "모르겠어",
    "모르겠다",
    "모르겠네",
    "모르겠습니다",
)

POSSIBLE_CUES: Tuple[str, ...] = (
    "확실하지 않",
    "확실치 않",
    "확실하진 않",
    "자신 없",
    "일 수도",
    "ㄹ 수도",
    "수도 있",
    "인지 모르",
    "헷갈",
    "긴가민가",
    "모르겠지만",
    "모르겠는데",
    "잘 모르",
)

PROBABLE_CUES: Tuple[str, ...] = (
    "아마",
    "것 같",
    "거 같",
    "것같",
    "거같",
    "듯",
    "같았",
    "보였던",
    "처럼 보",
    "계열",
    "비슷한",
    "쯤",
    "느낌",
    "대충",
    "어렴풋",
)

CERTAIN_CUES: Tuple[str, ...] = (
    "분명",
    "확실",
    "틀림없",
    "정확히",
    "똑똑히",
)

# Negation of an item (not of the clause modality).
NEGATION_PATTERNS: Tuple[str, ...] = (
    r"안\s?(쓴|썼|쓰|입|입은|입었|멘|멨|메|든|들|신|신은|걸친|끼)",
    r"(쓰|입|메|들|신|걸치|끼)지\s?(않|않은|않았|않고)",
    r"없(는|었|고|이|어)",
    r"말고",
    r"아닌",
    r"아니(고|었|라)",
    r"빼고",
    r"제외",
)

CLAUSE_BOUNDARY = re.compile(r"[,.!?;]|(?<=는데)\s|(?<=지만)\s|(?<=고)\s|(?<=며)\s")


@dataclass
class CueAnalysis:
    certainty: float
    level: str
    polarity: str  # positive | negative | unknown
    cues: List[str] = field(default_factory=list)


def split_clauses(text: str) -> List[str]:
    parts = [part.strip() for part in CLAUSE_BOUNDARY.split(text)]
    return [part for part in parts if part]


def analyze_span(text: str) -> CueAnalysis:
    """Analyze one clause (or an evidence span) for modality and polarity."""

    cues: List[str] = []
    polarity = "positive"
    for cue in UNKNOWN_CUES:
        if cue in text:
            cues.append(f"unknown:{cue}")
            polarity = "unknown"
            break

    level = "plain"
    possible = [cue for cue in POSSIBLE_CUES if cue in text]
    probable = [cue for cue in PROBABLE_CUES if cue in text]
    if possible:
        level = "possible"
        cues.extend(f"possible:{cue}" for cue in possible)
    elif probable:
        level = "probable"
        cues.extend(f"probable:{cue}" for cue in probable)
    else:
        certain = [cue for cue in CERTAIN_CUES if cue in text]
        if certain:
            level = "certain"
            cues.extend(f"certain:{cue}" for cue in certain)

    if polarity == "positive":
        for pattern in NEGATION_PATTERNS:
            match = re.search(pattern, text)
            if match:
                cues.append(f"negation:{match.group(0)}")
                polarity = "negative"
                break

    return CueAnalysis(
        certainty=CERTAINTY_VALUE[level],
        level=level,
        polarity=polarity,
        cues=cues,
    )


def clauses_mentioning(query: str, needles: List[str]) -> List[str]:
    """Clauses that contain any of the given strings (whitespace-insensitive)."""

    compact_needles = ["".join(needle.split()) for needle in needles if needle.strip()]
    found: List[str] = []
    for clause in split_clauses(query):
        compact_clause = "".join(clause.split())
        if any(needle and needle in compact_clause for needle in compact_needles):
            found.append(clause)
    return found
