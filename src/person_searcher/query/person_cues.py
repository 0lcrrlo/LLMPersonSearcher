"""Korean words for apparent gender and age group ("40대 아저씨", "젊은 여자").

A closed lexicon: these expressions are few and conventional, so they are the
fixed-dictionary counterpart of the clothing lexicon.  The graph parser uses
the LLM's reading first and this lexicon to fill a field the LLM left empty.
"""

import re
from dataclasses import dataclass
from typing import List

GENDER_WORDS = {
    "여자": "female", "여성": "female", "여학생": "female", "아주머니": "female", "아줌마": "female",
    "할머니": "female", "아가씨": "female", "소녀": "female", "여고생": "female", "여중생": "female",
    "남자": "male", "남성": "male", "남학생": "male", "아저씨": "male", "할아버지": "male",
    "소년": "male", "남고생": "male", "남중생": "male", "총각": "male",
}
AGE_WORDS = {
    "어린이": "child", "꼬마": "child", "초등학생": "child", "어린아이": "child",
    "청소년": "teen", "중학생": "teen", "고등학생": "teen", "고딩": "teen", "중딩": "teen",
    "여학생": "teen", "남학생": "teen", "여고생": "teen", "여중생": "teen", "남고생": "teen",
    "남중생": "teen", "소녀": "teen", "소년": "teen",
    "대학생": "young_adult", "젊은": "young_adult", "청년": "young_adult", "아가씨": "young_adult",
    "총각": "young_adult",
    "중년": "middle_aged", "아저씨": "middle_aged", "아주머니": "middle_aged", "아줌마": "middle_aged",
    "노인": "older", "어르신": "older", "할머니": "older", "할아버지": "older", "나이 든": "older",
    "나이든": "older", "노년": "older",
}
DECADE_AGE = {1: "teen", 2: "young_adult", 3: "young_adult", 4: "middle_aged", 5: "middle_aged"}
_DECADE = re.compile(r"([1-9])0\s*대")


@dataclass(frozen=True)
class PersonCue:
    category: str  # gender | age_group
    value: str
    surface: str
    start: int


def find_person_cues(query: str) -> List[PersonCue]:
    """All gender / age cues in order of appearance (longest word wins at a position)."""

    cues: List[PersonCue] = []
    taken: List[range] = []
    for words, category in ((GENDER_WORDS, "gender"), (AGE_WORDS, "age_group")):
        taken = []
        for word in sorted(words, key=len, reverse=True):
            for match in re.finditer(re.escape(word), query):
                if any(match.start() in span for span in taken):
                    continue
                taken.append(range(match.start(), match.end()))
                cues.append(PersonCue(category, words[word], word, match.start()))
    for match in _DECADE.finditer(query):
        decade = int(match.group(1))
        cues.append(PersonCue("age_group", DECADE_AGE.get(decade, "older"), match.group(0), match.start()))
    return sorted(cues, key=lambda cue: cue.start)
