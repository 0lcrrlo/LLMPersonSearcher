import re
from typing import Dict


KOREAN_ENGLISH_TERMS: Dict[str, str] = {
    "사람": "person",
    "인물": "person",
    "파란": "blue",
    "파란색": "blue",
    "검은": "black",
    "검은색": "black",
    "빨간": "red",
    "흰": "white",
    "회색": "gray",
    "상의": "upper body",
    "하의": "lower body",
    "아우터": "outerwear",
    "반팔티": "short sleeve t-shirt",
    "티셔츠": "t-shirt",
    "청바지": "jeans",
    "크롭톱": "cropped top",
    "버뮤다 팬츠": "bermuda shorts",
    "가방": "bag",
    "모자": "hat",
    "신발": "shoes",
    "입은": "wearing",
    "입고": "wearing",
    "찾아줘": "find",
    "찾아": "find",
}


def translate_fashion_query(query: str) -> str:
    """Translate known Korean fashion terms before CLIP text encoding."""

    translated = query
    for korean, english in sorted(
        KOREAN_ENGLISH_TERMS.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    ):
        translated = translated.replace(korean, english)
    translated = re.sub(r"\s+", " ", translated).strip()
    translated = re.sub(
        r"(은|는|이|가|을|를|과|와|에|의|에서|처럼|듯)",
        "",
        translated,
    )
    translated = re.sub(r"\s+", " ", translated).strip()
    stopwords = {
        "사람",
        "person",
        "찾다",
        "찾아",
        "find",
        "입은",
        "입고",
        "wearing",
        "보이는",
    }
    words = [
        word
        for word in translated.split()
        if word.lower() not in stopwords
    ]
    # Keep clothing and scene terms, but drop Korean particles and generic
    # search verbs to make a compact CLIP prompt.
    translated = " ".join(words)
    return translated
