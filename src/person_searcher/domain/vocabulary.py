"""Closed canonical vocabulary shared by the parser, dictionary and executor.

The item types and colors follow the attribute-extraction handoff spec
(PersonAttribute_Extraction_Team_Handoff, section 6) so that every value the
query side produces can be joined against ``person_attribute`` rows written by
the vision extractor.  Anything outside this vocabulary (crop, oversized,
leather, ...) is kept as a *modifier* and handled by CLIP re-ranking instead
of SQL.
"""

from typing import Dict, Literal, Optional, Tuple

CATEGORIES: Tuple[str, ...] = (
    "upper_body",
    "lower_body",
    "outerwear",
    "bag",
    "hat",
    "shoes",
)

Category = Literal["upper_body", "lower_body", "outerwear", "bag", "hat", "shoes"]

GROUP_OF_CATEGORY: Dict[str, str] = {
    "upper_body": "clothing",
    "lower_body": "clothing",
    "outerwear": "clothing",
    "bag": "accessories",
    "hat": "accessories",
    "shoes": "accessories",
    "upper_pattern": "clothing",
    "gender": "person",
    "age_group": "person",
}

# Apparent (not identified) gender and age group of the whole person.  They are
# stored as person_attribute rows (group "person", value in item_type) and
# queried as item nodes, so the executor scores them like any other field.
PERSON_CATEGORIES: Tuple[str, ...] = ("gender", "age_group")
GENDERS: Tuple[str, ...] = ("female", "male")
AGE_GROUPS: Tuple[str, ...] = ("child", "teen", "young_adult", "middle_aged", "older")  # ordered
Gender = Literal["", "female", "male"]
AgeGroup = Literal["", "child", "teen", "young_adult", "middle_aged", "older"]

# item_type -> parent node in the concept graph.  Parents are either another
# item type (is-a) or a category root.
ITEM_TYPE_PARENT: Dict[str, str] = {
    # upper body
    "t_shirt": "upper_body",
    "shirt": "upper_body",
    "hoodie": "upper_body",
    "sweater": "upper_body",
    "dress": "upper_body",
    # outerwear
    "jacket": "outerwear",
    "coat": "outerwear",
    "anorak": "jacket",
    "padded_coat": "coat",
    # lower body
    "pants": "lower_body",
    "jeans": "pants",
    "leggings": "pants",
    "shorts": "lower_body",
    "skirt": "lower_body",
    # accessories
    "bag": "bag",
    "backpack": "bag",
    "cross_body_bag": "bag",
    "tote_bag": "bag",
    "hat": "hat",
    "cap": "hat",
    "beanie": "hat",
    "other_hat": "hat",
    "shoes": "shoes",
}

# Upper-garment patterns, stored as category "upper_pattern" with the
# pattern in item_type (asked by clarifying questions, never filtered on).
PATTERNS: Tuple[str, ...] = ("solid", "striped", "checked", "logo_text", "print")

ITEM_TYPES: Tuple[str, ...] = tuple(ITEM_TYPE_PARENT)

ItemType = Literal[
    "",
    "t_shirt",
    "shirt",
    "hoodie",
    "sweater",
    "dress",
    "jacket",
    "coat",
    "anorak",
    "padded_coat",
    "pants",
    "jeans",
    "leggings",
    "shorts",
    "skirt",
    "bag",
    "backpack",
    "cross_body_bag",
    "tote_bag",
    "hat",
    "shoes",
]

COLORS: Tuple[str, ...] = (
    "blue",
    "black",
    "red",
    "white",
    "gray",
    "yellow",
    "brown",
    "green",
    "pink",
    "purple",
    "orange",
    "navy",
    "beige",
)

Color = Literal[
    "blue",
    "black",
    "red",
    "white",
    "gray",
    "yellow",
    "brown",
    "green",
    "pink",
    "purple",
    "orange",
    "navy",
    "beige",
]

# Visual modifiers that the attribute table cannot express.  They are routed
# to CLIP re-ranking.  The list is closed so evaluation stays objective.
MODIFIERS: Tuple[str, ...] = (
    "cropped",
    "oversized",
    "slim",
    "wide",
    "long",
    "short",
    "mini",
    "high_waist",
    "flared",
    "short_sleeve",
    "long_sleeve",
    "sleeveless",
    "hooded",
    "zip_up",
    "leather",
    "denim",
    "knit",
    "fleece",
    "cargo",
    "pleated",
    "striped",
    "checked",
    "polo",
    "crochet",
    "techwear",
    "puffer",
    "trench",
    "bodysuit",
    "sweatshirt",
    "messenger",
    "shoulder",
    "slip_on",
    "high_top",
    "sneakers",
    "canvas",
    "jogger",
)

# Upper garments and outerwear are frequently labelled interchangeably by
# attribute extractors (the handoff example stores a jacket as upper_body),
# so the executor treats them as one visible-upper group when matching rows.
CATEGORY_MATCH_GROUP: Dict[str, Tuple[str, ...]] = {
    "upper_body": ("upper_body", "outerwear"),
    "outerwear": ("outerwear", "upper_body"),
    "lower_body": ("lower_body",),
    "bag": ("bag",),
    "hat": ("hat",),
    "shoes": ("shoes",),
    "upper_pattern": ("upper_pattern",),
    "gender": ("gender",),
    "age_group": ("age_group",),
}

# Fixed-schema surface lexicon: the "known" Korean terms a conventional
# fixed-dictionary system understands.  Compound or trendy terms are left out
# on purpose; they are what the self-learning dictionary must resolve.
# surface -> (category, item_type, modifiers)
SURFACE_LEXICON: Dict[str, Tuple[str, str, Tuple[str, ...]]] = {
    "상의": ("upper_body", "", ()),
    "윗옷": ("upper_body", "", ()),
    "톱": ("upper_body", "", ()),
    "탑": ("upper_body", "", ()),
    "티": ("upper_body", "t_shirt", ()),
    "티셔츠": ("upper_body", "t_shirt", ()),
    "반팔티": ("upper_body", "t_shirt", ("short_sleeve",)),
    "반팔": ("upper_body", "t_shirt", ("short_sleeve",)),
    "긴팔티": ("upper_body", "t_shirt", ("long_sleeve",)),
    "셔츠": ("upper_body", "shirt", ()),
    "와이셔츠": ("upper_body", "shirt", ()),
    "블라우스": ("upper_body", "shirt", ()),
    "후드티": ("upper_body", "hoodie", ("hooded",)),
    "후드": ("upper_body", "hoodie", ("hooded",)),
    "스웨터": ("upper_body", "sweater", ()),
    "니트": ("upper_body", "sweater", ("knit",)),
    "원피스": ("upper_body", "dress", ()),
    "아우터": ("outerwear", "", ()),
    "겉옷": ("outerwear", "", ()),
    "재킷": ("outerwear", "jacket", ()),
    "자켓": ("outerwear", "jacket", ()),
    "점퍼": ("outerwear", "jacket", ()),
    "잠바": ("outerwear", "jacket", ()),
    "코트": ("outerwear", "coat", ()),
    "패딩": ("outerwear", "padded_coat", ("puffer",)),
    "아노락": ("outerwear", "anorak", ()),
    "하의": ("lower_body", "", ()),
    "바지": ("lower_body", "pants", ()),
    "팬츠": ("lower_body", "pants", ()),
    "청바지": ("lower_body", "jeans", ("denim",)),
    "레깅스": ("lower_body", "leggings", ()),
    "반바지": ("lower_body", "shorts", ()),
    "치마": ("lower_body", "skirt", ()),
    "스커트": ("lower_body", "skirt", ()),
    "가방": ("bag", "bag", ()),
    "백": ("bag", "bag", ()),
    "백팩": ("bag", "backpack", ()),
    "책가방": ("bag", "backpack", ()),
    "크로스백": ("bag", "cross_body_bag", ()),
    "모자": ("hat", "hat", ()),
    "캡": ("hat", "hat", ()),
    "신발": ("shoes", "shoes", ()),
    "운동화": ("shoes", "shoes", ("sneakers",)),
    "구두": ("shoes", "shoes", ()),
}

KOREAN_COLOR_LEXICON: Dict[str, Tuple[str, ...]] = {
    "파란": ("blue",),
    "파란색": ("blue",),
    "파랑": ("blue",),
    "하늘색": ("blue",),
    "검은": ("black",),
    "검은색": ("black",),
    "검정": ("black",),
    "검정색": ("black",),
    "까만": ("black",),
    "빨간": ("red",),
    "빨간색": ("red",),
    "빨강": ("red",),
    "흰": ("white",),
    "흰색": ("white",),
    "하얀": ("white",),
    "하얀색": ("white",),
    "회색": ("gray",),
    "노란": ("yellow",),
    "노란색": ("yellow",),
    "갈색": ("brown",),
    "초록": ("green",),
    "초록색": ("green",),
    "녹색": ("green",),
    "카키": ("green",),
    "분홍": ("pink",),
    "분홍색": ("pink",),
    "핑크": ("pink",),
    "보라": ("purple",),
    "보라색": ("purple",),
    "주황": ("orange",),
    "주황색": ("orange",),
    "남색": ("navy",),
    "네이비": ("navy",),
    "베이지": ("beige",),
    "어두운": ("black", "navy", "gray"),
    "밝은": ("white", "beige"),
}

COLOR_ALIASES: Dict[str, str] = {
    "grey": "gray",
    "dark_blue": "navy",
    "khaki": "green",
    "ivory": "white",
    "cream": "beige",
    "tan": "beige",
}


def normalize_color(value: str) -> Optional[str]:
    """Return a canonical color or ``None`` when it is outside the vocabulary."""

    color = value.strip().lower().replace(" ", "_")
    color = COLOR_ALIASES.get(color, color)
    if color in COLORS:
        return color
    korean = KOREAN_COLOR_LEXICON.get(value.strip())
    if korean and len(korean) == 1:
        return korean[0]
    return None


def category_of_item_type(item_type: str) -> Optional[str]:
    """Walk the is-a chain until a category root is reached."""

    node = item_type
    seen = set()
    while node in ITEM_TYPE_PARENT and node not in seen:
        seen.add(node)
        parent = ITEM_TYPE_PARENT[node]
        if parent in CATEGORIES:
            return parent
        node = parent
    return node if node in CATEGORIES else None
