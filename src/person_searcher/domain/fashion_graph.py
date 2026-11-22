"""Fashion concept graph: is-a hierarchy plus head-noun anchoring.

The graph serves three purposes in the pipeline:

1. *Relaxation* - when a hard constraint returns nothing, walk up the is-a
   chain (``padded_coat -> coat -> outerwear``) instead of jumping straight to
   an expensive multimodal fallback.
2. *Partial credit* - an attribute row whose item type is an ancestor or
   descendant of the queried type is a weaker, but still valid, match.
3. *Structural verification* of learned terms - Korean fashion compounds are
   mostly ``[modifier] + [head noun]`` (롱+패딩, 버뮤다+팬츠).  When the head
   noun is a known node, its category must agree with the category the LLM
   inferred; otherwise the learned mapping is treated as suspicious.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .vocabulary import (
    AGE_GROUPS,
    CATEGORIES,
    CATEGORY_MATCH_GROUP,
    ITEM_TYPE_PARENT,
    SURFACE_LEXICON,
    category_of_item_type,
)


@dataclass(frozen=True)
class HeadNoun:
    surface: str
    category: str
    item_type: str


class FashionConceptGraph:
    """Small in-memory is-a graph over canonical item types."""

    def __init__(
        self,
        parents: Optional[Dict[str, str]] = None,
        lexicon: Optional[Dict[str, Tuple[str, str, Tuple[str, ...]]]] = None,
    ) -> None:
        self.parents: Dict[str, str] = dict(parents or ITEM_TYPE_PARENT)
        self.lexicon = dict(lexicon or SURFACE_LEXICON)
        # Longest surfaces first so 청바지 wins over 바지 during suffix search.
        self._surfaces_by_length = sorted(self.lexicon, key=len, reverse=True)

    # ------------------------------------------------------------------ nodes
    def is_item_type(self, node: str) -> bool:
        return node in self.parents

    def category_of(self, item_type: str) -> Optional[str]:
        if item_type in CATEGORIES:
            return item_type
        return category_of_item_type(item_type)

    def parent(self, node: str) -> Optional[str]:
        parent = self.parents.get(node)
        if parent is None or parent == node:
            return None
        return parent

    def ancestors(self, node: str) -> List[str]:
        chain: List[str] = []
        current = self.parent(node)
        while current is not None and current not in chain:
            chain.append(current)
            if current in CATEGORIES:
                break
            current = self.parent(current)
        return chain

    def descendants_and_self(self, item_type: str) -> List[str]:
        """``pants`` -> [pants, jeans, leggings]: a row of a subtype satisfies
        a query for its supertype."""

        if not item_type:
            return []
        found = [item_type]
        changed = True
        while changed:
            changed = False
            for child, parent in self.parents.items():
                if parent in found and child not in found and child != parent:
                    found.append(child)
                    changed = True
        return found

    def relaxation_chain(self, item_type: str) -> List[str]:
        """Item types to try, from most to least specific ("" = category only)."""

        if not item_type:
            return [""]
        chain = [item_type]
        for ancestor in self.ancestors(item_type):
            chain.append("" if ancestor in CATEGORIES else ancestor)
        if chain[-1] != "":
            chain.append("")
        return chain

    def type_similarity(self, query_type: str, row_type: Optional[str]) -> float:
        """1.0 exact, 0.5 for a direct is-a neighbour, 0.0 otherwise."""

        if not query_type:
            return 1.0
        if not row_type:
            return 0.0
        if query_type == row_type:
            return 1.0
        if query_type in AGE_GROUPS and row_type in AGE_GROUPS:
            # adjacent apparent age groups are easily confused (30s vs 40s)
            gap = abs(AGE_GROUPS.index(query_type) - AGE_GROUPS.index(row_type))
            return 0.5 if gap == 1 else 0.0
        query_chain = [query_type, *self.ancestors(query_type)]
        row_chain = [row_type, *self.ancestors(row_type)]
        if row_type in query_chain or query_type in row_chain:
            return 0.5
        return 0.0

    @staticmethod
    def category_matches(query_category: str, row_category: str) -> bool:
        return row_category in CATEGORY_MATCH_GROUP.get(
            query_category, (query_category,)
        )

    def is_consistent(self, category: str, item_type: str) -> bool:
        """An item type must live under the stated category (schema validity)."""

        if not item_type:
            return category in CATEGORIES
        type_category = self.category_of(item_type)
        if type_category is None:
            return False
        return self.category_matches(category, type_category)

    # -------------------------------------------------------------- head noun
    def lookup(self, surface: str) -> Optional[Tuple[str, str, Tuple[str, ...]]]:
        return self.lexicon.get(_compact(surface))

    def head_noun(self, term: str) -> Optional[HeadNoun]:
        """Return the longest known lexicon entry that ends the compound."""

        compact = _compact(term)
        for surface in self._surfaces_by_length:
            if compact.endswith(surface) and compact != surface:
                category, item_type, _ = self.lexicon[surface]
                return HeadNoun(surface=surface, category=category, item_type=item_type)
        return None

    def head_consistency(self, term: str, category: str) -> Optional[bool]:
        """True/False when a head noun exists, None when it cannot be checked."""

        head = self.head_noun(term)
        if head is None:
            return None
        return self.category_matches(category, head.category)

    def to_dot(self) -> str:
        lines = ["digraph fashion {", "  rankdir=BT;"]
        for child, parent in sorted(self.parents.items()):
            if child != parent:
                lines.append(f'  "{child}" -> "{parent}" [label="is_a"];')
        lines.append("}")
        return "\n".join(lines)


def _compact(text: str) -> str:
    return "".join(text.split())
