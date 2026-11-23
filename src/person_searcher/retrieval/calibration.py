"""Per-field calibration of the camera confidence c_p.

Agreement-based c_p is one number per attribute row, shared by colour and
garment type, and it cannot see an extractor that is *consistently* wrong
(three samples all answering "jacket").  Calibration replaces it, per field
(region x colour/type), by the extractor's measured accuracy in that c_p bin
on labeled crops:

    c_cal(field, c_p) = (hits + 1) / (n + 2)   within the bin of c_p

(Laplace smoothing; bins with fewer than ``min_count`` crops fall back to the
field's overall accuracy).  The executor then uses c_cal instead of c_p in
m = c * match + (1 - c) * base_rate, separately for colour and type.
"""

from bisect import bisect_right
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

BIN_EDGES: Tuple[float, ...] = (0.5, 0.75)  # bins [0, .5), [.5, .75), [.75, 1]

REGION_OF_CATEGORY = {
    "outerwear": "upper", "upper_body": "upper", "lower_body": "lower",
    "bag": "bag", "hat": "hat", "shoes": "shoes", "upper_pattern": "upper_pattern",
    "gender": "gender", "age_group": "age_group",
}


def field_key(category: str, attribute: str) -> str:
    return f"{REGION_OF_CATEGORY.get(category, category)}.{attribute}"


@dataclass
class PerceptionCalibration:
    table: Dict[str, List[float]] = field(default_factory=dict)  # key -> accuracy per bin

    def confidence(self, category: str, attribute: str, raw: Optional[float]) -> Optional[float]:
        bins = self.table.get(field_key(category, attribute))
        if bins is None:
            return raw
        return bins[bisect_right(BIN_EDGES, raw if raw is not None else 1.0)]

    @classmethod
    def fit(cls, observations: Iterable[Tuple[str, float, bool]], min_count: int = 5) -> "PerceptionCalibration":
        """observations: (field key, raw c_p, extracted value == label)."""

        grouped: Dict[str, List[Tuple[int, bool]]] = {}
        for key, raw, hit in observations:
            grouped.setdefault(key, []).append((bisect_right(BIN_EDGES, raw), hit))
        table = {}
        for key, items in grouped.items():
            overall = (sum(h for _, h in items) + 1) / (len(items) + 2)
            accuracies = []
            for index in range(len(BIN_EDGES) + 1):
                hits = [h for b, h in items if b == index]
                accuracies.append((sum(hits) + 1) / (len(hits) + 2) if len(hits) >= min_count else overall)
            table[key] = [round(a, 4) for a in accuracies]
        return cls(table)

    def to_dict(self) -> Dict[str, Sequence[float]]:
        return dict(self.table)


CONFUSION_BIN_EDGE = 0.9  # three-sample agreement: unanimous (x resolution) vs not


@dataclass
class ConfusionCalibration:
    """P(true value | value the camera read, agreement bin) per categorical field.

    For fields whose errors are *systematic* (the VLM reads most people in their
    20s-30s as 40s-50s), a scalar confidence cannot help: it only says how often
    a reading is right, not what the truth is when it is wrong.  The confusion
    table gives the posterior over true values, and the executor scores

        m = sum_v P(true = v | read, bin) * sim(query value, v)

    Laplace smoothing (alpha per value); a (read, bin) cell with fewer than
    ``min_count`` observations falls back to the read value over both bins.
    """

    values: Dict[str, List[str]] = field(default_factory=dict)  # field -> value order
    table: Dict[str, Dict[str, List[float]]] = field(default_factory=dict)  # field -> "read|bin" -> probs

    def posterior(self, field_name: str, read: Optional[str], raw: Optional[float]) -> Optional[Dict[str, float]]:
        cells = self.table.get(field_name)
        if cells is None or read is None:
            return None
        cell = cells.get(f"{read}|{_conf_bin(raw)}") or cells.get(f"{read}|*")
        if cell is None:
            return None
        return dict(zip(self.values[field_name], cell))

    @classmethod
    def fit(cls, observations: Iterable[Tuple[str, str, Optional[float], str]],
            values: Dict[str, Sequence[str]], alpha: float = 1.0, min_count: int = 10) -> "ConfusionCalibration":
        """observations: (field, read value, raw c_p, true value)."""

        counts: Dict[str, Dict[str, Dict[str, int]]] = {}
        for field_name, read, raw, true in observations:
            if field_name not in values or true not in values[field_name]:
                continue
            cells = counts.setdefault(field_name, {})
            for cell in (f"{read}|{_conf_bin(raw)}", f"{read}|*"):
                row = cells.setdefault(cell, {})
                row[true] = row.get(true, 0) + 1
        table: Dict[str, Dict[str, List[float]]] = {}
        for field_name, cells in counts.items():
            order = list(values[field_name])
            out = {}
            for cell, row in cells.items():
                n = sum(row.values())
                if not cell.endswith("|*") and n < min_count:
                    continue
                out[cell] = [round((row.get(v, 0) + alpha) / (n + alpha * len(order)), 4) for v in order]
            table[field_name] = out
        return cls({k: list(v) for k, v in values.items() if k in table}, table)

    def to_dict(self) -> Dict[str, object]:
        return {"values": self.values, "table": self.table}


def _conf_bin(raw: Optional[float]) -> str:
    return "hi" if raw is None or raw >= CONFUSION_BIN_EDGE else "lo"
