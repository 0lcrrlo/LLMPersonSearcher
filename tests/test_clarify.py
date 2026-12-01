import sqlite3

from person_searcher.domain.constraint_graph import ConstraintGraph, ItemNode
from person_searcher.retrieval import GraphSearchExecutor
from person_searcher.retrieval.clarify import DEFAULT_FIELDS, ClarificationPlanner


def gallery(path, people):
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE person_detection (id INTEGER PRIMARY KEY, video_id TEXT, frame_number INTEGER,
            category TEXT, crop_path TEXT);
        CREATE TABLE person_attribute (id INTEGER PRIMARY KEY, detection_id INTEGER, attribute_group TEXT,
            category TEXT, color TEXT, item_type TEXT, confidence REAL, source TEXT);
        """
    )
    for detection_id, rows in people.items():
        connection.execute("INSERT INTO person_detection VALUES (?, 'v', 0, 'person', '')", (detection_id,))
        for category, color, item_type, confidence in rows:
            connection.execute(
                "INSERT INTO person_attribute (detection_id, attribute_group, category, color, item_type, "
                "confidence, source) VALUES (?, 'clothing', ?, ?, ?, ?, 'vlm')",
                (detection_id, category, color, item_type, confidence),
            )
    connection.commit()
    connection.close()


BLACK = [("outerwear", "black", "padded_coat", 0.9), ("lower_body", "black", "pants", 0.9)]
QUERY = ConstraintGraph(items=[
    ItemNode(node_id="i0", group="clothing", category="outerwear", colors=["black"], speaker_certainty=0.9),
    ItemNode(node_id="i1", group="clothing", category="lower_body", colors=["black"], speaker_certainty=0.9),
])


def test_bag_question_splits_identical_black_outfits(tmp_path):
    db = tmp_path / "g.db"
    # Six identical black outfits; half carry a confidently detected backpack.
    people = {i: BLACK + ([("bag", "black", "backpack", 0.95)] if i % 2 else []) for i in range(1, 7)}
    gallery(db, people)
    executor = GraphSearchExecutor(db)
    planner = ClarificationPlanner(executor, fields=[f for f in DEFAULT_FIELDS if f.name in {"bag", "upper_kind"}])
    choice = planner.choose(QUERY, executor.search(QUERY, limit=10))
    assert choice is not None and choice.field.name == "bag"
    # < 1 bit: absence of a bag row is only 0.5 reliable, r_f = 0.88, 15% "don't know".
    assert 0.1 < choice.gain < 1.0


def test_reliable_policy_avoids_fields_the_camera_cannot_verify(tmp_path):
    db = tmp_path / "g.db"
    # Shoe colours split the candidates but are extracted with very low c_p;
    # bags split them too and are extracted reliably.
    people = {}
    for i in range(1, 7):
        rows = list(BLACK)
        rows.append(("shoes", "white" if i % 2 else "black", "shoes", 0.2))
        if i in (1, 4):
            rows.append(("bag", "black", "backpack", 0.95))
        people[i] = rows
    gallery(db, people)
    executor = GraphSearchExecutor(db)
    fields = [f for f in DEFAULT_FIELDS if f.name in {"bag", "shoes_color"}]
    outcome = executor.search(QUERY, limit=10)
    assert ClarificationPlanner(executor, fields=fields, policy="perfect").choose(QUERY, outcome).field.name == "shoes_color"
    assert ClarificationPlanner(executor, fields=fields, policy="reliable").choose(QUERY, outcome).field.name == "bag"


def test_answer_becomes_an_edge_and_reranks(tmp_path):
    db = tmp_path / "g.db"
    people = {i: BLACK + ([("bag", "black", "backpack", 0.95)] if i == 3 else []) for i in range(1, 5)}
    gallery(db, people)
    executor = GraphSearchExecutor(db)
    bag = next(f for f in DEFAULT_FIELDS if f.name == "bag")
    refined = ClarificationPlanner.apply_answer(QUERY, bag, "yes")
    assert refined.items[-1].category == "bag" and refined.items[-1].polarity == "positive"
    assert executor.search(refined, limit=10).results[0]["id"] == 3

    negative = ClarificationPlanner.apply_answer(QUERY, bag, "no")
    assert 3 not in [row["id"] for row in executor.search(negative, limit=10).results]

    unknown = ClarificationPlanner.apply_answer(QUERY, bag, None)
    assert unknown.items[-1].polarity == "unknown"


def test_fields_already_in_the_query_are_not_asked(tmp_path):
    db = tmp_path / "g.db"
    gallery(db, {1: BLACK, 2: BLACK})
    executor = GraphSearchExecutor(db)
    planner = ClarificationPlanner(executor)
    asked = planner.asked(QUERY)
    assert {"upper_color", "lower_color"} <= asked
    assert "bag" not in asked


def test_calibrated_camera_reliability_steers_away_from_consistently_wrong_fields(tmp_path):
    db = tmp_path / "g.db"
    # Garment type splits candidates with high c_p, but the extractor is known
    # to be wrong on that field most of the time; bags split them reliably.
    people = {}
    for i in range(1, 7):
        rows = [("outerwear", "black", "padded_coat" if i % 2 else "coat", 0.95), ("lower_body", "black", "pants", 0.9)]
        if i in (1, 4):
            rows.append(("bag", "black", "backpack", 0.95))
        people[i] = rows
    gallery(db, people)
    executor = GraphSearchExecutor(db)
    fields = [f for f in DEFAULT_FIELDS if f.name in {"bag", "upper_kind"}]
    outcome = executor.search(QUERY, limit=10)
    plain = ClarificationPlanner(executor, fields=fields, policy="reliable").choose(QUERY, outcome)
    calibrated = ClarificationPlanner(
        executor, fields=fields, policy="reliable", camera_reliability={"upper_kind": 0.3, "bag": 0.9}
    ).choose(QUERY, outcome)
    assert plain.field.name == "upper_kind"
    assert calibrated.field.name == "bag"
