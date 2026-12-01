import io
import json
import sqlite3
import threading
import urllib.request
from http.server import ThreadingHTTPServer

from PIL import Image

from person_searcher.app.server import make_handler
from person_searcher.app.service import ALL_SOURCES, CLOTHING_SOURCES, SearchService, normalise
from person_searcher.domain.constraint_graph import ConstraintGraph, ItemNode

VLM, PERSON = CLOTHING_SOURCES[0], ALL_SOURCES[-1]
# id -> (attribute rows, image vector)
PEOPLE = {
    1: ([("outerwear", "brown", "coat", VLM), ("gender", None, "female", PERSON)], [1.0, 0.0, 0.0]),
    2: ([("outerwear", "black", "padded_coat", VLM), ("gender", None, "male", PERSON)], [0.0, 1.0, 0.0]),
    3: ([("outerwear", "brown", "coat", VLM), ("gender", None, "male", PERSON), ("bag", "black", "backpack", VLM)],
        [0.9, 0.1, 0.0]),
}
QUERY = ConstraintGraph(query="갈색 코트 여자, 가방 없음", items=[
    ItemNode(node_id="i0", group="clothing", category="outerwear", item_type="coat", colors=["brown"]),
    ItemNode(node_id="i1", group="accessories", category="bag", polarity="negative"),
    ItemNode(node_id="p_gender", group="person", category="gender", item_type="female", speaker_certainty=0.6),
])


class FakeParser:
    calls = 0

    def parse(self, query):
        FakeParser.calls += 1
        return QUERY


class FakeEmbedder:
    cache_key = "fake"

    def embed_text(self, text):
        return [1.0, 0.0, 0.0] if "woman" in text else [0.0, 1.0, 0.0]

    def embed_image(self, path):
        return [0.0, 0.0, 1.0]


class NoDetector:
    def detect(self, path):
        return iter(())


def build(tmp_path):
    db = tmp_path / "gallery.db"
    connection = sqlite3.connect(db)
    connection.executescript(
        """
        CREATE TABLE person_detection (id INTEGER PRIMARY KEY, video_id TEXT, frame_number INTEGER,
            category TEXT, crop_path TEXT);
        CREATE TABLE person_attribute (id INTEGER PRIMARY KEY, detection_id INTEGER, attribute_group TEXT,
            category TEXT, color TEXT, item_type TEXT, confidence REAL, source TEXT);
        CREATE TABLE crop_embedding (crop_path TEXT PRIMARY KEY, embedding TEXT NOT NULL, model_name TEXT NOT NULL,
            dimension INTEGER NOT NULL, updated_at TEXT);
        """
    )
    for detection_id, (rows, vector) in PEOPLE.items():
        crop = tmp_path / f"{detection_id}.jpg"
        Image.new("RGB", (8, 16), (detection_id * 40, 0, 0)).save(crop)
        connection.execute("INSERT INTO person_detection VALUES (?, 'v', 0, 'person', ?)", (detection_id, str(crop)))
        connection.execute("INSERT INTO crop_embedding VALUES (?, ?, 'fake', 3, NULL)", (str(crop), json.dumps(vector)))
        for category, color, item_type, source in rows:
            connection.execute(
                "INSERT INTO person_attribute (detection_id, attribute_group, category, color, item_type, confidence,"
                " source) VALUES (?, 'x', ?, ?, ?, 1.0, ?)", (detection_id, category, color, item_type, source))
    connection.commit()
    connection.close()
    return SearchService(db, parser=FakeParser(), embedder=FakeEmbedder(), detector=NoDetector())


def test_normalise_handles_constant_scores():
    assert normalise({1: 2.0, 2: 2.0}) == {1: 0.0, 2: 0.0}
    assert normalise({1: 0.0, 2: 4.0}) == {1: 0.0, 2: 1.0}


def test_proposed_mode_ranks_the_matching_person_first_and_keeps_everyone(tmp_path):
    service = build(tmp_path)
    response = service.search_text("갈색 코트 여자, 가방 없음", "proposed")
    assert [r["id"] for r in response.results][0] == 1
    assert response.candidate_count == 3
    assert response.irra_prompt.startswith("a woman")
    assert {n["polarity"] for n in response.graph} == {"positive", "negative"}


def test_sql_mode_filters_and_ignores_person_cues(tmp_path):
    service = build(tmp_path)
    response = service.search_text("갈색 코트 여자, 가방 없음", "sql")
    # brown coat filter keeps 1 and 3; gender is dropped (flat schema has no person fields)
    assert sorted(r["id"] for r in response.results) == [1, 3]
    assert response.irra_prompt == ""


def test_same_query_is_parsed_once_across_modes(tmp_path):
    service = build(tmp_path)
    FakeParser.calls = 0
    for mode in ("proposed", "attributes", "irra", "sql"):
        service.search_text("갈색 코트 여자, 가방 없음", mode)
    assert FakeParser.calls == 1


def test_image_query_by_gallery_crop_excludes_itself(tmp_path):
    service = build(tmp_path)
    response = service.search_image(detection_id=1)
    assert [r["id"] for r in response.results] == [3, 2]
    assert response.results[0]["image_similarity"] > response.results[1]["image_similarity"]


def test_text_plus_image_blends_both_scores(tmp_path):
    service = build(tmp_path)
    response = service.search_image(detection_id=2, query="갈색 코트 여자, 가방 없음")
    assert response.mode == "text+image"
    assert {r["id"] for r in response.results} == {1, 3}
    assert response.results[0]["id"] == 1  # text match outweighs 3's slightly higher image similarity


def test_uploaded_image_is_embedded(tmp_path):
    service = build(tmp_path)
    buffer = io.BytesIO()
    Image.new("RGB", (8, 16)).save(buffer, format="PNG")
    response = service.search_image(image=buffer.getvalue())
    assert response.reference == {"detected_box": None, "size": [8, 16]}
    assert len(response.results) == 3


def test_http_endpoints(tmp_path):
    service = build(tmp_path)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(service))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert b"<title>" in urllib.request.urlopen(base + "/").read()
        info = json.loads(urllib.request.urlopen(base + "/api/info").read())
        assert info["gallery_size"] == 3
        assert urllib.request.urlopen(base + "/crop/1").headers["Content-Type"] == "image/jpeg"
        request = urllib.request.Request(base + "/api/search", method="POST",
                                         data=json.dumps({"query": "x", "mode": "attributes"}).encode(),
                                         headers={"Content-Type": "application/json"})
        assert json.loads(urllib.request.urlopen(request).read())["results"][0]["id"] == 1
        bad = urllib.request.Request(base + "/api/search", method="POST",
                                     data=json.dumps({"query": "x", "mode": "nope"}).encode())
        try:
            urllib.request.urlopen(bad)
            raise AssertionError("expected 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
    finally:
        server.shutdown()
        server.server_close()
