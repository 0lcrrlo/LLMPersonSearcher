"""Local demo server: Korean witness-text and image person search over a CCTV crop gallery.

  python -m person_searcher.app --database artifacts/test2_gallery.db
  -> http://127.0.0.1:8765

Needs Ollama (qwen2.5:7b) for text queries and the IRRA checkpoint for image /
blended search.  It binds to localhost only: the gallery holds CCTV crops, which
must not be exposed.  Standard library only (http.server), no web framework.
"""

import argparse
import base64
import json
import mimetypes
import threading
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from urllib.parse import urlparse

from person_searcher.app.service import MODES, SearchService

MAX_UPLOAD = 8 * 1024 * 1024


def make_handler(service: SearchService):
    lock = threading.Lock()  # models are not thread-safe; one search at a time
    page = resources.files("person_searcher.app").joinpath("static/index.html")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002 - quieter console
            print(f"[demo] {self.command} {self.path.split('?')[0]} {args[1] if len(args) > 1 else ''}")

        def _send(self, status, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, payload, status=HTTPStatus.OK) -> None:
            self._send(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")

        def do_GET(self):  # noqa: N802
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                return self._send(HTTPStatus.OK, page.read_bytes(), "text/html; charset=utf-8")
            if path == "/api/info":
                return self._json({"modes": MODES, "gallery_size": len(service.crops),
                                   "samples": service.sample_ids()})
            if path.startswith("/crop/"):
                try:
                    crop = service.crop_path(int(path.rsplit("/", 1)[1]))
                except (ValueError, KeyError):
                    return self._json({"error": "unknown crop"}, HTTPStatus.NOT_FOUND)
                if not crop.is_file():
                    return self._json({"error": "crop file missing"}, HTTPStatus.NOT_FOUND)
                return self._send(HTTPStatus.OK, crop.read_bytes(),
                                  mimetypes.guess_type(crop.name)[0] or "image/jpeg")
            return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_UPLOAD * 2:
                return self._json({"error": "요청이 너무 큽니다"}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                return self._json({"error": "JSON 형식이 아닙니다"}, HTTPStatus.BAD_REQUEST)
            path = urlparse(self.path).path
            limit = max(1, min(int(body.get("limit", 12)), 50))
            try:
                with lock:
                    if path == "/api/search":
                        mode = body.get("mode", "proposed")
                        if mode not in MODES:
                            raise ValueError(f"unknown mode: {mode}")
                        response = service.search_text(str(body.get("query", "")), mode, limit)
                    elif path == "/api/image-search":
                        image = body.get("image")
                        if image:
                            image = base64.b64decode(image.split(",", 1)[-1])
                            if len(image) > MAX_UPLOAD:
                                raise ValueError("이미지는 8MB 이하만 가능합니다")
                        detection = body.get("detection_id")
                        response = service.search_image(
                            image=image or None, detection_id=int(detection) if detection is not None else None,
                            query=str(body.get("query", "")), limit=limit)
                    else:
                        return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            except ValueError as exc:
                return self._json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:  # model not running, missing weights, ...
                traceback.print_exc()
                return self._json({"error": f"{type(exc).__name__}: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return self._json(response.to_dict())

    return Handler


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database", type=Path, default=Path("artifacts/test2_gallery.db"),
                        help="gallery SQLite DB with person_detection, person_attribute, crop_embedding")
    parser.add_argument("--model", default="qwen2.5:7b", help="Ollama model for query parsing")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--warmup", action="store_true", help="load IRRA and gallery vectors before serving")
    args = parser.parse_args(argv)

    service = SearchService(args.database, parser_model=args.model)
    if args.warmup:
        print("[demo] loading IRRA and gallery embeddings ...", flush=True)
        service.image_vectors()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(service))
    print(f"[demo] gallery {len(service.crops)} crops - open http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
