"""Local web server for the annotation page.

Run it, then open the printed address in a browser. It only listens on this computer.
"""

import argparse
import json
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from inci_lens.annotation.prepare import ANNOTATION_DIR, ITEMS_PATH, TARGET
from inci_lens.annotation.store import AnnotationStore, clean_annotation

PAGE_PATH = Path(__file__).with_name("page.html")
MAX_BODY_BYTES = 100_000
LOCAL_HOSTS = ("127.0.0.1", "localhost")


@dataclass
class App:
    items: list[dict]
    store: AnnotationStore
    photo_dir: Path
    page: str

    @property
    def codes(self) -> set[str]:
        return {item["code"] for item in self.items}


def make_handler(app: App) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            """Keep the terminal quiet."""

        def _send(
            self, status: int, body: bytes, content_type: str, cache: str = "no-store"
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload: object) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send(status, body, "application/json; charset=utf-8")

        def _local(self) -> bool:
            """Refuse requests whose Host header is not this computer (DNS rebinding)."""
            host = self.headers.get("Host", "").rsplit(":", 1)[0]
            return host in LOCAL_HOSTS

        def do_GET(self) -> None:
            if not self._local():
                return self._json(HTTPStatus.FORBIDDEN, {"error": "forbidden"})
            if self.path == "/":
                return self._send(HTTPStatus.OK, app.page.encode(), "text/html; charset=utf-8")
            if self.path == "/api/items":
                return self._json(
                    HTTPStatus.OK,
                    {"items": app.items, "annotations": app.store.load(), "target": TARGET},
                )
            if self.path.startswith("/photo/") and self.path.endswith(".jpg"):
                code = self.path.removeprefix("/photo/").removesuffix(".jpg")
                photo = app.photo_dir / f"{code}.jpg"
                if code in app.codes and photo.exists():
                    return self._send(
                        HTTPStatus.OK, photo.read_bytes(), "image/jpeg", "max-age=3600"
                    )
            self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:
            if not self._local():
                return self._json(HTTPStatus.FORBIDDEN, {"error": "forbidden"})
            if self.path != "/api/annotation":
                return self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_BODY_BYTES:
                return self._json(HTTPStatus.BAD_REQUEST, {"error": "invalid size"})
            try:
                annotation = clean_annotation(json.loads(self.rfile.read(length)), app.codes)
            except ValueError as error:  # json.JSONDecodeError is a ValueError
                return self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            self._json(HTTPStatus.OK, {"annotations": app.store.save(annotation)})

    return Handler


def make_server(app: App, port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(app))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    if not ITEMS_PATH.exists():
        raise SystemExit("Run `python -m inci_lens.annotation.prepare` first.")
    app = App(
        items=json.loads(ITEMS_PATH.read_text(encoding="utf-8")),
        store=AnnotationStore(),
        photo_dir=ANNOTATION_DIR / "photos",
        page=PAGE_PATH.read_text(encoding="utf-8"),
    )
    server = make_server(app, args.port)
    print(f"Annotation page: http://localhost:{args.port}   (stop with Ctrl+C)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. Your annotations are saved.")


if __name__ == "__main__":
    main()
