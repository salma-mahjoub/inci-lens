"""Local web page to transcribe the real text lines prepared by `lines_prepare`.

    uv run python -m inci_lens.annotation.lines_server

Then open the printed address. It only listens on this computer. Every answer is saved at once in
`annotations/real_lines_v1.json`, so the work can be stopped and resumed at any time.
"""

import argparse
import json
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from inci_lens.annotation.lines_prepare import ITEMS_PATH, LINES_DIR
from inci_lens.annotation.store import AnnotationStore

PAGE_PATH = Path(__file__).with_name("lines_page.html")
ANNOTATIONS_PATH = Path("annotations/real_lines_v1.json")
TARGET = 500
MAX_BODY_BYTES = 10_000
MAX_TEXT_LENGTH = 400
LOCAL_HOSTS = ("127.0.0.1", "localhost")


def clean_line(payload: object, codes: set[str]) -> dict:
    """Return the answer to store, or raise ValueError if it is not acceptable."""
    if not isinstance(payload, dict):
        raise ValueError("The answer must be an object.")
    code, status = payload.get("code"), payload.get("status")
    if code not in codes:
        raise ValueError("Unknown line.")
    if status == "skip":
        return {"code": code, "status": status, "text": ""}
    if status != "done":
        raise ValueError("Unknown status.")
    text = payload.get("text")
    text = " ".join(text.split()) if isinstance(text, str) else ""
    if not text or len(text) > MAX_TEXT_LENGTH:
        raise ValueError("The text is empty or too long: skip the line if it cannot be read.")
    return {"code": code, "status": status, "text": text}


@dataclass
class App:
    items: list[dict]
    store: AnnotationStore
    crop_dir: Path
    page: str

    @property
    def codes(self) -> set[str]:
        return {item["code"] for item in self.items}


def make_handler(app: App) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            """Keep the terminal quiet."""

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload: object) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send(status, body, "application/json; charset=utf-8")

        def _local(self) -> bool:
            """Refuse requests whose Host header is not this computer (DNS rebinding)."""
            return self.headers.get("Host", "").rsplit(":", 1)[0] in LOCAL_HOSTS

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
            code = self.path.removeprefix("/line/").removesuffix(".png")
            if self.path.startswith("/line/") and code in app.codes:
                crop = app.crop_dir / f"{code}.png"
                if crop.exists():
                    return self._send(HTTPStatus.OK, crop.read_bytes(), "image/png")
            self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:
            # A JSON content type cannot be sent by another web site without permission.
            if not self._local() or self.headers.get("Content-Type") != "application/json":
                return self._json(HTTPStatus.FORBIDDEN, {"error": "forbidden"})
            if self.path != "/api/line":
                return self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_BODY_BYTES:
                return self._json(HTTPStatus.BAD_REQUEST, {"error": "invalid size"})
            try:
                answer = clean_line(json.loads(self.rfile.read(length)), app.codes)
            except ValueError as error:  # json.JSONDecodeError is a ValueError
                return self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            self._json(HTTPStatus.OK, {"annotations": app.store.save(answer)})

    return Handler


def make_server(app: App, port: int = 8766) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(app))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    if not ITEMS_PATH.exists():
        raise SystemExit("Run `python -m inci_lens.annotation.lines_prepare` first.")
    app = App(
        items=json.loads(ITEMS_PATH.read_text(encoding="utf-8")),
        store=AnnotationStore(ANNOTATIONS_PATH),
        crop_dir=LINES_DIR / "crops",
        page=PAGE_PATH.read_text(encoding="utf-8"),
    )
    server = make_server(app, args.port)
    print(f"Line transcription: http://localhost:{args.port}   (stop with Ctrl+C)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. Your transcriptions are saved.")


if __name__ == "__main__":
    main()
