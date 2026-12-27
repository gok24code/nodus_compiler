from __future__ import annotations

import argparse
import json
import platform
import random
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from studio.c99_bridge import NodusC99Engine


STUDIO_DIR = Path(__file__).resolve().parent
REPO_ROOT = STUDIO_DIR.parent
INDEX_HTML_PATH = STUDIO_DIR / "index.html"


class NodusStudioState:
    def __init__(self, search_dirs: list[Path], engine: NodusC99Engine | None = None):
        self.engine = engine or NodusC99Engine()
        self.search_dirs: list[Path] = [Path(d).resolve() for d in search_dirs]
        self.lock = threading.Lock()

    def list_models(self) -> list[dict[str, Any]]:
        with self.lock:
            return self.engine.scan_models(self.search_dirs)

    def add_search_dir(self, path_str: str) -> list[dict[str, Any]]:
        p = Path(path_str).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Klasör veya dosya bulunamadı: {p}")
        with self.lock:
            if p not in self.search_dirs:
                self.search_dirs.append(p)
            return self.engine.scan_models(self.search_dirs)


def make_handler(state: NodusStudioState):
    class NodusStudioHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(body.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                html = INDEX_HTML_PATH.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if self.path == "/api/models":
                models = state.list_models()
                self._send_json(
                    {
                        "platform": f"{platform.system()} {platform.machine()}",
                        "c99_lib": str(state.engine.lib_path),
                        "search_dirs": [str(d) for d in state.search_dirs],
                        "models": models,
                    }
                )
                return

            self._send_json({"error": "Bulunamadı"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            try:
                data = self._read_json()
                if self.path == "/api/scan":
                    path_str = str(data.get("path", "")).strip()
                    models = state.add_search_dir(path_str) if path_str else state.list_models()
                    self._send_json({"models": models, "search_dirs": [str(d) for d in state.search_dirs]})
                    return

                if self.path == "/api/run/llm":
                    model_path = str(data["path"])
                    result = state.engine.run_llm(
                        model_path=model_path,
                        prompt=str(data.get("prompt", "")),
                        token_ids=data.get("token_ids"),
                        max_new_tokens=int(data.get("max_new_tokens", 12)),
                        ffn_active_ratio=float(data.get("ffn_active_ratio", 0.35)),
                        ffn_min_active=int(data.get("ffn_min_active", 16)),
                        early_exit_delta_tol=float(data.get("early_exit_delta_tol", 0.0)),
                    )
                    self._send_json(result)
                    return

                if self.path == "/api/run/mlp":
                    model_path = str(data["path"])
                    vals = data.get("input")
                    if not vals:
                        meta = state.engine.inspect_model(model_path)
                        rng = random.Random(int(data.get("seed", 42)))
                        vals = [round(rng.uniform(-1.0, 1.0), 4) for _ in range(int(meta["first_in_features"]))]
                    result = state.engine.run_mlp(model_path, [float(x) for x in vals])
                    result["input_used"] = vals
                    self._send_json(result)
                    return

                self._send_json({"error": "Bilinmeyen uç nokta"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    return NodusStudioHandler


def create_server(
    search_dirs: list[Path],
    host: str = "127.0.0.1",
    port: int = 8765,
    engine: NodusC99Engine | None = None,
) -> tuple[ThreadingHTTPServer, NodusStudioState]:
    state = NodusStudioState(search_dirs=search_dirs, engine=engine)
    server = ThreadingHTTPServer((host, port), make_handler(state))
    return server, state


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Nodus Studio: Çapraz Platform C99 Model Test Arayüzü")
    parser.add_argument(
        "--models-dir",
        action="append",
        default=None,
        help="Taranacak .nodus klasörü (birden fazla kez verilebilir)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Sunucu adresi")
    parser.add_argument("--port", type=int, default=8765, help="Sunucu portu")
    parser.add_argument("--no-browser", action="store_true", help="Tarayıcıyı otomatik açma")
    args = parser.parse_args(argv)

    dirs = [Path(d) for d in args.models_dir] if args.models_dir else [REPO_ROOT / "build", REPO_ROOT / "models", REPO_ROOT]
    server, state = create_server(dirs, host=args.host, port=args.port)
    actual_port = server.server_address[1]
    url = f"http://{args.host}:{actual_port}"
    print(f"Nodus Studio başlatıldı -> {url}")
    print(f"  C99 Motoru : {state.engine.lib_path}")
    print(f"  Modeller   : {len(state.list_models())} adet .nodus bulundu")

    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nNodus Studio kapatıldı.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
