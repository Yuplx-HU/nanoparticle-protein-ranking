"""Tiny HTTP server + standalone skill server lifecycle.

Provides:
    run_http(handler, port)    — blocking HTTP server (stdlib only)
    SkillServer                — class-based standalone server (MCP or HTTP mode)

Usage in a standalone server.py:

    from utils.http_server import SkillServer
    from tools import build, register, http_routes

    if __name__ == "__main__":
        SkillServer(build, register, http_routes,
                    mcp_name="my-skill", default_port=8761).run()
"""

from __future__ import annotations

import sys
import json
import shutil
import urllib.parse
from typing import Callable
from http.server import HTTPServer, BaseHTTPRequestHandler


HandlerFn = Callable[[str, dict, dict], object]


# ═══════════════════════════════════════════════════════
#  HTTP argument helpers
# ═══════════════════════════════════════════════════════

def parse_http_port(default: str = "8761") -> tuple[bool, int]:
    """Check sys.argv for --http and --port=N.

    Returns:
        (is_http_mode, port_number)
    """
    is_http = "--http" in sys.argv
    port_matches = [a for a in sys.argv if a.startswith("--port=")]
    port = int(port_matches[0].split("=", 1)[1]) if port_matches else int(default)
    return is_http, port


def _make_routes_dispatch(routes: dict[str, Callable]) -> HandlerFn:
    """Wrap a routes dict into a standard (path, params, body) dispatch."""
    def dispatch(path, params, body):
        handler = routes.get(path)
        if handler is None:
            return {"error": f"Unknown endpoint: {path}", "available": sorted(routes.keys())}
        return handler(params, body)
    return dispatch


# ═══════════════════════════════════════════════════════
#  HTTP server (thin wrapper around stdlib)
# ═══════════════════════════════════════════════════════

class _ToolHandler(BaseHTTPRequestHandler):
    """Minimal HTTP handler — routes every request to a single callable."""

    fn: HandlerFn | None = None  # set at run_http time
    _cors_origin: str = "*"

    def do_GET(self):
        self._respond(b"")

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b""
        self._respond(raw)

    def do_OPTIONS(self):
        self.send_response(204)
        self._send_cors()
        self.end_headers()

    def _respond(self, raw_body: bytes):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        params = {k: v[0] for k, v in urllib.parse.parse_qs(parsed.query).items()}

        body: dict = {}
        if raw_body:
            ctype = self.headers.get("Content-Type", "")
            try:
                body = json.loads(raw_body)
            except json.JSONDecodeError:
                if "application/x-www-form-urlencoded" in ctype:
                    # Accept form-encoded POST bodies (e.g. web_fetch / agents
                    # that POST form data) instead of silently dropping them.
                    body = {
                        k: (v[0] if len(v) == 1 else v)
                        for k, v in urllib.parse.parse_qs(
                            raw_body.decode("utf-8", errors="replace")
                        ).items()
                    }
                else:
                    body = {"_raw": raw_body.decode("utf-8", errors="replace")}

        try:
            result = _ToolHandler.fn(path, params, body)
            self._json(200, result)
        except Exception as exc:
            self._json(500, {"error": str(exc), "type": type(exc).__name__})

    def _json(self, status: int, data: object):
        payload = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self._send_cors()
        self.end_headers()
        self.wfile.write(payload)

    def _send_cors(self):
        self.send_header("Access-Control-Allow-Origin", self._cors_origin)
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def log_message(self, format, *args):
        """Quiet logging — only show status and path."""
        print(f"  [{self.command}] {self.path} → {args[1]}")


def run_http(
    handler: HandlerFn,
    port: int = 8761,
    cors_origin: str = "*",
) -> None:
    """Start a blocking HTTP server on localhost.

    Args:
        handler: fn(path, params, body) -> dict/list/str
        port: TCP port (default 8761)
        cors_origin: CORS Allow-Origin header value
    """
    _ToolHandler.fn = handler
    _ToolHandler._cors_origin = cors_origin

    server = HTTPServer(("127.0.0.1", port), _ToolHandler)
    term_cols = shutil.get_terminal_size().columns
    print("=" * min(term_cols, 70))
    print(f"  HTTP bridge running at  http://127.0.0.1:{port}")
    print("     Agent can call via  web_fetch(url)  or  curl")
    print("=" * min(term_cols, 70))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.shutdown()


# ═══════════════════════════════════════════════════════
#  SkillServer — standalone server lifecycle
# ═══════════════════════════════════════════════════════

class SkillServer:
    """Runs a single skill as MCP or HTTP server.

    Replaces the ``if __name__ == "__main__":`` boilerplate in every
    ``servers/*/server.py``.  Call ``build()`` **before** constructing this.

    MCP mode (default):
        server = SkillServer(register, http_routes, "my-skill")
        server.run()

    HTTP mode:
        python server.py --http --port=8761
    """

    def __init__(
        self,
        register_fn: Callable,
        routes_fn: Callable,
        mcp_name: str,
        default_port: int = 8761,
    ):
        self._register_fn = register_fn
        self._routes_fn = routes_fn
        self._mcp_name = mcp_name
        self._default_port = default_port

    def run(self) -> None:
        """Detect MCP/HTTP mode from sys.argv and start the server."""
        is_http, port = parse_http_port(str(self._default_port))

        if is_http:
            self._run_http(port)
        else:
            self._run_mcp()

    def _run_http(self, port: int) -> None:
        routes = self._routes_fn()
        loaded_names = [r.split("/")[0] for r in sorted(routes.keys())]
        print(f"  HTTP routes: {loaded_names}")
        dispatch = _make_routes_dispatch(routes)
        run_http(dispatch, port=port)

    def _run_mcp(self) -> None:
        from mcp.server.fastmcp import FastMCP
        mcp = FastMCP(self._mcp_name)
        self._register_fn(mcp)
        mcp.run()
