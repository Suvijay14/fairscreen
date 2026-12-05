"""Vercel entrypoint.

vercel.json rewrites every URL to /api/index?__path=<original path>. Vercel hands the
function the rewritten path, so without this wrapper FastAPI would see "/api/index"
for every request and answer 404. The wrapper puts the original path back.
"""
import sys
from pathlib import Path
from urllib.parse import parse_qsl, urlencode

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fairscreen.server import app as fastapi_app  # noqa: E402


class RestoreOriginalPath:
    def __init__(self, inner):
        self.inner = inner

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            params = parse_qsl(scope.get("query_string", b"").decode(), keep_blank_values=True)
            original = next((v for k, v in params if k == "__path"), None)
            if original is not None:
                path = "/" + original.lstrip("/")
                rest = urlencode([(k, v) for k, v in params if k != "__path"])
                scope = dict(scope, path=path, raw_path=path.encode(), query_string=rest.encode())
        await self.inner(scope, receive, send)


app = RestoreOriginalPath(fastapi_app)
