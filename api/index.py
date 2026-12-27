"""Vercel entry point: serves the existing app as one Python function."""
import os
import sys
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import app  # noqa: E402

app.load_artifacts()


class handler(app.Handler):
    def _restore_path(self):
        p = parse_qs(urlparse(self.path).query).get("p")
        if p:
            self.path = p[0]

    def do_GET(self):
        self._restore_path()
        super().do_GET()

    def do_POST(self):
        self._restore_path()
        super().do_POST()
