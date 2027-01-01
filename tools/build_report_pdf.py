"""Render docs/REPORT.md to docs/REPORT.pdf with the local Microsoft Edge binary."""
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import markdown


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "REPORT.md"
OUTPUT = ROOT / "docs" / "REPORT.pdf"


def edge_executable():
    configured = os.environ.get("EDGE_PATH")
    candidates = [
        Path(configured) if configured else None,
        Path(os.environ.get("ProgramFiles(x86)", "")) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(os.environ.get("ProgramFiles", "")) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
    ]
    for candidate in candidates:
        if candidate is not None and candidate.is_file():
            return candidate
    located = shutil.which("msedge")
    if located:
        return Path(located)
    raise RuntimeError("Microsoft Edge was not found; set EDGE_PATH to msedge.exe.")


def main():
    if not SOURCE.is_file():
        raise FileNotFoundError("Report source not found: %s" % SOURCE)

    content = markdown.markdown(
        SOURCE.read_text(encoding="utf-8"),
        extensions=["tables", "fenced_code"],
    )
    document = """<!doctype html>
<html><head><meta charset="utf-8"><style>
@page { size: A4; margin: 13mm; }
body { color: #24292f; font: 9.5pt/1.3 Arial, sans-serif; }
h1 { color: #0969da; font-size: 19pt; margin: 0 0 10pt; }
h2 { color: #0969da; font-size: 13pt; margin: 14pt 0 5pt; page-break-after: avoid; }
h3 { font-size: 11pt; margin: 10pt 0 4pt; page-break-after: avoid; }
p, li { margin: 4pt 0; }
table { border-collapse: collapse; width: 100%; font-size: 8pt; }
th, td { border: 1px solid #d0d7de; padding: 4pt; vertical-align: top; }
th { background: #f6f8fa; }
tr { page-break-inside: avoid; }
blockquote { border-left: 3px solid #d0d7de; color: #57606a; margin: 6pt 0; padding: 2pt 8pt; }
a { color: #0969da; text-decoration: none; }
</style></head><body>""" + content + "</body></html>"

    edge = edge_executable()
    with tempfile.TemporaryDirectory(prefix="spend-it-right-report-") as temp:
        temporary = Path(temp)
        html_path = temporary / "report.html"
        profile_path = temporary / "edge-profile"
        profile_path.mkdir()
        html_path.write_text(document, encoding="utf-8")
        command = [
            str(edge),
            "--headless",
            "--disable-gpu",
            "--no-pdf-header-footer",
            "--user-data-dir=" + str(profile_path),
            "--print-to-pdf=" + str(OUTPUT),
            html_path.as_uri(),
        ]
        subprocess.run(command, check=True, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True, timeout=120)

    if not OUTPUT.is_file() or OUTPUT.stat().st_size == 0:
        raise RuntimeError("Edge did not produce the report PDF.")
    print("Wrote %s (%d bytes)" % (OUTPUT, OUTPUT.stat().st_size))


if __name__ == "__main__":
    main()
