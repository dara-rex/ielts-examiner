"""Entrypoint for running the NaijaBand IELTS Examiner web app and API."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for extra in (ROOT / "vendor", ROOT / "src"):
    if extra.exists() and str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import uvicorn  # noqa: E402


def main() -> None:
    port = int(os.environ.get("PORT", "8080"))
    host = "0.0.0.0" if os.environ.get("K_SERVICE") else "127.0.0.1"
    if not os.environ.get("K_SERVICE"):
        print(f"NaijaBand listening on http://localhost:{port}")
    uvicorn.run("ielts_examiner.api:app", host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
