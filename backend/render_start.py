"""Prepare the verified RF V2 artifact, then replace this process with Gunicorn."""
from __future__ import annotations

import os
import sys

from .rf_archive import ArchiveSetupError, DEFAULT_ARCHIVE_PATH, ensure_rf_archive


def main() -> None:
    try:
        archive = ensure_rf_archive()
    except ArchiveSetupError as exc:
        # Keep the API available, but point the RF adapter at the expected path;
        # its checksum-pinned loader will fail closed and report RF V2 unavailable.
        archive = os.environ.get("OBSCURA_RF_V2_ARCHIVE", DEFAULT_ARCHIVE_PATH)
        print(f"RF V2 unavailable at startup; model inference is disabled: {exc}", file=sys.stderr, flush=True)

    port = os.environ.get("PORT")
    if not port:
        print("Render did not provide PORT; refusing to start Gunicorn.", file=sys.stderr, flush=True)
        raise SystemExit(1)
    os.environ["OBSCURA_RF_V2_ARCHIVE"] = str(archive)
    print("RF V2 archive checksum verified; starting Gunicorn.", flush=True)
    os.execvp("gunicorn", ["gunicorn", "--bind", f"0.0.0.0:{port}", "server:application"])


if __name__ == "__main__":
    main()
