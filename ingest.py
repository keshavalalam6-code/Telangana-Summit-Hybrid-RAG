"""Shortcut: ``python ingest.py`` builds the index."""

import sys

from main import main

if __name__ == "__main__":
    sys.exit(main(["ingest"]))
