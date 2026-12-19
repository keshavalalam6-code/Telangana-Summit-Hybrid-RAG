"""Shortcut: ``python query.py "your question"``."""

import sys

from main import main

if __name__ == "__main__":
    sys.exit(main(["ask", *sys.argv[1:]]))
