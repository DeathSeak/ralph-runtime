"""Module entrypoint: `python -m ralph_gpu bench | run | serve`."""

from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
