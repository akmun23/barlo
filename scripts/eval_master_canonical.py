#!/usr/bin/env python3
"""Evaluate a Barlo policy on literal or canonical seed panels.

Thin wrapper around ``barlo.eval`` kept for backwards compatibility with
scripts and documented commands. See ``barlo eval --help``.
"""

from barlo.eval import main

if __name__ == "__main__":
    main()
