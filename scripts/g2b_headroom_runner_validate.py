#!/usr/bin/env python3
"""Print the source-closed, non-executable G2b headroom runner plan."""

from __future__ import annotations

import json
import sys

from autorole.experiment.g2b_headroom_lifecycle import build_headroom_dry_plan


def main() -> int:
    if len(sys.argv) != 1:
        raise SystemExit("this validator accepts no execution or output arguments")
    print(json.dumps(build_headroom_dry_plan(), sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
