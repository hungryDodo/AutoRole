#!/usr/bin/env python3
"""Print the read-only N1 anchor provenance readiness report; create nothing."""

from __future__ import annotations

import json

from autorole.data.n1_anchor_provenance import build_n1_anchor_provenance_report


def main() -> int:
    print(json.dumps(build_n1_anchor_provenance_report(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
