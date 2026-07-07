from __future__ import annotations

import numpy as np

from .roles import role_name


def render_ascii_grid(positions: np.ndarray, roles: np.ndarray, beliefs=None) -> str:
    rows = []
    for i, pos in enumerate(positions):
        belief = "" if beliefs is None else f" b={float(beliefs[i]):.2f}"
        rows.append(f"node={i:02d} pos=({pos[0]:.2f},{pos[1]:.2f}) role={role_name(int(roles[i])):<8}{belief}")
    return "\n".join(rows)


def rich_status_table(step: int, positions: np.ndarray, roles: np.ndarray, beliefs=None):
    from rich.table import Table
    table = Table(title=f"AutoRole-Tiny swarm status | step {step}")
    table.add_column("node", justify="right")
    table.add_column("x")
    table.add_column("y")
    table.add_column("role")
    table.add_column("belief")
    for i, pos in enumerate(positions):
        b = "-" if beliefs is None else f"{float(beliefs[i]):.3f}"
        table.add_row(str(i), f"{pos[0]:.2f}", f"{pos[1]:.2f}", role_name(int(roles[i])), b)
    return table
