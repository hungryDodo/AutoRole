"""Role assignment simulation for Phase 4.9.

Simulates 3-node PAMAP2 role assignment with:
- 3 nodes: wrist_sensor, chest_sensor, ankle_sensor
- Each node has sensor_position (wrist/chest/ankle)
- Each node gets synthetic confidence values
- Role assignment follows policy from phase4_9_role_differentiation_plan.md
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional
import numpy as np

# Factor weights from plan
FACTOR_WEIGHTS = {
    'local_confidence': 0.35,
    'neighbor_confidence': 0.20,
    'sensor_position': 0.25,
    'resource_state': 0.15,
    'energy_state': 0.05,
    'comm_quality': 0.00,
}

# Thresholds
CONFIDENCE_HIGH = 0.80
CONFIDENCE_LOW = 0.50
ENERGY_THRESHOLD = 0.20
RESOURCE_THRESHOLD = 0.30


class PerceptionRole(Enum):
    GENERAL = "general"
    WRIST = "wrist"
    CHEST = "chest"
    ANKLE = "ankle"
    FAULT_BEARING = "fault_bearing"
    FAULT_ANOMALY = "fault_anomaly"


class ComputationRole(Enum):
    SENSE = "sense"
    RELAY = "relay"
    JUDGE = "judge"
    LEARNER = "learner"
    IDLE = "idle"


@dataclass
class NodeState:
    node_id: str
    sensor_position: str  # wrist, chest, ankle
    local_confidence: float
    neighbor_confidence: Optional[float] = None
    energy_state: float = 1.0  # 0-1
    resource_state: float = 1.0  # 0-1
    comm_quality: float = 1.0  # 0-1
    perception_role: PerceptionRole = PerceptionRole.GENERAL
    computation_role: ComputationRole = ComputationRole.JUDGE


def assign_perception_role(node: NodeState) -> PerceptionRole:
    """Assign perception role based on sensor position."""
    position_map = {
        'wrist': PerceptionRole.WRIST,
        'chest': PerceptionRole.CHEST,
        'ankle': PerceptionRole.ANKLE,
    }
    return position_map.get(node.sensor_position, PerceptionRole.GENERAL)


def assign_computation_role(node: NodeState) -> ComputationRole:
    """Assign computation role based on policy factors."""
    # Rule 1: energy low → IDLE
    if node.energy_state < ENERGY_THRESHOLD:
        return ComputationRole.IDLE

    # Rule 2: resource low → RELAY
    if node.resource_state < RESOURCE_THRESHOLD:
        return ComputationRole.RELAY

    # Rule 3: local confidence high → JUDGE
    if node.local_confidence > CONFIDENCE_HIGH:
        return ComputationRole.JUDGE

    # Rule 4: local confidence low + neighbor available → RELAY
    if node.local_confidence < CONFIDENCE_LOW and node.neighbor_confidence is not None:
        if node.neighbor_confidence > node.local_confidence:
            return ComputationRole.RELAY

    # Default: JUDGE
    return ComputationRole.JUDGE


def compute_role_score(node: NodeState) -> float:
    """Compute weighted role assignment score (for logging/debug)."""
    score = 0.0
    score += FACTOR_WEIGHTS['local_confidence'] * node.local_confidence
    if node.neighbor_confidence is not None:
        score += FATOR_WEIGHTS['neighbor_confidence'] * node.neighbor_confidence
    score += FATOR_WEIGHTS['resource_state'] * node.resource_state
    score += FATOR_WEIGHTS['energy_state'] * node.energy_state
    return score


def simulate_round(nodes: list[NodeState], round_num: int) -> list[NodeState]:
    """Simulate one round of role assignment."""
    # Update neighbor confidence (in simulation, cross-pollinate)
    for i, node in enumerate(nodes):
        other_nodes = [n for j, n in enumerate(nodes) if j != i]
        if other_nodes:
            # For simulation: copy the highest neighbor confidence
            node.neighbor_confidence = max(n.local_confidence for n in other_nodes)

        # Compute new roles
        node.perception_role = assign_perception_role(node)
        node.computation_role = assign_computation_role(node)

    return nodes


def generate_synthetic_nodes(seed: int = 42) -> list[NodeState]:
    """Generate 3 synthetic PAMAP2 nodes (wrist, chest, ankle)."""
    rng = np.random.default_rng(seed)

    positions = ['wrist', 'chest', 'ankle']
    nodes = []

    for i, pos in enumerate(positions):
        node = NodeState(
            node_id=f"node_{i+1}_{pos}",
            sensor_position=pos,
            local_confidence=rng.uniform(0.4, 0.95),
            energy_state=rng.uniform(0.5, 1.0),
            resource_state=rng.uniform(0.5, 1.0),
        )
        nodes.append(node)

    return nodes


def run_simulation(num_rounds: int = 5, seed: int = 42) -> list[list[NodeState]]:
    """Run the role assignment simulation for multiple rounds."""
    nodes = generate_synthetic_nodes(seed)
    history = [nodes.copy()]

    print("=" * 80)
    print("Phase 4.9: 3-Node PAMAP2 Role Assignment Simulation")
    print("=" * 80)
    print(f"Nodes: wrist, chest, ankle | Rounds: {num_rounds}")
    print("-" * 80)

    for r in range(num_rounds):
        print(f"\nRound {r+1}:")
        print(f"  {'Node':<20} {'Position':<8} {'Conf':<6} {'NbrConf':<8} "
              f"{'Energy':<7} {'Resource':<9} {'PercRole':<12} {'CompRole'}")
        print(f"  {'-'*20} {'-'*8} {'-'*6} {'-'*8} {'-'*7} {'-'*9} {'-'*12} {'-'*10}")

        nodes = simulate_round(nodes, r)

        for node in nodes:
            print(f"  {node.node_id:<20} {node.sensor_position:<8} "
                  f"{node.local_confidence:.2f}   {node.neighbor_confidence:.2f}   "
                  f"{node.energy_state:.2f}    {node.resource_state:.2f}     "
                  f"{node.perception_role.value:<12} {node.computation_role.value}")

        history.append(nodes.copy())

        # Add some variance for next round
        for node in nodes:
            node.local_confidence = min(0.99, node.local_confidence + np.random.default_rng(seed + r + 1).uniform(-0.1, 0.15))
            node.energy_state = max(0.1, node.energy_state - 0.02)
            node.resource_state = max(0.1, node.resource_state - 0.01)

    print("\n" + "=" * 80)
    print("Simulation complete")
    print("=" * 80)

    return history


def main():
    history = run_simulation(num_rounds=5, seed=42)

    # Write CSV summary
    csv_lines = [
        "round,node_id,sensor_position,local_confidence,neighbor_confidence,energy_state,resource_state,perception_role,computation_role",
    ]

    for round_num, nodes in enumerate(history):
        for node in nodes:
            csv_lines.append(
                f"{round_num},"
                f"{node.node_id},"
                f"{node.sensor_position},"
                f"{node.local_confidence:.3f},"
                f"{node.neighbor_confidence:.3f},"
                f"{node.energy_state:.3f},"
                f"{node.resource_state:.3f},"
                f"{node.perception_role.value},"
                f"{node.computation_role.value}"
            )

    csv_output = "\n".join(csv_lines)
    print("\n" + csv_lines[0])
    for line in csv_lines[1:11]:  # Print first 10 data rows
        print(line)
    print(f"... ({len(csv_lines)-1} total data rows)")

    return csv_output


if __name__ == "__main__":
    csv_out = main()
    # Write to file
    out_path = "/home/appuser/AutoRole/docs/planning/phase4_9_role_simulation.csv"
    with open(out_path, "w") as f:
        f.write(csv_out)
    print(f"\nCSV saved to: {out_path}")