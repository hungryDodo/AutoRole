from __future__ import annotations


def all_nodes_ready(stats: dict, node_count: int) -> bool:
    expected = list(range(node_count))
    return stats["step_nodes"] == expected and stats["mailbox_clear_nodes"] == expected


def neighbors_within_topology(stats: dict, topology) -> bool:
    limits = {
        node: sum(int(sender) >= 0 for sender in topology.neighbors[node])
        for node in range(topology.num_nodes)
    }
    observed = {int(node): int(count) for node, count in stats["max_neighbors"].items()}
    return set(observed) == set(limits) and all(
        observed[node] <= limits[node] for node in limits
    )


def normal_scenario_passed(stats: dict, topology) -> bool:
    return (
        all_nodes_ready(stats, topology.num_nodes)
        and neighbors_within_topology(stats, topology)
        and stats["tx_packets"] > 0
        and stats["delivered_packets"] > 0
        and stats["rx_acks"] > 0
    )


__all__ = ["all_nodes_ready", "neighbors_within_topology", "normal_scenario_passed"]
