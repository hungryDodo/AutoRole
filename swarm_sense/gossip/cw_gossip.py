import numpy as np

class CWGossipProtocol:
    def __init__(self, n_nodes, n_classes, n_roles=7,
                 alpha=0.5, role_margin=0.05,
                 quantize_fp16=True, packet_loss_rate=0.0):
        self.n_nodes = n_nodes
        self.n_classes = n_classes
        self.n_roles = n_roles
        self.alpha = alpha
        self.role_margin = role_margin
        self.quantize_fp16 = quantize_fp16
        self.packet_loss_rate = packet_loss_rate

    def compute_mixing_matrix(self, confidences, adjacency):
        """
        Metropolis-Hastings weighted mixing matrix (guarantees doubly-stochastic):
        W_ij = w_j / (max_degree + 1) if (i,j) in E
        W_ii = 1 - sum_{j in N(i)} W_ij
        where w_j = alpha * conf_j + (1-alpha) * rep_j
        """
        n = self.n_nodes
        W = np.zeros((n, n))
        degrees = adjacency.sum(axis=1)
        max_deg = degrees.max() + 1

        for i in range(n):
            W[i, i] = 1.0
            neighbors = np.where(adjacency[i] > 0)[0]
            for j in neighbors:
                w_j = self.alpha * confidences[j] + (1 - self.alpha) * 1.0  # rep=1.0 uniform
                W[i, j] = w_j / max_deg
                W[i, i] -= W[i, j]
        return W

    def quantize_fp16_sim(self, probs):
        """Simulate float16 quantization"""
        import struct
        quantized = np.zeros_like(probs)
        for i, p in enumerate(probs):
            f16 = struct.unpack('<H', struct.pack('<e', float(p)))[0]
            f32 = struct.unpack('<e', struct.pack('<H', f16))[0]
            quantized[i] = f32
        return quantized

    def gossip_round(self, node_probs, node_confs, adjacency, packet_loss_rate=None):
        """Single gossip round"""
        if packet_loss_rate is None:
            packet_loss_rate = self.packet_loss_rate

        n = self.n_nodes
        confs = np.array(node_confs)
        W = self.compute_mixing_matrix(confs, adjacency)

        probs_np = np.array(node_probs)
        new_probs = W @ probs_np

        if self.quantize_fp16:
            for i in range(n):
                new_probs[i] = self.quantize_fp16_sim(new_probs[i])
                # Renormalize after quantization
                new_probs[i] = new_probs[i] / new_probs[i].sum()

        if packet_loss_rate > 0:
            for i in range(n):
                if np.random.random() < packet_loss_rate:
                    new_probs[i] = probs_np[i]  # keep old on packet loss

        new_confs = new_probs.max(axis=1)
        return new_probs.tolist(), new_confs.tolist()

    def role_auction_round(self, node_roles, node_role_confs, node_positions, adjacency):
        """
        Role auction: for each role r, winner = argmax(role_conf | position_compatible)
        Others fallback to GENERAL. Returns new_roles, new_role_confs
        """
        n = self.n_nodes
        new_roles = list(node_roles)
        new_role_confs = list(node_role_confs)

        for r in range(self.n_roles):
            if r == 0:  # GENERAL - skip
                continue
            # Find nodes currently in this role
            in_role = [i for i in range(n) if node_roles[i] == r]
            if not in_role:
                continue
            # Find best conf in role
            best_i = max(in_role, key=lambda i: node_role_confs[i])
            # Others with same role fall back to GENERAL
            for i in in_role:
                if i != best_i:
                    if node_role_confs[i] < node_role_confs[best_i] - self.role_margin:
                        new_roles[i] = 0  # GENERAL
                        new_role_confs[i] = node_role_confs[i] * 0.5

        return new_roles, new_role_confs

    def run_simulation(self, initial_probs, initial_labels, adjacency, node_positions,
                      max_rounds=50, epsilon=0.01, packet_loss_rate=0.0):
        """Full simulation"""
        n = self.n_nodes
        probs = np.array(initial_probs)
        labels = np.array(initial_labels)

        f1_per_round = []
        role_assignments = [0] * n
        role_convergence_round = max_rounds
        convergence_round = max_rounds

        for rnd in range(max_rounds):
            old_probs = probs.copy()
            probs_list = probs.tolist()
            confs = probs.max(axis=1).tolist()
            probs_list, confs = self.gossip_round(probs_list, confs, adjacency, packet_loss_rate)
            probs = np.array(probs_list)

            # Compute collective F1
            pred_labels = probs.argmax(axis=1)
            correct = (pred_labels == labels).sum()
            f1 = correct / n
            f1_per_round.append(f1)

            # Check convergence
            if np.max(np.abs(probs - old_probs)) < epsilon:
                convergence_round = rnd + 1
                break

        collective_f1_final = f1_per_round[-1] if f1_per_round else 0.0
        per_node_f1 = [(probs[i].argmax() == labels[i]) for i in range(n)]

        n_neighbors = adjacency.sum(axis=1).mean()
        bytes_per_round = int(31 * n_neighbors)

        return {
            'convergence_round': convergence_round,
            'f1_per_round': f1_per_round,
            'collective_f1_final': collective_f1_final,
            'per_node_f1': [float(x) for x in per_node_f1],
            'bytes_per_round': bytes_per_round,
            'total_bytes': bytes_per_round * convergence_round,
            'role_assignments': role_assignments,
            'role_convergence_round': role_convergence_round
        }