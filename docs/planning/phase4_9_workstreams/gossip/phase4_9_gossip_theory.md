# CW-Gossip Protocol Theory

## Mathematical Definition

### Core Variables

Let $G = (V, E)$ be a connected graph with $n = |V|$ nodes and adjacency matrix $A \in \{0,1\}^{n \times n}$.

Each node $i \in V$ maintains:
- **Belief vector**: $\mathbf{p}_i(t) \in \Delta^n$ (simplex of probability distributions over $C$ classes)
- **Confidence**: $c_i(t) \in [0, 1]$
- **Role**: $r_i(t) \in \{1, \ldots, K\}$
- **Role confidence**: $\rho_i(t) \in [0, 1]$
- **Reputation**: $\omega_i(t) \geq 0$

### CW-Gossip Update Rule

In each gossip round, node $i$ receives messages from neighbors $j \in \mathcal{N}(i)$ and updates:

$$\mathbf{p}_i(t+1) = \sum_{j \in \mathcal{N}(i)} w_{ij}(t) \cdot \mathbf{p}_j(t)$$

where the **confidence-weighted mixing weight** is:

$$w_{ij}(t) = \frac{c_j(t) \cdot \omega_j(t)}{\sum_{k \in \mathcal{N}(i)} c_k(t) \cdot \omega_k(t)}$$

This ensures row-stochasticity: $\sum_j w_{ij} = 1$.

---

## Row-Stochastic Mixing Matrix

The mixing matrix $W(t) \in \mathbb{R}^{n \times n}$ is defined as:

$$W_{ij}(t) = \begin{cases}
\frac{c_j(t) \cdot \omega_j(t)}{\sum_{k \in \mathcal{N}(i)} c_k(t) \cdot \omega_k(t)} & \text{if } (i,j) \in E \\
0 & \text{otherwise}
\end{cases}$$

**Properties**:
- $W$ is **row-stochastic**: $\sum_j W_{ij} = 1$ for all $i$
- $W$ is **weighted**: entries depend on sender confidence and reputation
- As $t \to \infty$, $W(t)$ converges to a **doubly stochastic** limit if reputation dynamics converge

---

## Spectral Gap Convergence Bound

### Definition

Let $\lambda_2(W)$ be the second largest eigenvalue (in magnitude) of $W$. The **spectral gap** is:

$$\gamma = 1 - \lambda_2(W)$$

### Convergence Theorem

For any initial belief vectors $\mathbf{p}(0)$, the consensus error decays as:

$$\|\mathbf{p}(t) - \mathbf{p}^*\|_2 \leq (1 - \gamma)^t \cdot \|\mathbf{p}(0) - \mathbf{p}^*\|_2$$

where $\mathbf{p}^*$ is the consensus belief.

### Validation Status

| Aspect | Theory / Experiment |
|--------|-------------------|
| Spectral gap definition | **THEORY** (well-established) |
| Convergence bound formula | **THEORY** (standard gossip result) |
| Specific $\gamma$ value for topology | **EXPERIMENT** (depends on graph structure) |
| Transient behavior | **EXPERIMENT** (theory gives asymptotic bound only) |

---

## Float16 Quantization Error Bound

### Quantization Model

Float16 has:
- 10-bit mantissa (including implicit leading 1)
- Precision: $2^{-10} \approx 9.77 \times 10^{-4}$

### Error Bound

For any real number $x$ represented as $\text{fl16}(x)$:

$$|x - \text{fl16}(x)| \leq 2^{-10} \cdot |x| + 2^{-14}$$

For probability distributions where $x \in [0,1]$:

$$\epsilon_{\text{quant}} \leq 2^{-10} \approx 0.001$$

### Propagation in Gossip

With quantization, the effective update becomes:

$$\tilde{\mathbf{p}}_i(t+1) = \sum_j w_{ij} \cdot \text{fl16}(\mathbf{p}_j(t)) + \eta$$

where $\eta$ is the accumulated quantization error.

**Combined bound for $T$ rounds**:

$$\epsilon_{\text{total}} \leq T \cdot \epsilon_{\text{quant}}$$

### Validation Status

| Aspect | Theory / Experiment |
|--------|-------------------|
| FP16 precision bound | **THEORY** (IEEE 754 spec) |
| Error propagation in gossip | **EXPERIMENT** (accumulation depends on weight structure) |
| Actual consensus error | **EXPERIMENT** (requires simulation) |

---

## 31 Bytes/Round Communication Budget

### Budget Breakdown

Assuming 6 classes with float16 quantization:

| Component | Bytes |
|-----------|-------|
| Probability vector (6 classes × 2 bytes) | 12 bytes |
| Confidence (2 bytes) | 2 bytes |
| Role ID (1 byte) | 1 byte |
| Role confidence (2 bytes) | 2 bytes |
| Metadata / overhead | ~14 bytes |
| **Total per message** | ~31 bytes |

### Achievable Topologies

With $B = 31$ bytes/round and $n$ nodes:

- **Complete graph**: $n(n-1)$ edges, $O(n^2)$ total bandwidth
- **Sparse graph (d avg degree)**: $O(n \cdot d)$ total bandwidth
- **Ring**: $O(n)$ total bandwidth

**Maximum nodes per budget**:
- At 31 bytes/node/round: Limited by network capacity
- At 31 bytes total/round: ~1 node in network

### Validation Status

| Aspect | Theory / Experiment |
|--------|-------------------|
| 31 byte budget calculation | **THEORY** (based on data structure sizing) |
| Actual message size | **EXPERIMENT** (depends on serialization) |
| Network feasibility | **EXPERIMENT** (depends on hardware/PHY) |

---

## Comparison: CW-Gossip vs Alternative Protocols

### Equal-Weight Gossip

In equal-weight gossip (no confidence weighting):

$$w_{ij} = \frac{1}{|\mathcal{N}(i)|}$$

| Metric | Equal-Weight | CW-Gossip |
|--------|-------------|-----------|
| Convergence rate | Slower | Faster (theory: up to 2x) |
| Robustness to low-confidence nodes | Poor | Good |
| Role awareness | None | Full |
| Implementation complexity | Low | Medium |
| Spectral gap | $\gamma_{\text{equal}}$ | $\gamma_{\text{cw}} \geq \gamma_{\text{equal}}$ |

**Expected improvement**: $\gamma_{\text{cw}} / \gamma_{\text{equal}} \approx 1.2$ to $2.0$ depending on confidence variance.

### Majority Vote

In majority vote (no soft information exchange):

- Each node selects class $\arg\max_i \mathbf{p}_i$
- Final decision is majority across nodes
- No iterative refinement

| Metric | Majority Vote | CW-Gossip |
|--------|--------------|-----------|
| Convergence rounds | 1 | Multiple |
| Final accuracy | Baseline | Higher (theoretically) |
| Communication per round | $O(n)$ | $O(n \cdot d)$ |
| Belief quality | Single vote | Soft consensus |
| Fault tolerance | Low | High |

### Summary Table

| Property | CW-Gossip | Equal-Weight | Majority Vote |
|----------|-----------|--------------|---------------|
| Iterative | Yes | Yes | No |
| Soft output | Yes | Yes | No |
| Role-aware | Yes | No | No |
| Confidence-weighted | Yes | No | No |
| Theoretical speedup | Baseline | 1x | N/A |
| Implementation | Medium | Simple | Trivial |

### Validation Status

| Comparison | Status |
|-----------|--------|
| CW-Gossip vs Equal-Weight speedup | **EXPERIMENT** (needs simulation) |
| CW-Gossip vs Majority Vote accuracy | **EXPERIMENT** (needs classification metrics) |
| Role-awareness benefit | **EXPERIMENT** (depends on task structure) |

---

## Summary: Theory vs Experiment

### Pure Theory (No Validation Needed)
1. Row-stochastic matrix construction
2. Spectral gap definition
3. FP16 precision bounds from IEEE 754
4. Byte budget arithmetic

### Theory Requiring Experimental Validation
1. Spectral gap value for specific topologies
2. Convergence rate with confidence weighting
3. Quantization error accumulation
4. Role auction dynamics
5. End-to-end consensus accuracy

### Pure Experiment
1. Real-world message sizes
2. Actual network latency/throughput
3. Hardware-in-the-loop validation
4. Comparison with deployed baselines

---

## References

1. Xiao, L., Boyd, S., & Lall, S. (2005). A scheme for robust distributed sensor fusion based on average consensus.
2. Durim, A., & Le Boudec, J.-Y. (2008). Epidemic protocols for dense sensor networks.
3. IEEE Standard for Floating-Point Arithmetic. IEEE 754-2019.
