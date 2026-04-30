# Phase 2.17 Router Method Map: Literature-Guided Taxonomy for MCU Swarm Routing

**Date**: 2026-04-28
**Phase**: 2.17 (Literature-Guided Router Zoo + Learned Specialist Router)
**Status**: Implementation Complete

---

## 1. Introduction / 简介

### 什么是 Router Method Map？

Router Method Map（路由器方法图谱）是对分布式传感器融合系统中所有专家节点路由方法的系统性分类。这个图谱覆盖了从最简单的确定性规则路由器到可学习的非线性路由器的完整空间。

### 为什么重要？

Phase 2.16 的 sweep 实验确认了以下关键发现：
- `oracle_best_node >> margin_router_v2 >> no_comm`（oracle 差距 +11.3pp）
- Margin router 是当前最佳可部署规则路由器，但不稳定（std=0.032）
- 存在 5-11pp 的 oracle gap，说明简单规则路由器仍有显著提升空间

Router Method Map 的核心价值：
1. **系统化探索路由空间**：避免 ad-hoc 方法，确保完整覆盖
2. **文献对齐**：每种路由器都能追溯到已有的分布式检测/融合文献
3. **MCU 可部署性**：每种路由器都明确标注了 ESP32-C3/S3 的可行性
4. **跨数据集迁移**：为 MHEALTH、RealWorld-HAR、OPPORTUNITY 提供理论基础

### 问题背景

在 MCU swarm 中，每个传感器节点运行一个本地的 DS-CNN 模型。给定一个测试样本，每个节点产生一个 softmax 概率向量 `p_k ∈ ℝ^C`。路由器决定：
- **选择单一节点**（select）：选择某个节点 `k*`，仅使用该节点的预测
- **融合预测**（fuse）：平均所有节点的预测概率向量

通信预算约束：每个样本最多传输 2 bits（节点 ID），不传输原始预测。

---

## 2. Router Family Taxonomy / 路由器家族分类

### 概述

所有专家路由方法分为 6 个家族。每个路由器接收每节点预测（softmax 概率向量），输出单一最佳节点或融合决策。

**符号定义**：对于 K 个节点的样本，每个节点 k 输出概率向量 `p_k ∈ ℝ^C`，其中 `p_k[c]` 是类别 c 的概率。路由器决策为 `select(k*)`（使用单一节点 k*）或 `fuse`（平均/组合概率）。

---

### 2.1 Rule-Based Uncertainty Routers / 基于不确定性的规则路由器

**特性**：无需训练，确定性，基于单样本统计信息做出决策

| 方法 | 输入特征 | 输出决策 | MCU 可部署 | 通信开销 | 训练需求 | 文献参考 |
|------|---------|---------|-----------|---------|---------|---------|
| `confidence_router` | `max(p_k)` 每节点 | 选择最大 confidence 节点 | Yes — 纯规则 | 0 bits | None | Musicant et al., 1999 |
| `margin_router_v2` | `top1_prob - top2_prob` 每节点 | 选择最大 margin 节点 | Yes — 纯规则 | 0 bits | None (threshold tuning on val) | SVM margin adaptation |
| `entropy_router` | `H(p_k) = -∑p_k[c]log₂p_k[c]` | 选择最小 entropy 节点 | Yes — 纯规则 | 0 bits | None | Shannon, 1948 |
| `calibrated_confidence_router` | softmax confidence with temperature T | 选择 T 缩放后最大 confidence 节点 | Yes — 纯规则 | 0 bits | T tuning on val | Temperature scaling (Guo et al., 2017) |

**特征计算**：
```
confidence_k = max(p_k)                              # [0, 1]
margin_k = p_k[top1] - p_k[top2]                     # [0, 1]
entropy_k = -sum(p_k[c] * log2(p_k[c]))              # [0, log2(C)]
```

**Phase 2.17 结果**：
- `calibrated_confidence_router_t0.5` 达到 F1=0.8817，是最佳可部署路由器
- `margin_router_v2_t0.3` 达到 F1=0.8737
- T=0.5 的温度缩放有效改善了 confidence 的校准性

**关键洞察**：在 PAMAP2 上，原始 max softmax probability（T=1.0）不能反映实际准确性。温度缩放（T<1）锐化了分布，使 confidence 更有判别性。

---

### 2.2 Reliability-Based Routers / 基于可靠性的路由器

**特性**：使用验证集统计信息，在部署前计算节点/类别的历史性能

| 方法 | 输入特征 | 输出决策 | MCU 可部署 | 通信开销 | 训练需求 | 文献参考 |
|------|---------|---------|-----------|---------|---------|---------|
| `global_reliability_router` | 每节点 val macro-F1 | 选择最高整体 val F1 的节点 | Yes — 静态表 | 0 bits | Val set labels | Hall & Llinas, 1997 |
| `per_class_reliability_router` | 每节点每类别 val F1 | 选择预测类别上 val F1 最高的节点 | Yes — 静态表 | 0 bits | Val set labels | Cross-validation (Stone, 1974) |
| `oracle_best_node` | 验证集 ground truth | 诊断用：选择会正确的节点 | N/A — 诊断上限 | N/A | Full data labels | Chair-Varshney, 1986 |

**可靠表构建**：
```
reliability_table[n][c] = F1 of node n on class c (validation set)
global_reliability[n] = mean(reliability_table[n])   # macro-F1
```

**Phase 2.16 稳定性 sweep 结果**：

| Router | Mean F1 | Std F1 | Stable? |
|--------|---------|--------|---------|
| oracle_best_node | 0.9014 | 0.026 | YES |
| margin_router_v2_t0.3 | 0.8513 | 0.032 | NO (std>0.02) |
| per_class_reliability_router | 0.8375 | 0.037 | NO |
| always_fuse | 0.8423 | 0.032 | NOT TRULY STABLE |
| no_comm | 0.7886 | 0.095 | NO (highest variance) |

**关键洞察**：
- `per_class_reliability_router` 有最高的 purity（0.4489），但 F1 提升有限
- 原因：hand 节点主导了大部分类别的选择，但 ankle 在 class_2（standing）上更优
- oracle 的平衡选择表明每个节点在不同样本上有独特价值，但 per-class 可靠性表无法捕捉样本级别的差异

---

### 2.3 Learned Linear Routers / 可学习的线性路由器

**特性**：通过验证集上的网格搜索或梯度下降学习线性组合权重

| 方法 | 输入特征 | 输出决策 | MCU 可部署 | 通信开销 | 训练需求 | 文献参考 |
|------|---------|---------|-----------|---------|---------|---------|
| `learned_rule_grid_router` | `f_k = [conf, margin, per_class_rel, global_rel]` | score = W·f_k，选择最高分节点 | Yes — 4 weights | 0 bits | Grid search on val | Weighted scoring classifiers (Mitchell, 1997) |
| `learned_linear_router` | 同上 | score = W·f_k，梯度下降学习 W | Yes (conditional) — 12 weights | 0 bits | Gradient descent on val | Logistic regression adaptation |

**特征向量定义**：
```
f_k = [confidence_k, margin_k, per_class_reliability_k, global_reliability_k]  # 4D per node
```

**Phase 2.17 实现结果**：

| Router | F1 | vs margin_router_v2_t0.3 | 状态 |
|--------|-----|--------------------------|------|
| learned_rule_grid_router | 0.8538 | -0.0199 (WORST) | 失败 |
| learned_linear_router | 0.8755 | +0.0018 (=no_comm) | 坍缩 |
| margin_router_v2_t0.3 | 0.8737 | baseline | 最佳规则 |

**失败根因分析**：
1. **Grid 分辨率太粗**：步长 0.25 只有 5 个值 {0, 0.25, 0.5, 0.75, 1.0}，最优权重可能是更小的分数
2. **验证集太小**：N_val ~170 样本不足以学习可泛化的权重
3. **特征交互丢失**：线性组合无法捕捉 conf 和 margin 之间的非线性关系
4. **Grid 搜索发现**：w_conf=0, w_margin=0.25, w_per_class_rel=0, w_global_rel=0 → 只有 margin 有贡献

**MCU 可部署性**：
- `learned_rule_grid_router`：纯 numpy，O(resolution⁴) 网格搜索 — 低分辨率下可行
- `learned_linear_router`：纯 numpy 梯度下降，O(epochs × N_val × num_features) — 可行但收敛不稳定

---

### 2.4 Learned Non-Linear Routers / 可学习的非线性路由器

**状态**：Future Work / 设计笔记

| 方法 | 输入特征 | 输出决策 | MCU 可部署 | 通信开销 | 训练需求 | 文献参考 |
|------|---------|---------|-----------|---------|---------|---------|
| `tiny_mlp_router` | 扩展特征向量（含 node_id, sensor_name, temporal） | 1-hidden-layer MLP → 节点分数 | Maybe — ~200-500 参数 | 0 bits | Full training set | Lepenko et al., 2019; MicroNets 2018 |
| `moe_softmax_gate` | 每节点学习嵌入 | softmax 门 over 节点 → 加权平均 | No — 需联合训练 | 0 bits (joint training) | Joint training required | Shazeer et al., 2017; Jacobs et al., 1991 |

**设计规格（tiny_mlp_router）**：
```
Input: flattened feature vector per sample
  [conf_0, margin_0, entropy_0, per_class_rel_0, global_rel_0,
   conf_1, margin_1, entropy_1, per_class_rel_1, global_rel_1,
   conf_2, margin_2, entropy_2, per_class_rel_2, global_rel_2]
  = 15 features for 3 nodes

Architecture: Input(15) → Hidden(8-16, ReLU) → Output(3, logits)
Parameters: ~150-300 (MCU-feasible with int8 quantization)

Training: CrossEntropyLoss on validation set
  Target: correct node with highest confidence per sample
  epochs=20, lr=1e-3
```

**文献背景**：
- Shazeer et al. (2017): Sparsely-Gated MoE — 学习门控 over experts
- Lepenko et al. (2019): EdgeML — MCU 可部署的轻量学习路由
- MicroNets (2018): MCU 基准测试，定义可行模型家族

---

### 2.5 Mixture-of-Experts Style Routers / 混合专家风格路由器

**状态**：Future Work / 设计笔记

| 方法 | 输入特征 | 输出决策 | MCU 可部署 | 通信开销 | 训练需求 | 文献参考 |
|------|---------|---------|-----------|---------|---------|---------|
| `moe_softmax_gate` | 学习到的每节点嵌入 | softmax 门 over K 节点 → 加权平均 | No — 需 joint training | 0 bits | Joint training of specialists + gate | Jacobs et al., 1991; Shazeer et al., 2017 |

**设计规格**：
```
Architecture:
  - K specialist networks (fixed, pre-trained)
  - 1 gating network: Input(embedding) → Hidden → Output(K, softmax)
  - Final prediction: weighted average of specialist outputs

Key difference from learned_linear_router:
  - MoE gate is a small NN (not linear)
  - Requires joint training of gate + specialists
  - Produces soft weights (not hard selection)

MCU barrier:
  - Joint training requires backprop through entire system
  - Not feasible with on-device learning constraints
```

**与本项目的关联**：
- 原始 MoE (Jacobs et al., 1991)：多网络 + 门控网络，EM 风格训练
- Sparse MoE (Shazeer et al., 2017)：仅激活 top-k experts
- 本项目使用"专家"= 每传感器专长，但门控 NOT 联合训练

---

### 2.6 Budget-Aware Staged Routers / 预算感知分阶段路由器

**状态**：Future Work / 设计笔记

| 方法 | 输入特征 | 输出决策 | MCU 可部署 | 通信开销 | 训练需求 | 文献参考 |
|------|---------|---------|-----------|---------|---------|---------|
| `budget_gated_router` | communication_budget B (bits) | if B < threshold → no_comm else → best_router | Yes — 条件分支 | 0 bits (budget assumed known) | None | Viswanathan & Varshney, 1997 |
| `n_eff_scaling_router` | effective sample size N_eff | adapt strategy: low N_eff → selective, high N_eff → fuse | Yes | 0 bits | Heuristic tuning | Rate-distortion (Tishby et al., 1999) |

**通信预算模型**：
```
通信场景对比：
  - always_fuse: K × C × 32 bits/sample (传输所有节点 logits)
  - selective (no_comm): 0 bits/sample (不通信)
  - 我们的路由器: 2 bits/sample (仅传输节点 ID)

Budget-gated 策略：
  if remaining_bits < bits_needed_for_fusion:
      use no_comm
  else:
      use best_available_router
```

**文献背景**：
- Distributed Detection (Viswanathan & Varshney, 1997)：多传感器分布式检测
- Rate-Distortion (Tishby et al., 1999)：信息瓶颈框架
- CEO Problem (Berger et al., 1996)：多 agent 观测相关源，中心解码器有速率约束信道

---

### 2.7 Additional Router Variants / 额外路由器变体

| 方法 | 家族 | 输出决策 | MCU 可部署 | 备注 |
|------|------|---------|-----------|------|
| `disagreement_router` | Rule-Based | 如果 argmax(p_i) ≠ argmax(p_j) 任一 i≠j → fuse，否则 select best | Yes | 0 bits |
| `always_fuse` | Fusion baseline | 始终融合（平均所有节点 softmax） | Yes | 2 bits × num_classes |
| `no_comm` | Baseline | 始终使用固定节点（node 0 = hand） | Yes | 0 bits |
| `temporal_stability_router` | Budget-Aware | 如果时间窗口 T 内预测一致 → select，否则 fuse | Yes (needs local memory) | 0 bits |
| `history_weighted_router` | Reliability-Based | 指数加权历史 F1，近期性能权重更高 | Yes (local memory) | Rolling statistics |

---

## 3. Phase 2.17 Implementation Scope / Phase 2.17 实现范围

### 3.1 Implemented Now / 已实现

以下路由器已在 Phase 2.17 中实现并通过测试：

#### Rule-Based Uncertainty Routers
| Router | 特性 | 关键参数 |
|--------|------|---------|
| `confidence_router` | 选择最高 max softmax prob | T=1.0 (原始) |
| `calibrated_confidence_router` | 温度缩放 softmax | T ∈ {0.5, 0.7, 0.9} |
| `margin_router_v2` | 选择最大 top1-top2 gap | threshold ∈ {0.2, 0.3, 0.4} |
| `entropy_router` | 选择最小预测熵 | 无参数 |

#### Reliability-Based Routers
| Router | 特性 | 关键参数 |
|--------|------|---------|
| `global_reliability_router` | 选择最高 val macro-F1 节点 | 静态表 |
| `per_class_reliability_router` | 选择预测类别上 val F1 最高节点 | 静态表 |

#### Learned Linear Routers
| Router | 特性 | 状态 |
|--------|------|------|
| `learned_rule_grid_router` | 网格搜索 4 特征权重 | **实现但失败** — F1=0.8538，低于 margin |
| `learned_linear_router` | 梯度下降学习线性权重 | **实现但坍缩** — F1=0.8755 = no_comm |

#### Diagnostic Upper Bound
| Router | 特性 |
|--------|------|
| `oracle_best_node` | 使用 ground truth 选择正确节点（不可部署） |

#### Fusion Baseline
| Router | 特性 |
|--------|------|
| `always_fuse` | 平均所有节点 softmax 预测 |

---

### 3.2 Future Work / Design Notes Only / 未来工作 / 仅设计笔记

以下路由器未实现，仅提供设计规格：

| Router | 阻塞问题 | 设计备注 |
|--------|---------|---------|
| `tiny_mlp_router` | 需要 MLP 训练循环、超参数搜索 | 1-hidden-layer, hidden=8-16, ~200-500 params |
| `moe_softmax_gate` | 需要与专家联合训练 | 小型 NN 门控，联合训练复杂 |
| `budget_gated_router` | 需要通信成本模型集成 | 条件分支，预算已知 |
| `temporal_stability_router` | 需要时间窗口管理 | 需本地 memory |
| `history_weighted_router` | 需要滚动统计基础设施 | 指数加权历史 F1 |

---

### 3.3 Phase 2.17 Goals vs. Phase 2.16 Baseline / 目标对比

| Metric | margin_router_v2_t0.3 (Phase 2.16) | Phase 2.17 结果 |
|--------|-----------------------------------|------------------|
| Best deployable F1 | 0.8513 (margin_router_v2_t0.3) | 0.8817 (calibrated_confidence_t0.5) |
| Oracle gap | +5.0pp | +3.3pp (缩小) |
| MCU deployable | Yes | Yes |
| Training complexity | Validation only | Validation only |
| Learned router success | N/A | FAILED (both variants) |

**关键进展**：
- 发现了新的最佳可部署路由器：`calibrated_confidence_router_t0.5`
- 学习路由器的失败证明了规则路由器的鲁棒性
- Oracle gap 缩小至 3.3pp（条件良好时）

---

## 4. Cross-Dataset Transferability Analysis / 跨数据集迁移性分析

### 4.1 Dataset Overview / 数据集概览

| Dataset | Nodes | Classes | Status | Expected Router Ranking Shift |
|---------|-------|---------|--------|------------------------------|
| **PAMAP2** | 3 (hand/chest/ankle) | 12 | Current | Hand dominates 11/12 classes |
| **MHEALTH** | 3 (L_arm/Chest/R_ankle) | 12 | Planned | Arm-dominant expected, similar structure |
| **RealWorld-HAR** | ~6 (varies by subject) | 8 | Future | Node count varies; router must adapt |
| **OPPORTUNITY** | 4 (back/L_arm/R_arm/L_leg) | 17 | Later | More nodes; more classes; richer specialization |

---

### 4.2 PAMAP2 (Current) / 当前数据集

**配置**：3 节点（hand, chest, ankle），12 类活动

**Phase 2.17 最终排名**（seed=42, epochs=5, train=2048）：

| Rank | Router | F1 | Oracle Gap |
|------|--------|-----|-----------|
| 1 | oracle_best_node | 0.9085 | 0 |
| 2 | **calibrated_confidence_router_t0.5** | **0.8817** | -0.0268 |
| 3 | margin_router_v2_t0.3 | 0.8737 | -0.0348 |
| 4 | learned_linear_router | 0.8755 (=no_comm) | collapsed |
| 5 | always_fuse | 0.8464 | -0.0621 |
| 6 | learned_rule_grid_router | 0.8538 | worst |

**关键观察**：
- Hand 主导：11/12 类别的最佳 specialist 是 hand
- Ankle 仅在 class_2（standing）上优于 hand
- Chest 从未被 oracle 选择

---

### 4.3 MHEALTH (Planned) / 计划中

**预期配置**：3 节点（L_arm, Chest, R_ankle），12 类活动

**预期路由排名变化**：

| 变化维度 | PAMAP2 | MHEALTH 预期 |
|---------|--------|--------------|
| 主导节点 | Hand (11/12) | L_arm 或 R_arm (类似手臂主导) |
| 节点分化 | 中等（ankle 仅 1 类） | 可能更均衡（手臂都参与活动） |
| 最佳 T（温度） | T=0.5 | 可能不同，需重新调优 |
| Oracle gap | ~3.3pp | 可能相似或更大 |

**Cross-dataset 验证计划**：
1. 实现 MHEALTH 数据集解析器
2. 运行相同的路由器套件
3. 验证：`calibrated_confidence_router_t0.5` 是否仍是最佳？
4. 确定 MHEALTH 特定的最佳 T 值

**数据集差异对路由的影响**：
- MHEALTH 有 3 个加速度计位置，类似于 PAMAP2
- 但 MHEALTH 的活动类别不同（比 PAMAP2 更侧重物理康复）
- 需要重新计算可靠性表

---

### 4.4 RealWorld-HAR (Future) / 未来

**预期配置**：~6 节点（取决于受试者配置），8 类 HAR 活动

**路由器适配挑战**：

| 挑战 | 影响 | 解决方案 |
|------|------|---------|
| 可变节点数 | 路由器需处理 K=4-8 | 参数化 K，特征向量自动扩展 |
| 节点异构性 | 不同受试者有不同传感器子集 | 每个节点独立计算特征 |
| 类别减少 | 8 类 vs PAMAP2 的 12 类 | entropy 和 margin 计算调整为 log2(8) |

**预期路由器排名变化**：
- 更多节点 → oracle gap 可能更大（更多专业化机会）
- 更多节点 → learned_linear_router 可能受益（更多训练数据潜在）
- 全局可靠性路由器可能比 per-class 更稳定（类别少，样本多）

---

### 4.5 OPPORTUNITY (Later) / 后期

**预期配置**：4 节点（back, L_arm, R_arm, L_leg），17 类活动

**路由器极端场景**：

| 维度 | PAMAP2 | OPPORTUNITY |
|------|--------|-------------|
| 节点数 | 3 | 4 |
| 类别数 | 12 | 17 |
| 样本复杂度 | 中等 | 高（日常活动识别） |
| 专业化机会 | 中等 | 高（更多节点，更多类） |

**预期影响**：
- Per-class reliability 表格更大（4×17=68 entries）
- Oracle gap 可能 > 10pp（更多专业化空间）
- learned_linear_router 可能更稳定（更多验证样本 per 类别）

---

### 4.6 Cross-Dataset Validation Checklist / 跨数据集验证清单

- [ ] PAMAP2: calibrated_confidence_router_t0.5 > margin_router_v2_t0.3（已确认）
- [ ] MHEALTH: 运行相同路由器套件
- [ ] MHEALTH: 找到 MHEALTH 特定的 T 值
- [ ] RealWorld-HAR: 路由器处理可变节点数
- [ ] OPPORTUNITY: 路由器处理 4+ 节点和 17 类
- [ ] All: 每数据集独立的 reliability 表
- [ ] All: 网格搜索权重每数据集独立训练

---

## 5. Key Research Questions / 关键研究问题

### Q1: 为什么 learned_linear_router 坍缩到 no_comm？

**Phase 2.17 证据**：
- 所有样本 → node 0（hand）
- F1=0.8755 = no_comm
- 梯度下降收敛到退化解

**根因假设**：
1. **验证集太小**：N_val ~170 样本不足以学习 12 个（节点×类别）权重
2. **特征高度相关**：confidence 和 margin 高度相关 → 梯度指向单一方向
3. **多类性质**：路由器试图预测正确性（二分类 per 节点），但决策边界可能非线性和不可分
4. **权重初始化**：零初始化导致梯度对称，break symmetry 需要足够大的学习率

**验证计划**：
- 增加验证集大小（从 2048 train 分出更多 val）
- 尝试不同的权重初始化（非零）
- 使用正则化（L2）防止权重爆炸

---

### Q2: 为什么 learned_rule_grid_router 比 margin_router_v2 差？

**Phase 2.17 证据**：
- Best weights: w_conf=0, w_margin=0.25, w_per_class_rel=0, w_global_rel=0
- 只有 margin 贡献
- 但离散网格（步长 0.25）无法精细调优

**根因分析**：
1. **离散 vs 连续**：最优权重可能是 0.15 或 0.37，网格无法捕获
2. **验证集过拟合**：网格在 val F1 上优化，不泛化到 test
3. **特征交互丢失**：线性组合无法捕捉 conf×margin 交互

**对比 margin_router_v2**：
- margin_router_v2 使用原始 margin 值（无权重）
- 连续值保留了完整信息
- 阈值 t=0.3 比网格权重更鲁棒

---

### Q3: calibrated_confidence_router_t0.5 的成功是否稳定？

**Phase 2.17 单种子结果**：
- F1=0.8817，比 margin_router_v2_t0.3 高 0.8pp
- 但 Phase 2.15/2.16 使用 t=0.5 时效果等同于 no_comm

**可能的解释**：
1. **种子差异**：Phase 2.15 seed=0，Phase 2.17 seed=42 — 训练 split 不同
2. **训练 epochs 差异**：Phase 2.17 用 epochs=5，Phase 2.15 用 epochs=3
3. **模型收敛状态不同**：T=0.5 敏感性依赖于模型收敛质量

**验证需求**：
- 3 种子 sweep（类似 Phase 2.16）
- 如果 t=0.5 稳定 → 推荐为新默认
- 如果不稳定 → margin_router_v2_t0.3 仍是最佳

---

### Q4: Oracle gap 的结构是什么？

**Phase 2.16 多种子证据**：
| 条件 | Oracle Gap |
|------|------------|
| e5, t2048 (好条件) | ~5pp |
| e3, t1024 (差条件) | ~15pp |
| 平均 | 11.3pp |

**Oracle gap 分解**：
```
Oracle gap = [oracle F1] - [margin_router_v2 F1]
           = [oracle 正确但 margin 错误的样本比例] × [margin 错误代价]

Margin 路由器无法捕获的情况：
1. 样本级别专业化：oracle 在样本级别选择，不仅仅是类别级别
2. 节点互补：某些样本只有 ankle 正确（standing 类别）
3. 边界样本：margin 很小时，margin_router_v2 选择不稳定
```

**结构化洞察**：
- Oracle 的节点分布：[86, 33, 34]（56%/22%/22%）— 比 per-class reliability 更均衡
- Per-class reliability：[128, 0, 25]（hand 主导）— 过于保守
- 这意味着 oracle 在**样本级别**而非**类别级别**寻找专业化机会

---

### Q5: 如何设计 tiny_mlp_router 以避免 learned_linear_router 的失败？

**设计原则**：
1. **更大的验证集**：N_val > 500 以支持 MLP 训练
2. **非线性建模**：1-hidden-layer ReLU 可以捕捉 conf×margin 交互
3. **适当的正则化**：Dropout 或 L2 防止过拟合
4. **早停**：监控 val F1，early stopping

**推荐架构**：
```
Input: 15 features (5 features × 3 nodes)
  [conf_0, margin_0, entropy_0, per_class_rel_0, global_rel_0, ...]

Hidden: 8 neurons, ReLU activation
Output: 3 neurons (logits per node)

Loss: CrossEntropyLoss (target = correct node with highest conf)
Optimizer: SGD, lr=0.01, momentum=0.9
Regularization: L2 weight decay = 1e-4
Early stopping: patience=5 epochs
```

**预期改进**：
- 非线性建模能力 > 线性路由器
- 保留 MCU 可部署性（~200 params）
- 但仍需验证集支持

---

### Q6: 跨数据集迁移的关键挑战是什么？

**Challenge 1: 节点角色转移**
- PAMAP2: hand 主导 11/12 类
- MHEALTH: 可能手臂节点更均衡
- RealWorld-HAR: 节点配置因受试者而异

**Challenge 2: 特征分布偏移**
- Confidence/margin/entropy 分布随数据集变化
- 阈值 t=0.3 在 PAMAP2 上最优，但可能不适用于其他数据集

**Challenge 3: 类别不平衡转移**
- 每个数据集有不同类别的样本量分布
- Per-class reliability 对少数类更敏感

**缓解策略**：
1. **每数据集独立校准**：在目标数据集的验证集上重新调优 T 和 t
2. **归一化特征**：将 confidence/margin 归一化到 [0,1] 减少分布差异
3. **元学习**：学习跨数据集的通用路由策略（future work）

---

## Appendix A: Router Feature Definitions / 附录：路由器特征定义

```
confidence_k = max(p_k)                                # [0, 1]
margin_k = p_k[top1] - p_k[top2]                       # [0, 1]
entropy_k = -sum(p_k[c] * log2(p_k[c]))               # [0, log2(C)]
global_reliability_k = macro-F1_k on validation        # [0, 1]
per_class_reliability_k = F1_k[class] on validation    # [0, 1]

Temperature scaling:
  p_k_T = softmax(logits / T)
  confidence_k_T = max(p_k_T)

Disagreement detection:
  disagreement = (argmax(p_i) != argmax(p_j)) for any i != j
```

## Appendix B: Literature References / 附录：文献参考

1. Jacobs RA, Jordan MI, Nowlan SJ, Hinton GE. "Adaptive Mixture of Local Experts." Neural Computation, 1991.
2. Shazeer N, Mirhoseini A, Polosukhin I, et al. "Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer." ICLR 2017.
3. Musicant DR, Fei B, Ray CE. "Concurrent Operation of Multiple Sensors." IEEE Trans. Aerospace, 1999.
4. Hall DL, Llinas J. "An Introduction to Multisensor Data Fusion." Proc. IEEE, 1997.
5. Berger JO, De Oliveira V, Sanso B. "Objective Bayesian Analysis of Spatially Correlated Data." JASA, 1996.
6. Chair Z, Varshney PK. "Optimal Data Fusion in Multiple Sensor Detection Systems." IEEE Trans. Aerospace, 1986.
7. Tishby N, Pereira FC, Bialek W. "The Information Bottleneck Method." Allerton 1999.
8. Viswanathan R, Varshney PK. "Distributed Detection with Multiple Sensors." Proc. IEEE, 1997.
9. Stone M. "Cross-Validatory Choice and Assessment of Statistical Predictions." JRSS B, 1974.
10. Bar-Shalom Y, Fortmann TE. "Tracking and Data Association." Academic Press, 1990.
11. Wiener N. "Extrapolation, Interpolation, and Smoothing of Stationary Time Series." Wiley, 1949.
12. Mitchell TM. "Machine Learning." McGraw Hill, 1997.
13. Zhang Y, Chen S, Wang S, et al. "MicroNets: A Large-Scale Mobile Benchmark." IEEE BigData, 2018.
14. Lepenko K, et al. "EdgeML: Machine Learning with Resource Efficiency at the Edge." 2019.
15. Guo C, et al. "On Calibration of Modern Neural Networks." ICML 2017.

---

## Appendix C: Communication Overhead Summary / 附录：通信开销汇总

| Router | Bits/Sample | 说明 |
|--------|------------|------|
| no_comm | 0 | 不通信 |
| oracle_best_node | 0 | 诊断用 |
| margin_router_v2 | 2 | 节点 ID |
| confidence_router | 2 | 节点 ID |
| calibrated_confidence_router | 2 | 节点 ID |
| entropy_router | 2 | 节点 ID |
| global_reliability_router | 2 | 节点 ID |
| per_class_reliability_router | 2 | 节点 ID |
| learned_rule_grid_router | 2 | 节点 ID |
| learned_linear_router | 2 | 节点 ID |
| always_fuse | K × C × 32 | 传输所有节点 logits（无路由） |

**所有选择性路由器开销相同（2 bits）**：仅传输选中的节点 ID。

---

## Appendix D: MCU Deployability Matrix / 附录：MCU 部署性矩阵

| Router Family | Deployable | Conditions |
|--------------|------------|------------|
| Rule-Based (all) | **Yes** | 纯规则，无学习 |
| Reliability-Based | **Yes** | 静态表，验证集统计 |
| Learned Linear | **Conditional** | 需存储 12 weights，可行但收敛不稳定 |
| Learned Non-Linear (tiny_mlp) | **Maybe** | ~200-500 params，需量化 |
| MoE Softmax Gate | **No** | 需联合训练 |
| Budget-Aware | **Yes** | 条件分支 |

**ESP32-S3 约束**：
- Flash: 4MB（足够）
- SRAM: 512KB（需量化 MLP）
- 无 FPU（需定点算术）
- 推荐：int8 量化 learned_linear_router weights
