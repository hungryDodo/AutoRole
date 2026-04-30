# Swarm Research 项目交底书

> 本文档为项目交接文档，包含项目目标、技术架构、组件构成、实现状态、风险评估等完整信息，供新负责人快速了解项目全貌。

---

## 一、项目概述

### 1.1 项目名称与愿景

**项目名称**: ESP32-S3 集群智能系统 (Swarm Intelligence System)

**核心愿景**: 构建一个能够通过群体协作完成复杂决策的 ESP32-S3 机器人集群系统，涵盖从仿真验证到真实硬件部署的完整技术栈。

**研究目标**:
- 实现去中心化的群体共识算法（Voter Model）
- 开发分布式任务分配机制（CBBA - Consensus-Based Bundle Algorithm）
- 验证仿真与真实硬件的行为一致性（Sim-to-Real Validation）
- 为集群智能研究提供可复现的实验框架

### 1.2 项目当前状态

| 维度 | 状态 | 说明 |
|------|------|------|
| 仿真系统 | 🟢 已完成 | ARGoS + Python 仿真框架完整 |
| ESP32 固件 | 🟡 部分完成 | 核心算法已实现，NN推理为占位符 |
| 边缘网关 | 🔴 未完成 | 框架存在，通信和聚合逻辑缺失 |
| 集成测试 | 🟢 已完成 | Sim-to-Real 验证框架运行中 |
| LLM 集成 | 🔴 未启动 | 模型准备就绪但无实际集成 |
| 论文数据 | 🟢 已完成 | 基础数据生成脚本可用 |

---

## 二、技术架构

### 2.1 整体架构图

```
┌─────────────────────────────────────────────────────────────────┐
│                        研究环境 (Docker)                         │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────────┐  │
│  │ ARGoS仿真   │  │ Python仿真  │  │ LLM模型 (llms/)        │  │
│  │ (e-puck)    │  │ (算法验证)   │  │ Qwen/Llama/TinyLlama   │  │
│  └──────┬──────┘  └──────┬──────┘  └───────────┬─────────────┘  │
│         │                │                     │                │
│         └────────┬───────┴─────────────────────┘                │
│                  ▼                                              │
│         ┌────────────────┐      ┌─────────────────┐              │
│         │ Integration    │      │ Edge Gateway    │              │
│         │ Tests          │◄────►│ (Python)        │              │
│         │ sim_to_real    │      │ GNNAggregator   │              │
│         │ validator      │      │ Coordinator     │              │
│         └────────────────┘      └────────┬────────┘              │
│                                          │                      │
└──────────────────────────────────────────┼──────────────────────┘
                                           │ WiFi
                    ┌──────────────────────┴──────────────────────┐
                    │           ESP32-S3 机器人集群               │
                    │  ┌────────┐  ┌────────┐  ┌────────┐        │
                    │  │ Robot1 │  │ Robot2 │  │ RobotN │  ...   │
                    │  │Core0:  │  │Core0:  │  │Core0:  │        │
                    │  │Voter   │  │Voter   │  │Voter   │        │
                    │  │WiFiMesh│  │WiFiMesh│  │WiFiMesh│        │
                    │  │Core1:  │  │Core1:  │  │Core1:  │        │
                    │  │NN推理  │  │NN推理  │  │NN推理  │        │
                    │  └────────┘  └────────┘  └────────┘        │
                    └─────────────────────────────────────────────┘
```

### 2.2 技术栈总览

| 层级 | 技术选型 | 用途 |
|------|----------|------|
| **仿真层** | ARGoS + Python | 算法验证、参数扫描、Sim-to-Real |
| **通信层** | ESP-MESH (WiFi) | 机器人间无线通信 |
| **固件层** | ESP-IDF + FreeRTOS | 实时控制、双核任务调度 |
| **核心算法** | C (swarm_core) | Voter Model, CBBA, Rate Limiter |
| **边缘计算** | Python (asyncio) | GNN聚合、节点协调 |
| **认证安全** | HMAC-SHA256 | 消息完整性验证 |
| **容器化** | Docker + CUDA | 开发环境、GPU训练 |

### 2.3 关键技术指标

| 指标 | 数值 | 说明 |
|------|------|------|
| 通信范围 (仿真) | 2.0 m | ARGoS WiFi medium 配置 |
| 通信范围 (理论) | ~1334 m | 基于自由空间路径损耗模型 |
| 发射功率 | 20 dBm | ESP32 WiFi 标准 |
| 消息复杂度 | O(1) | Voter Model 每轮 1 条消息 |
| Voter 共识轮数 | ~log(n) + 安全边际 | n = 节点数 |
| 每消息延迟 | ~15 ms (理论) | 包含传输+处理+队列 |
| 令牌桶容量 | 50 tokens | Rate Limiter |
| 令牌补充率 | 20 tokens/sec | Rate Limiter |

---

## 三、组件构成

### 3.1 仿真系统 (`argos_sim/`, `python_sim/`)

#### ARGoS 仿真框架
- **控制器实现**:
  - `voter_model_sfc.cpp`: 社会力 voter 模型 (含 LED 状态反馈)
  - `cbba_controller.cpp`: CBBA 任务分配算法
- **实验配置**:
  - `voter_exp.argos`: Voter 模型共识实验 (5 robots)
  - `cbba_exp.argos`: CBBA 任务分配实验
- **支持特性**: WiFi 无线通信仿真、信号衰减、丢包建模

#### Python 仿真框架
- `voter_model.py`: Voter 模型，支持噪声和丢包仿真 (5-200 节点)
- `response_threshold.py`: 响应阈值模型，异质/动态阈值
- `cbba.py`: Consensus-Based Bundle Algorithm 实现
- `benchmark.py`: 综合基准测试，支持参数扫描

**已实现功能**:
- ✅ 多算法对比 (Voter / CBBA / MajorityVote)
- ✅ 扩展性测试 (5-200 节点)
- ✅ 丢包率建模
- ✅ 收敛时间统计
- ✅ CSV/JSON/PNG 多格式输出

### 3.2 ESP32 固件 (`esp32_firmware/`)

#### 架构特点
- **双核并行**: Core 0 (Voter + Mesh) / Core 1 (NN 推理)
- **消息协议**: HMAC-SHA256 认证的二进制协议
- **网络拓扑**: ESP-MESH (WiFi Mesh)

#### 核心组件

| 组件 | 文件 | 功能 |
|------|------|------|
| VoterModel | `voter_model.cpp/h` | 多数投票共识 |
| HMACAuth | `hmac_auth.c` | 消息认证 |
| RateLimiter | `rate_limiter.c` | 令牌桶限速 |
| Reputation | `reputation.c` | 基于偏离的信誉权重 |
| WiFiMesh | `wifi_mesh.cpp/h` | ESP-MESH 封装 |
| MessageProtocol | `message_protocol.cpp/h` | 消息编解码 |

#### 消息格式
```c
struct Message {
    uint16_t msg_id;      // 消息 ID
    uint32_t timestamp;    // 时间戳
    uint16_t sender_id;    // 发送者 ID
    uint8_t type;          // MSG_VOTE / MSG_HEARTBEAT / MSG_TASK_ASSIGN / MSG_GOSSIP
    uint8_t opinion;       // Voter 决策 (0/1)
    uint8_t mac[32];      // HMAC-SHA256
};
```

**已实现功能**:
- ✅ Voter Model 多数投票共识
- ✅ HMAC-SHA256 消息认证
- ✅ 令牌桶限速器
- ✅ 简化信誉系统
- ✅ WiFi Mesh 网络通信
- ✅ 双核并行处理
- ✅ Unity 单元测试

### 3.3 集群固件 (`swarm_firmware/`)

#### 双层架构
```
┌─────────────────────────────────────┐
│        应用层 (swarm_firmware)        │
├─────────────────────────────────────┤
│  swarm_core (平台无关 C 算法库)       │
│  - Voter Model                      │
│  - Response Threshold               │
│  - Token Bucket                     │
│  - Reputation                       │
│  - HMAC-SHA256                      │
├─────────────────────────────────────┤
│  HAL 层 (平台特定实现)                │
│  - hal_esp32s3 (真实硬件)            │
│  - hal_host_mock (Linux 仿真)        │
└─────────────────────────────────────┘
```

#### Host 仿真模式
- 支持 Linux 原生编译运行
- 消息通过内存缓冲区模拟 Mesh
- 便于无硬件环境的开发调试

### 3.4 边缘网关 (`edge_gateway/`)

#### 架构设计
```
EdgeGateway (main.py)
├── GNNAggregator     # GNN 决策聚合
├── GatewayManager    # 主备切换 (Raft/Paxos TODO)
├── Coordinator       # 节点协调
└── Monitor           # 状态监控
```

#### 配置参数
```yaml
aggregation_interval: 1.0s
max_nodes: 32
node_timeout: 10.0s
```

**当前状态**: 框架已建立，**核心功能待实现**
- ❌ GNN 聚合逻辑未实现
- ❌ 主备选举未实现 (Raft/Paxos)
- ❌ ESP32 通信未实现
- ❌ 网络传输层未实现

### 3.5 LLM 与数据集 (`llms/`, `datasets/`)

#### LLM 模型列表 (14+ 模型)

| 模型 | 参数量 | 用途 |
|------|--------|------|
| Qwen3-14B | 14B | 复杂推理 |
| Qwen3-8B | 8B | 通用任务 |
| Llama-3.1-8B-Instruct | 8B | 聊天/推理 |
| Qwen2.5-7B-Instruct | 7B | 代码/数学 |
| Llama-2-7b-chat-hf | 7B | 对话任务 |
| TinyLlama-1.1B (多版本) | 1.1B | 量化部署研究 |

#### 数据集列表
| 数据集 | 类型 | 规模 |
|--------|------|------|
| ShareGPT_Vicuna | 对话语料 | ~53K 条 |
| alpaca_eval | 指令跟随 | 标准集 |
| gsm8k | 数学推理 | 小学应用题 |
| humaneval | 代码生成 | 213KB |
| MMLU | 语言理解 | 737MB 测试集 |

**当前状态**: 模型和数据集已准备，但**无实际集成到主系统**

### 3.6 集成测试 (`integration_tests/`)

#### 测试框架
```python
# 两个核心脚本
sim_to_real_validator.py  # Sim-to-Real 验证
paper_data_generator.py   # 论文数据生成
```

#### 验证标准
| 测试 | 容差 | 通过条件 |
|------|------|----------|
| 通信范围 | 20% | Sim ≈ 理论 |
| 延迟分布 | 30% | Sim ≈ 理论 |
| 丢包率 | 10% | Sim ≤ 预期 |
| Voter 收敛 | 25% | Sim ≈ O(n log n) |
| 网络扩展性 | - | n<50 时连通性 >50% |

**最新测试结果**: 6 项测试中 5 项通过，1 项失败
- ❌ Voter Convergence Time (n=5): 差异 31.6% 超过 25% 容差

---

## 四、部署与环境

### 4.1 Docker 部署

```yaml
# docker-compose.yml 核心配置
services:
  dev_env:
    image: swarm-env:latest  # pytorch:2.2.1-cuda12.1-cudnn8-devel
    gpu: all                 # GPU 直通
    network: host            # Host 网络模式
    volumes:
      - /data/shared/llms:/home/appuser/projects/swarm_research/llms:ro
      - /data/shared/datasets:/home/appuser/projects/swarm_research/datasets:ro
```

**已安装关键组件**:
- PyTorch 2.2.1 + CUDA 12.1
- Transformers, Datasets, Accelerate, BitsAndBytes
- Node.js 20.x (ESP32 工具链)
- 清华 pip 镜像源

### 4.2 环境依赖问题

⚠️ **已识别风险**:
1. 代理配置硬编码 (`dodo_shellcrack:7890`)
2. 路径依赖特定环境 (`/data/home/guorun/`)
3. GPU 直通要求宿主机 NVIDIA GPU

---

## 五、已实现功能清单

### 5.1 核心算法 ✅

| 功能 | 状态 | 位置 |
|------|------|------|
| Voter Model | ✅ 完成 | esp32_firmware, swarm_firmware, python_sim, argos_sim |
| Response Threshold | ✅ 完成 | swarm_firmware, python_sim |
| CBBA | ✅ 完成 | swarm_firmware, python_sim, argos_sim |
| Token Bucket | ✅ 完成 | esp32_firmware, swarm_firmware |
| Reputation System | ✅ 完成 | esp32_firmware, swarm_firmware |
| HMAC-SHA256 | ✅ 完成 | esp32_firmware, swarm_firmware |

### 5.2 仿真验证 ✅

| 功能 | 状态 | 位置 |
|------|------|------|
| ARGoS 仿真 | ✅ 完成 | argos_sim/ |
| Python 仿真 | ✅ 完成 | python_sim/ |
| 参数扫描 | ✅ 完成 | run_experiments.py, benchmark.py |
| 结果分析 | ✅ 完成 | analyze_results.py |
| Sim-to-Real 验证 | ✅ 完成 | integration_tests/ |

### 5.3 硬件固件 ✅ (部分)

| 功能 | 状态 | 说明 |
|------|------|------|
| ESP32 双核架构 | ✅ 完成 | FreeRTOS 任务调度 |
| WiFi Mesh 通信 | ⚠️ 模拟 | 静态缓冲区，非真实 ESP-MESH |
| NN 推理接口 | ❌ 占位 | `esp32_nn_inference()` 空实现 |
| Host 仿真模式 | ✅ 完成 | Linux 原生编译运行 |

### 5.4 边缘网关 ❌

| 功能 | 状态 | 说明 |
|------|------|------|
| EdgeGateway 框架 | ⚠️ 框架 | asyncio 架构已建立 |
| GNNAggregator | ❌ 未实现 | TODO: 聚合逻辑 |
| GatewayManager | ❌ 未实现 | TODO: 主备选举 |
| Coordinator | ❌ 未实现 | TODO: 节点通信 |
| Monitor | ⚠️ 框架 | 基础框架存在 |

### 5.5 LLM 集成 ❌

| 功能 | 状态 | 说明 |
|------|------|------|
| 模型准备 | ✅ 完成 | 14+ 模型已下载 |
| 数据集准备 | ✅ 完成 | 标准数据集已准备 |
| 主系统集成 | ❌ 未启动 | 无实际集成计划 |

---

## 六、计划实现功能

### 6.1 高优先级

| 功能 | 依赖 | 说明 |
|------|------|------|
| GNN 聚合实现 | EdgeGateway | 图神经网络决策融合 |
| ESP32 通信 | EdgeGateway | WiFi/BLE/LoRa 通信层 |
| 真实 NN 推理 | ESP32 | TFLite Micro 模型部署 |
| 主备选举 | GatewayManager | Raft/Paxos 实现 |
| Sim-to-Real 调优 | Integration Tests | 修复 n=5 收敛偏差 |

### 6.2 中优先级

| 功能 | 依赖 | 说明 |
|------|------|------|
| LLM 集成 | EdgeGateway | Qwen/Llama 决策辅助 |
| 持久化存储 | EdgeGateway | 状态快照、故障恢复 |
| 端到端测试 | 全系统 | 仿真→边缘→硬件闭环 |
| 论文图表生成 | Integration Tests | 完善数据生成脚本 |

### 6.3 低优先级

| 功能 | 依赖 | 说明 |
|------|------|------|
| 量化模型部署 | LLM | TinyLlama 量化变体研究 |
| 多跳 Mesh | ESP32 | 更大规模网络 |
| 任务分配优化 | CBBA | 动态任务重分配 |

---

## 七、潜在风险与问题

### 7.1 代码质量问题

| 问题 | 位置 | 影响 | 严重度 |
|------|------|------|--------|
| HMAC 签名缺陷 | `hmac_auth.c:24` | 消息认证绕过 | 🔴 高 |
| WiFi Mesh 模拟 | `wifi_mesh.cpp` | 无法真机测试 | 🟡 中 |
| HAL 占位符 | `hal_esp32s3.c` | 无法真机运行 | 🔴 高 |
| NN 推理空实现 | `esp32_nn_inference()` | 核心功能缺失 | 🔴 高 |
| node_id 循环依赖 | `config.h` | 编译失败 | 🟡 中 |

### 7.2 仿真与真实差异

| 差异 | 仿真值 | 理论值 | 影响 |
|------|--------|--------|------|
| 通信范围 | 2.0 m | ~1334 m | ⚠️ 有意抽象，可能低估真实部署挑战 |
| Voter 收敛 (n=5) | 2.3 s | 3.36 s | 🟡 差异 31.6%，需模型调优 |

### 7.3 依赖与环境风险

| 风险 | 说明 | 缓解措施 |
|------|------|----------|
| 许可证限制 | Llama 3.1 社区许可 (月活>7亿需授权) | 使用 Qwen 系列替代 |
| 存储空间 | MMLU 164MB + StarCoder 237MB + 多模型 | 评估实际需求，清理冗余 |
| 代理硬编码 | `dodo_shellcrack:7890` | 配置化 |
| 路径依赖 | `/data/home/guorun/` | 相对路径或环境变量 |

### 7.4 数据集问题

| 问题 | 说明 |
|------|------|
| 许可证风险 | ShareGPT CC-BY-NC-4.0 仅非商业 |
| 数据质量 | 存在 AI 伦理过滤内容和 git 冲突标记 |

---

## 八、Git 提交历史摘要

```
66fbafd feat: add integration tests for sim-to-real validation and paper data generation
332163c fix: add GNNAggregator to EdgeGateway lifecycle
0190765 feat: add edge gateway foundation
ab24460 fix: ARGoS XML and LED typos
c3feb27 Add ARGoS simulation framework for swarm robotics
58a4fdd fix: RateLimiter burst refill and CMakeLists.txt extensions
1c75989 feat: implement rate limiter and simplified reputation system
5119547 fix: make HMACAuth verify non-destructive
f48126e feat: implement HMAC-SHA256 authentication
2fc47b2 fix: address MessageProtocol security and robustness issues
e0695ba fix: address MessageProtocol integration issues
8b02925 fix: address WiFiMesh code quality issues
9ebc6a5 feat: implement WiFiMesh ESP-MESH wrapper
4bdfe58 fix: address VoterModel spec compliance issues
4d013e2 feat: implement VoterModel with configurable threshold
```

**提交特点**:
- 围绕安全性 (HMAC)、鲁棒性 (RateLimiter)、代码质量 迭代
- 核心算法 (Voter, CBBA) 和安全机制并行开发
- Edge Gateway 和集成测试是最新工作

---

## 九、项目结构速查

```
swarm_research/
├── argos_sim/                    # ARGoS 机器人仿真
│   ├── configs/                   # 实验配置 (voter_exp.argos, cbba_exp.argos)
│   ├── scripts/                  # run_experiments.py, analyze_results.py
│   └── src/                      # C++ 控制器
├── python_sim/                   # Python 算法仿真
│   ├── models/                   # voter_model.py, cbba.py, response_threshold.py
│   ├── experiments/              # benchmark.py
│   └── results/                  # 实验输出
├── esp32_firmware/               # ESP32 Arduino 风格固件
│   ├── main/                     # 源码、配置
│   └── tests/                    # Unity 单元测试
├── swarm_firmware/               # ESP-IDF 集群固件
│   ├── esp32s3/                 # ESP32-S3 原生版本
│   │   └── components/          # swarm_core, hal_esp32s3
│   └── host_sim/                # Linux 仿真版本
├── edge_gateway/                # 边缘网关 (Python asyncio)
│   ├── src/                     # main.py, gn_aggregator.py, coordinator.py...
│   └── configs/                  # gateway.yaml
├── llms/                         # LLM 模型 (14+)
├── datasets/                     # 训练数据集 (5+)
├── integration_tests/            # Sim-to-Real 验证
│   ├── sim_to_real_validator.py
│   └── paper_data_generator.py
├── Dockerfile                     # 开发环境镜像
├── docker-compose.yml             # 容器编排
└── .env                           # UID/GID 配置
```

---

## 十、交接建议

### 10.1 首要任务 (第一周)

1. **修复编译问题**: 解决 `node_id` 循环依赖 (`config.h`)
2. **实现 NN 推理**: 部署 TFLite Micro 模型或明确研究方向
3. **实现 ESP32 通信**: 边缘网关 ↔ ESP32 真实通信

### 10.2 核心路径 (第一个月)

```
仿真验证 (ARGoS/Python)
    ↓
边缘网关实现 (GNN Aggregator + Coordinator)
    ↓
ESP32 真实部署 (HAL + 通信层)
    ↓
端到端集成测试
```

### 10.3 文档缺失

| 文档 | 状态 | 建议 |
|------|------|------|
| Python 仿真 README | ❌ 缺失 | 补充使用说明 |
| API 文档 | ❌ 缺失 | 使用 Doxygen (C) / Sphinx (Python) |
| 硬件接线图 | ❌ 缺失 | 补充 ESP32-S3 外设连接 |
| 部署指南 | ⚠️ 部分 | 完善 Docker 之外的环境说明 |

---

## 附录

### A. 关键文件索引

| 文件 | 用途 |
|------|------|
| `esp32_firmware/main/voter_model.cpp` | Voter 算法核心实现 |
| `swarm_firmware/esp32s3/components/swarm_core/swarm_core.c` | 平台无关算法库 |
| `edge_gateway/src/gn_aggregator.py` | GNN 聚合器 (TODO) |
| `integration_tests/sim_to_real_validator.py` | 仿真验证脚本 |
| `argos_sim/configs/voter_exp.argos` | ARGoS 实验配置 |

### B. 参考资料

- ARGoS Simulator: https://www.argos-sim.info/
- ESP-IDF: https://docs.espressif.com/
- CBBA Algorithm: Consensus-Based Bundle Algorithm for decentralized task allocation
- Voter Model: Social consensus models for群体 decision making

---

*本文档由 Claude Code 多 Agent 并行探索生成*
*生成时间: 2026-04-26*
*项目版本: master (66fbafd)*
