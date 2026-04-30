# 集成测试与部署探索发现

## Docker部署

### Dockerfile架构
- **基础镜像**: `pytorch/pytorch:2.2.1-cuda12.1-cudnn8-devel` (带CUDA支持)
- **用户配置**: 支持自定义UID/GID (默认1009)，避免容器内权限问题
- **已安装组件**:
  - Python3 + pip (配置使用清华镜像源)
  - 深度学习依赖: transformers, datasets, accelerate, bitsandbytes, sentencepiece, scipy, wandb, tensorboard
  - Node.js 20.x (用于ESP32固件编译工具链)
  - 系统工具: git, curl, vim, htop, tmux, rsync, iputils-ping等

### docker-compose.yml架构
- **服务**: `dev_env` (唯一服务)
- **网络**: 外部网络 `dodo_net` (host模式)
- **GPU支持**: `gpus: all` (所有GPU直通)
- **代理配置**: HTTP/HTTPS代理指向 `dodo_shellcrash:7890`
- **卷挂载**:
  - 源代码目录: `/data/home/guorun/projects/swarm_research` -> `/home/appuser/projects/swarm_research`
  - LLM模型 (只读): `/data/shared/llms` -> `/home/appuser/projects/swarm_research/llms`
  - 数据集 (只读): `/data/shared/datasets` -> `/home/appuser/projects/swarm_research/datasets`
  - Claude配置: `.claude`目录
- **重启策略**: `unless-stopped` (除非手动停止，否则自动重启)

## 集成测试

### 测试框架
基于Python的验证框架，包含两个主要脚本:
1. `sim_to_real_validator.py` - sim-to-real迁移验证
2. `paper_data_generator.py` - 论文数据生成

### 关键理论模型
**WiFi通信模型**:
- 基于自由空间路径损耗: `PL(d) = PL(d0) + 10*n*log10(d/d0)`
- ESP32发射功率: 20 dBm
- 天线增益: 2.5 dBi
- 噪声底: -90 dBm
- 信号衰减指数: 2.0 (自由空间)

**消息延迟模型**:
- 传输时间: packet_size / bandwidth
- 传播延迟: distance / speed_of_light
- 处理延迟: 2-5ms基础 + 队列等待

**Voter模型收敛**:
- 消息复杂度: O(n * log(n))
- 共识轮数: ~log(n) + 安全边际
- 每消息延迟: ~15ms往返

### 验证标准
| 测试 | 容差 | 通过条件 |
|------|------|----------|
| 通信范围 | 20% | Sim范围 ≈ 理论范围 |
| 延迟分布 | 30% | Sim均值 ≈ 理论均值 |
| 丢包率 | 10% | Sim丢包 ≤ 预期真实丢包 |
| Voter收敛 | 25% | Sim时间 ≈ O(n*log(n))上界 |
| 网络扩展性 | - | n < 50时连通性 > 50% |

## 环境配置

### .env配置
```
UID=1009
GID=1009
```
仅包含用户/组ID配置，与docker-compose.yml中的默认值一致。

## 关键文件清单

| 文件路径 | 作用 |
|---------|------|
| `/home/appuser/projects/swarm_research/Dockerfile` | Docker镜像构建定义 |
| `/home/appuser/projects/swarm_research/docker-compose.yml` | 容器编排配置 |
| `/home/appuser/projects/swarm_research/.env` | 环境变量配置 |
| `/home/appuser/projects/swarm_research/integration_tests/sim_to_real_validator.py` | sim-to-real验证脚本 |
| `/home/appuser/projects/swarm_research/integration_tests/paper_data_generator.py` | 论文数据生成脚本 |
| `/home/appuser/projects/swarm_research/integration_tests/README.md` | 集成测试文档 |

## 已实现测试

### sim_to_real_validator.py (5项验证)
1. **通信范围验证** - 验证WiFi通信范围建模 (通过)
2. **延迟分布验证** - 验证消息延迟分布 (通过)
3. **丢包率验证** - 验证 packet loss 建模 (通过)
4. **Voter收敛时间验证** - 验证共识收敛时间 (n=5时失败: 31.6%差异 > 25%容差)
5. **网络扩展性验证** - 验证不同节点规模下的行为

### paper_data_generator.py (生成3类数据)
1. **消息复杂度表** - Voter/CBBA/MajorityVote算法对比
2. **决策延迟分布** - 带KDE的直方图
3. **完成率曲线** - 不同丢包率下节点数量vs完成率

### 最新验证结果
```
total_tests: 6
passed: 5
failed: 1
all_passed: false
```
**失败项**: Voter Convergence Time (n=5) - 差异31.6%超过25%容差

## 潜在问题/风险

1. **Voter收敛模型偏差**: n=5时模拟值(2.3s)与理论值(3.36s)差异31.6%，表明小规模网络收敛模型需要调优

2. **Sim-to-Real抽象差异**: ARGoS仿真使用2m通信范围，而ESP32理论WiFi范围达1334m，这是有意为之的抽象但可能影响真实部署行为预测

3. **代理配置硬编码**: docker-compose.yml中代理地址`dodo_shellcrash:7890`是特定环境配置，不具可移植性

4. **GPU直通依赖**: 需要宿主机有NVIDIA GPU和nvidia-docker支持，缺少这些将导致启动失败

5. **路径依赖**: docker-compose.yml中挂载路径使用`/data/home/guorun/`等特定路径，限制了项目在不同环境的部署灵活性

6. **matplotlib/scipy可选依赖**: 绘图功能在未安装这些库时会跳过，可能导致生成的数据不完整
