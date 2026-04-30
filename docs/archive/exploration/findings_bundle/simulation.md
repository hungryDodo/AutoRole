# 仿真系统探索发现

## 目录结构

### ARGoS仿真 (`/home/appuser/projects/swarm_research/argos_sim/`)
```
argos_sim/
├── CMakeLists.txt          # CMake构建配置
├── configs/                # ARGoS实验配置文件
│   ├── cbba_exp.argos      # CBBA任务分配实验配置
│   └── voter_exp.argos    # Voter模型共识实验配置
├── scripts/                # Python脚本工具
│   ├── analyze_results.py  # 实验结果分析脚本
│   └── run_experiments.py  # 参数扫描实验运行脚本
└── src/                    # C++控制器源码
    ├── cbba_controller.cpp/h    # CBBA控制器实现
    ├── voter_model_sfc.cpp/h    # 社会力 voter 模型控制器
    └── metrics_loop_func.cpp/h  # 指标收集循环函数
```

### Python仿真 (`/home/appuser/projects/swarm_research/python_sim/`)
```
python_sim/
├── experiments/
│   └── benchmark.py         # 基准测试实验脚本
├── models/                 # Python算法模型
│   ├── cbba.py             # CBBA算法实现
│   ├── response_threshold.py  # 响应阈值模型
│   └── voter_model.py      # Voter模型实现
└── results/                # 实验结果输出目录
    ├── benchmark_plots.png
    ├── cbba_results.csv
    ├── final_analysis.png
    ├── summary.json
    ├── threshold_results.csv
    └── voter_results.csv
```

## ARGoS仿真框架

### 概述
ARGoS是一个模块化的机器人仿真器，支持物理引擎、传感器仿真和无线通信仿真。项目使用ARGoS仿真e-puck机器人集群。

### 已实现的控制器

#### 1. CBBA控制器 (`cbba_controller.cpp`)
- **算法**: Consensus-Based Bundle Algorithm - 去中心化任务分配算法
- **功能**:
  - Bundle构建: 每个机器人维护一个任务束(bundle)
  - 共识机制: 基于得分和时间戳的任务分配共识
  - 通信: 通过beacon实现机器人间bundle消息交换
  - LED状态反馈: 显示任务赢得状态
- **配置参数**:
  - `bundle_size`: 束大小 (默认5)
  - `consensus_threshold`: 共识阈值 (默认0.8)
  - `robot_id`: 机器人ID

#### 2. Voter Model SFC控制器 (`voter_model_sfc.cpp`)
- **算法**: Social Force based Consensus voter model
- **功能**:
  - 投票共识: 二值意见通过邻居投票达成共识
  - 社会力模型: 同意见机器人相互吸引
  - 障碍物排斥:  proximity传感器避障
  - 通信: beacon广播投票状态
- **配置参数**:
  - `threshold`: 决策阈值 (默认0.3)
  - `social_weight`: 社会力权重 (默认1.0)
  - `repulsion_weight`: 排斥力权重 (默认2.0)
  - `max_speed`: 最大速度 (默认10.0)
  - `comm_range`: 通信范围 (默认2.0)

### 实验配置
- **物理引擎**: PTW (Point Through Walls) engine，边界 -5到5
- **无线通信**: WiFi medium，支持信号衰减和丢包仿真
- **可视化**: Qt OpenGL，支持正交投影
- **默认设置**: 10分钟实验时长，10 ticks/秒

### 运行脚本
- `run_experiments.py`: 参数扫描，支持Voter和CBBA实验
- `analyze_results.py`: 结果分析和可视化

## Python仿真

### 概述
纯Python实现的群体智能算法仿真，用于快速算法验证和大规模基准测试。

### 已实现的模型

#### 1. Voter Model (`voter_model.py`)
- **类**: `VoterModel`, `VoterModelWithNoise`
- **特性**:
  - 可配置节点数量和决策阈值
  - 支持通信丢包仿真
  - O(1)消息复杂度
  - 收敛时间统计
- **实验**: 支持不同节点数(5-200)、阈值(0.2-0.5)、丢包率(0-10%)

#### 2. Response Threshold Model (`response_threshold.py`)
- **类**: `ResponseThresholdModel`, `DynamicResponseThresholdModel`
- **特性**:
  - 异质性阈值: 每个节点阈值略有不同
  - 动态阈值: 根据响应率自适应调整
  - O(1)消息复杂度
- **应用场景**: 外部刺激响应任务

#### 3. CBBA (`cbba.py`)
- **类**: `CBBA`, `CBBAAgent`, `Task`
- **特性**:
  - 去中心化任务分配
  - Bundle大小限制
  - 任务得分基于智能体能力
  - 迭代共识直到收敛
- **参数**: 智能体数、任务数、bundle大小、奖励范围

### 基准测试脚本
- `benchmark.py`: 综合实验运行
  - Voter模型扩展性实验 (节点数5-200)
  - 响应阈值模型实验
  - CBBA扩展性实验 (5-50智能体，20-100任务)
  - 结果保存为CSV和JSON

## 关键文件清单

| 文件路径 | 作用 |
|---------|------|
| `argos_sim/CMakeLists.txt` | ARGoS控制器编译配置 |
| `argos_sim/configs/cbba_exp.argos` | CBBA实验的ARGoS配置 |
| `argos_sim/configs/voter_exp.argos` | Voter模型实验的ARGoS配置 |
| `argos_sim/src/cbba_controller.cpp` | CBBA C++控制器实现 |
| `argos_sim/src/voter_model_sfc.cpp` | Voter SFC C++控制器实现 |
| `argos_sim/scripts/run_experiments.py` | ARGoS参数扫描脚本 |
| `argos_sim/scripts/analyze_results.py` | ARGoS结果分析脚本 |
| `python_sim/models/voter_model.py` | Python Voter模型 |
| `python_sim/models/cbba.py` | Python CBBA实现 |
| `python_sim/models/response_threshold.py` | Python响应阈值模型 |
| `python_sim/experiments/benchmark.py` | Python基准测试实验 |

## 已实现功能

### ARGoS仿真
- e-puck机器人集群仿真
- WiFi无线通信仿真 (支持丢包和信号衰减)
- 两种共识/任务分配算法 (CBBA, Voter)
- 实时LED状态可视化
- 参数化实验配置
- 循环函数指标收集

### Python仿真
- 多种群体智能算法 (Voter, Response Threshold, CBBA)
- 噪声/丢包仿真
- 扩展性测试 (5-200节点)
- 统计分析和收敛性评估
- CSV/JSON结果导出
- matplotlib可视化支持

## 潜在问题/风险

### 1. 代码完整性问题
- `voter_model_sfc.cpp`中`m_pcBeacons`传感器指针被重复赋值给`m_pcBeaconsActuator`，存在潜在bug
- Voter Model中社会力计算未完成(代码中有TODO注释)

### 2. 仿真配置问题
- ARGoS配置中`<wireless_medium>`标签在voter_exp.argos中为单数形式`</wireless_medium>`，可能为typo
- CBBA控制器在`BuildBundle()`中存在未完成的bundle替换逻辑(注释`pass`)

### 3. 可维护性问题
- Python仿真缺少README文档
- ARGoS控制器缺少完整的错误处理
- metrics_loop_func实现不完整(只读取了头文件)

### 4. 测试覆盖
- 缺少单元测试
- 缺少集成测试验证仿真与真实硬件行为一致性

### 5. 依赖风险
- ARGoS依赖外部安装的argos3库
- Python仿真缺少requirements.txt明确依赖版本
