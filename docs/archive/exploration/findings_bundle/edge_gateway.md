# 边缘网关探索发现

## 目录结构

```
edge_gateway/
├── src/
│   ├── main.py           # 主入口，EdgeGateway类
│   ├── gn_aggregator.py  # GNN聚合器
│   ├── gateway_manager.py # 网关管理器(主备切换)
│   ├── coordinator.py   # 协调器
│   └── monitor.py        # 监控模块
├── configs/
│   └── gateway.yaml      # 配置文件
└── tests/
    └── __init__.py
```

## 边缘网关架构

EdgeGateway是主入口类，协调4个核心组件：

1. **GNNAggregator** - 聚合ESP32节点的GNN决策
2. **GatewayManager** - 主备切换和选举（TODO: Raft/Paxos实现）
3. **Coordinator** - 协调多个ESP32节点的任务分配和状态同步
4. **Monitor** - 监控网络状态和节点健康

架构为异步(asyncio)模式，各组件独立运行，通过start()/stop()管理生命周期。

## GNNAggregator实现

位于 `/home/appuser/projects/swarm_research/edge_gateway/src/gn_aggregator.py`

- **功能**: 聚合来自ESP32节点的图神经网络决策
- **关键方法**:
  - `aggregate(node_decisions)` - 接收节点决策列表，返回聚合结果
  - `get_state()` - 获取当前聚合状态
- **当前状态**: 基础框架已建立，**TODO: 实际GNN聚合逻辑未实现**
- **配置**: `aggregation_interval: 1.0s`, `max_nodes: 32`

## 与机器人通信

**当前状态: 未实现**

代码中Coordinator负责协调ESP32节点，但具体通信机制（WiFi/蓝牙/LoRa等）尚未实现。

- `register_node(node_id)` / `unregister_node(node_id)` - 节点注册注销
- `get_active_nodes()` - 获取活跃节点列表
- 节点超时配置: `node_timeout: 10.0s`

ESP32固件位于 `esp32_firmware/`，但边缘网关尚未与其建立通信。

## 关键文件清单

| 文件 | 作用 |
|------|------|
| `src/main.py` | 主入口，EdgeGateway类 |
| `src/gn_aggregator.py` | GNN聚合器 |
| `src/gateway_manager.py` | 主备切换管理 |
| `src/coordinator.py` | 节点协调器 |
| `src/monitor.py` | 网络监控 |
| `configs/gateway.yaml` | 配置文件 |

## 已实现功能

- EdgeGateway异步框架
- GNNAggregator基础框架（聚合逻辑TODO）
- GatewayManager框架（主备选举TODO）
- Coordinator节点管理框架
- Monitor状态监控框架
- YAML配置管理

## 潜在问题/风险

1. **GNN聚合逻辑未实现** - `gn_aggregator.py:41` 有TODO
2. **主备选举未实现** - `gateway_manager.py:24` 有TODO，需实现Raft/Paxos
3. **ESP32通信未实现** - Coordinator无实际通信机制
4. **无实际网络传输层** - 代码缺少socket/MQTT/WebSocket等通信实现
5. **无持久化** - 状态存储、故障恢复未实现
6. **测试覆盖缺失** - 仅有空`__init__.py`
