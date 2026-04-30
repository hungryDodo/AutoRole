# 项目探索发现

## 项目根目录结构
```
swarm_research/
├── argos_sim/          # ARGoS仿真框架
├── edge_gateway/       # 边缘网关
├── esp32_firmware/    # ESP32固件
├── datasets/          # 数据集
├── llms/              # LLM模型
├── python_sim/        # Python仿真
├── swarm_firmware/    # 集群固件
├── integration_tests/ # 集成测试
├── Dockerfile
├── docker-compose.yml
└── .env
```

## 待探索详情（Agent任务分配）
- Agent-1: 仿真系统 (argos_sim, python_sim)
- Agent-2: 硬件固件 (esp32_firmware, swarm_firmware)
- Agent-3: 边缘网关 (edge_gateway)
- Agent-4: LLM与数据 (llms, datasets)
- Agent-5: 集成测试与部署 (integration_tests, docker-compose)
