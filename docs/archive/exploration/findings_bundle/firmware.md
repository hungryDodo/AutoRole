# 硬件固件探索发现

## 目录结构

### esp32_firmware/
```
esp32_firmware/
├── CMakeLists.txt              # ESP-IDF 项目配置
├── partitions.csv              # 分区表 (4MB Flash)
├── sdkconfig.defaults          # ESP32-S3 默认配置
├── main/
│   ├── CMakeLists.txt          # 组件注册
│   ├── config.h                # 配置宏定义
│   ├── esp32_firmware.ino.cpp  # 主入口 (Arduino 风格)
│   ├── gateway_client.h        # 网关客户端接口
│   ├── message_protocol.h/cpp  # 消息协议 (HMAC-SHA256)
│   ├── wifi_mesh.h/cpp         # WiFi Mesh 封装
│   ├── voter_model.h/cpp       # Voter Model 实现
│   ├── hmac_auth.h/c           # HMAC 认证
│   ├── rate_limiter.h/c        # 令牌桶限速
│   └── reputation.h/c          # 信誉系统
└── tests/
    ├── voter_model_test.c      # Unity 测试
    ├── wifi_mesh_test.c
    └── hmac_auth_test.c
```

### swarm_firmware/
```
swarm_firmware/
├── esp32s3/                    # ESP32-S3 原生 ESP-IDF 版本
│   ├── CMakeLists.txt
│   ├── partitions.csv
│   ├── sdkconfig.defaults
│   ├── components/
│   │   ├── swarm_core/         # 平台无关核心算法
│   │   │   └── swarm_core.h/c  # Voter Model, Response Threshold, Token Bucket, Reputation, HMAC
│   │   └── hal_esp32s3/         # ESP32-S3 硬件抽象层
│   │       └── hal_esp32s3.h/c
│   └── main/
│       └── esp32s3_main.c      # FreeRTOS 双核任务
└── host_sim/                   # Linux 主机仿真
    ├── CMakeLists.txt
    ├── main/
    │   ├── host_sim_main.c     # Linux 仿真入口
    │   ├── esp32s3_main.c      # ESP32 模拟入口
    │   ├── hal_host_mock.h/c   # 模拟 HAL
    │   ├── swarm_core.h/c      # 平台无关核心
    │   └── test/               # 单元测试
    └── build/                   # 编译产物
```

## ESP32固件架构

### 双核任务设计
- **Core 0**: WiFi Mesh + Voter 决策 + 消息收发
- **Core 1**: NN 推理 (TFLite Micro 占位)

### 消息协议
```c
struct Message {
    uint16_t msg_id;      // 消息 ID
    uint32_t timestamp;    // 时间戳
    uint16_t sender_id;    // 发送者 ID
    uint8_t type;          // MSG_VOTE(0x01), MSG_HEARTBEAT(0x02), MSG_TASK_ASSIGN(0x03), MSG_GOSSIP(0x04)
    uint8_t opinion;       // Voter 决策 (0/1)
    uint8_t mac[32];      // HMAC-SHA256 认证
};
```

### 核心组件
1. **VoterModel**: 多数投票模型，阈值 [0.2, 0.8]，支持 NN 动态调整
2. **HMACAuth**: mbedtls HMAC-SHA256 消息认证
3. **RateLimiter**: 令牌桶限速 (50 tokens, 20/sec)
4. **Reputation**: 信誉权重 (deviation_count: 0-2→1.0, 3-5→0.5, >5→0.0)
5. **WiFiMesh**: ESP-MESH 封装 (Channel 6, Prefix "ESP32_SWARM")

### 配置参数
- `CONFIG_VOTE_THRESHOLD = 5` (esp32_firmware) / `0.3f` (swarm_firmware)
- `CONFIG_VOTE_INTERVAL_MS = 100`
- `CONFIG_NN_INTERVAL_MS = 500`

## 集群固件

### swarm_core (平台无关算法库)
- **Voter Model**: 接受投票，多数决策，阈值自适应
- **Response Threshold Model**: 刺激-响应模型
- **Token Bucket**: 简单限速
- **Reputation System**: 基于偏离次数的信誉计算
- **HMAC-SHA256**: 消息签名验证

### 双层架构
1. **swarm_core**: 纯 C 平台无关算法
2. **hal_esp32s3 / hal_host_mock**: 平台特定硬件抽象

### Host 仿真模式
- 支持 Linux 原生编译运行
- 消息通过内存缓冲区模拟 Mesh 广播
- 可注入消息进行测试

## 关键文件清单

| 文件 | 作用 |
|------|------|
| `esp32_firmware/main/esp32_firmware.ino.cpp` | ESP32 主入口，双核任务初始化 |
| `esp32_firmware/main/message_protocol.cpp` | 消息编解码 + HMAC |
| `esp32_firmware/main/voter_model.cpp` | Voter 投票模型 |
| `esp32_firmware/main/wifi_mesh.cpp` | WiFi Mesh 封装 |
| `swarm_firmware/esp32s3/components/swarm_core/swarm_core.c` | 平台无关核心算法 |
| `swarm_firmware/esp32s3/components/hal_esp32s3/hal_esp32s3.c` | ESP32-S3 HAL 实现 |
| `swarm_firmware/host_sim/main/host_sim_main.c` | Linux 仿真入口 |

## 已实现功能

- [x] Voter Model 多数投票共识
- [x] HMAC-SHA256 消息认证
- [x] 令牌桶限速器
- [x] 简化信誉系统
- [x] WiFi Mesh 网络通信 (ESP-MESH)
- [x] 双核并行处理 (Voter + NN)
- [x] NN 推理动态阈值调整 (占位)
- [x] Linux Host 仿真模式
- [x] 单元测试 (Unity framework)

## 潜在问题/风险

1. **HMAC 签名缺陷** (`hmac_auth.c:24`): `const_cast<Message&>(msg).mac = msgCopy.mac;` 直接赋值指针而非内存拷贝
2. **swarm_core HMAC 是占位符** (`swarm_core.c:138`): `memset(mac_out, 0, 32);` 未实现真正计算
3. **WiFi Mesh 是模拟实现** (`wifi_mesh.cpp`): 使用静态缓冲区模拟，非真实 ESP-MESH
4. **HAL 函数占位符** (`hal_esp32s3.c`): `esp_mesh_get_node_id()` 等调用但无 ESP-IDF 初始化
5. **NN 推理未实现**: `esp32_nn_inference()` 和 `collectSensorData()` 是空接口
6. **node_id 循环依赖**: `esp32_firmware.ino.cpp` 使用 `nodeId` 但未在 `config.h` 定义
7. **Host 仿真消息缓冲区**: 静态 `s_msg_buffer` 跨测试残留 (见 `wifi_mesh.cpp:8` 注释)
