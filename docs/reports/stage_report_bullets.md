<!-- Consistency Check: PASS
- All numbers cited from worklog (docs/planning/status_report_worklog.md)
- MHEALTH INVALIDATED note included
- QEMU PARTIAL noted
- ESP-IDF build success (not radio validation)
- Binary size 165,712 bytes (0x28750) from current build; Phase 3.4 had 164,080 bytes (0x280F0)
-->

# SwarmSense 阶段汇报 — PPT 要点

- 项目目标：在 ESP32-S3 MCU 蜂群上实现通信预算感知的分布式 TinyML HAR，核心挑战是极低无线通信下的准确率竞争

- 关键方法：margin_router_v2_t0.3 — 节点仅传输 12 字节元数据（label + confidence + margin），路由器选择 margin 最大的专家节点

- 通信压缩效果：3 节点组 36 字节/窗口 vs 156 字节全 logits，节省 76.9%

- PAMAP2 结果：margin_router_v2_t0.3 F1=0.8513（std=0.032），Oracle gap +11.3 pp

- MHEALTH 结果：margin_router_v2_t0.3 F1=0.7695（std=0.014），Oracle gap +16.5 pp；**Phase 2.18b-2.18d 旧结果 INVALIDATED（label 列解析 bug）**

- 跨数据集结论：margin_router_v2 比 calibrated_confidence_router 更稳健；后者在 MHEALTH 上劣于 no_comm

- ESP-IDF 编译成功，二进制 165,712 字节，1MB 分区约 84% 空闲

- QEMU 部分可用：Flash 镜像生成正常，UART monitor 因环境无 TTY 无法运行（环境约束，非代码故障）

- Python 测试：335 passed, 2 skipped，compileall PASS

- Phase 3.0 状态矛盾：自报告 IN PROGRESS，但验证清单未勾选，需裁决

- 下一步（Phase 3.6）：真实硬件 ESP-NOW 双节点测试，需 2 块 ESP32-S3 开发板
