<!-- Consistency Check: PASS
- All numbers cited from worklog (docs/planning/status_report_worklog.md)
- MHEALTH old results (Phase 2.18b-2.18d) clearly marked INVALIDATED
- Phase 3.0 marked INCOMPLETE
- QEMU marked as PARTIAL (environment constraint)
- ESP-IDF build marked as SUCCESS (build only, not radio validation)
- Binary size: 165,712 bytes (0x28750) from current build; Phase 3.4 had 164,080 bytes (0x280F0)
-->

# SwarmSense 阶段进展简报
**日期:** 2026-04-29

---

## 当前一句话进展

路由器（margin_router_v2_t0.3）已在 MHEALTH 和 PAMAP2 上验证有效，通信压缩 77%（12 字节/节点 vs 156 字节全 logits），定点 C 代码已导出并在 ESP32-S3 ESP-IDF 编译成功（165 KB）；真实 ESP-NOW 无线测试待硬件。

---

## 三个关键结果

1. **margin_router_v2_t0.3 是最稳健的路由器** — MHEALTH 上 F1=0.7695（+4.1 pp vs no_comm），PAMAP2 上 F1=0.8513（std=0.032）；calibrated_confidence_router 在 MHEALTH 上实际劣于 no_comm（-0.2 pp）

2. **MHEALTH 旧结果 INVALIDATED** — Phase 2.18b-2.18d 所有 MHEALTH 结果因 label 列解析 bug（读取 column 0 而非最后一列）不可信；Phase 2.18f 已更正

3. **Oracle gap 16-18 pp** — 最优节点选择 vs 本地推理的差距说明节点专业化效果真实存在，但仍有大幅提升空间

---

## 三个系统产出

1. **ESP-IDF 定点路由器组件**（swarmsense_router）— 编译成功，二进制 165,712 字节，1MB 分区约 84% 空闲

2. **任务流水线冒烟测试通过** — mock 传输 + 路由器选择 + 协议编解码端到端 PASS（36 字节输出）

3. **Python 测试套件 335 passed, 2 skipped** — compileall PASS，跨 Phase 2.16/2.17/2.18f/3.4/3.5 累积测试

---

## 三个风险

1. **Phase 3.0 状态矛盾** — 自报告 IN PROGRESS，但后续阶段已在其上构建；需确认验证清单是否实际完成

2. **QEMU monitor 无法自动化** — 环境无 TTY，UART 输出无法捕获；Flash 镜像生成正常，问题为环境约束非代码故障

3. **ESP-IDF 编译成功 ≠ ESP-NOW 无线验证** — 真实无线电传输、延迟、包丢失行为尚未在真实硬件测试

---

## 下一步计划

**短期：** 完成 Phase 3.0 验证清单；Phase 3.6 真实硬件 ESP-NOW 双节点测试（需 2 块 ESP32-S3）

**中期：** 替换 swarmsense_model 桩为真实 TFLM/ESP-NN 推理；真实板级 latency/heap profiling

**长期：** 电池/能量采集 MCU 部署；论文写作

---

**需要决策/资源：** 2 块 ESP32-S3 开发板（Phase 3.6）；Phase 3.0 状态裁决；experiments/ 目录是否纳入 git 跟踪
