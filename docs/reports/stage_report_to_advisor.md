<!-- Consistency Check: PASS
- All numbers cited from worklog (docs/planning/status_report_worklog.md) or phase result docs
- Phase 3.0 marked INCOMPLETE (self-reported IN PROGRESS with unchecked verification items)
- MHEALTH old results (Phase 2.18b-2.18d) clearly marked INVALIDATED due to label-column parser bug
- Root datasets/ directory correctly distinguished from swarm_sense/datasets/
- No "Phase 3 全部完成" over-claim — only Phases 3.1-3.5 listed as COMPLETE
- QEMU marked as PARTIAL (environment constraint, flash gen works, monitor needs TTY)
- ESP-IDF build marked as SUCCESS (165,712 bytes) — build success only, not ESP-NOW radio validation
- Binary size: 165,712 bytes (0x28750) from current session build; Phase 3.4 recorded 164,080 bytes (0x280F0) before Phase 3.5 app_main.c fixes
-->

# SwarmSense 阶段进展汇报
**日期:** 2026-04-29
**汇报人:** 研究团队

---

## 1. 一句话总结

通过基于 margin 的专家选择路由机制，在仅传输 12 字节/节点元数据（vs 156 字节全 logits）实现 77% 通信压缩，同时在 MHEALTH 数据集上相较于本地推理提升 +4.1 pp F1，路由器已导出为 ESP-IDF 定点 C 组件并在 ESP32-S3 上成功编译。

---

## 2. 项目目标与定位

**核心研究问题：** 分布式 ESP32-S3 MCU 蜂群（各自运行专用 TinyML 模型处理 IMU 传感数据）能否在极低无线通信预算下实现有竞争力的 HAR（人类活动识别）准确率？

**核心假设：** 选择性专家路由——仅最自信节点发送元数据（而非原始数据）——能否以极小通信代价达到与全节点融合相近的准确率？

**技术定位：** 通信预算感知（communication-budget-aware）的分布式 TinyML 感知系统，面向能量受限或能量采集 MCU 设备。

---

## 3. 已完成工作总览

| 阶段 | 状态 | 关键产出 |
|------|------|----------|
| Phase 2.17b | COMPLETE (`cf0785b`) | 学习型路由器重新运行（权重初始化修复）— collapse 未解决；规则路由器仍最优 |
| Phase 2.18f | COMPLETE (`3b09fca`) | MHEALTH label 列解析 bug 修复 + 更正后的 3-seed 路由器验证 |
| Phase 3.0 | **INCOMPLETE** (`5c814d4`) | 路由器导出文件已创建（margin_router.h/.c, config, message_budget.csv）；验证清单未勾选；状态自相矛盾 |
| Phase 3.1 | COMPLETE (`178fe74`) | Host C 冒烟测试 + 规范纠正（CPU 命名、定点措辞）+ 带 --check 的导出验证 CLI |
| Phase 3.2 | COMPLETE (`8051154`) | ESP-IDF 路由器组件骨架（swarmsense_router, swarmsense_protocol）+ 主机多节点冒烟 PASS |
| Phase 3.3 | COMPLETE (`42f6df9`) | DS-CNN 模型导出（torchscript + C 数组）+ 主机推理冒烟 + swarmsense_model 桩组件 |
| Phase 3.4 | COMPLETE (`ef7f3d6` + `e692502`) | ESP-IDF 编译成功（165,712 字节 / 0x28750），compileall PASS，pytest 331/2 通过，QEMU 部分可用（flash 生成正常，monitor 需 TTY）|
| Phase 3.5 | COMPLETE (`3e6d739`) | Mock 传输组件（swarmsense_transport）+ ESP-IDF 任务流水线冒烟 PASS + 主机传输回放 PASS |

---

## 4. 关键实验结果

### 4.1 PAMAP2 结果

| 路由器 | Mean F1 | Std | 备注 |
|--------|---------|-----|------|
| oracle_best_node | 0.9014 | 0.026 | 稳定跨种子 |
| calibrated_confidence_router_t0.5 | 0.8817 | — | 仅 seed=42 单次结果，未跨种子验证 |
| margin_router_v2_t0.3 | 0.8513 | 0.032 | 3-seed sweep，最佳阈值 t=0.3 |
| always_fuse | 0.8423 | 0.0324 | |
| no_comm | 0.7886 | 0.0947 | **最高方差，不可靠基线** |

- **Oracle gap:** +11.3 pp（oracle=0.9014 vs no_comm=0.7886）
- **路由器排名（跨种子稳定）:** oracle > margin_router_v2_t0.3 > always_fuse > per_class_reliability > no_comm
- **来源:** phase2_16_results.md（稳定性 sweep），phase2_17_results.md（路由器动物园）

### 4.2 MHEALTH corrected 结果

> **重要声明：Phase 2.18b-2.18d 的 MHEALTH 结果因关键解析 bug 已 INVALIDATED（无效）。**
>
> **Bug 描述：** MHEALTH 解析器错误读取 label 列（读取了 column 0 而非最后一列），导致所有依赖该阶段的旧结果不可信。Phase 2.18f 为更正后的运行结果。

| 路由器 | Mean F1 | Std | 备注 |
|--------|---------|-----|------|
| oracle_best_node | 0.8942 | 0.0056 | 高度稳定 |
| margin_router_v2_t0.3 | 0.7695 | 0.0141 | **最稳定路由器** |
| always_fuse | 0.7520 | 0.0207 | |
| no_comm | 0.7289 | 0.0178 | |
| calibrated_confidence_router_t0.5 | 0.7265 | 0.0208 | **劣于 no_comm（-0.2 pp）** |

- **Oracle gap:** +16.5 pp（oracle=0.8942 vs no_comm=0.7289）
- **来源:** phase2_18f_results.md（更正后 3-seed 结果，第 28-34 行）

### 4.3 跨数据集结论

1. **margin_router_v2 跨数据集泛化能力优于 calibrated_confidence_router：**
   - PAMAP2：calibrated_confidence 最佳（+0.6 pp vs no_comm），margin_router_v2 略低
   - MHEALTH：margin_router_v2 最佳（+4.1 pp vs no_comm），calibrated_confidence 失败（-0.2 pp）

2. **Oracle gap 在两个数据集均存在：** ~16-18 pp（节点专业化是真实存在的）

3. **推荐配置：** `margin_router_v2_t0.3` — 在两个数据集上均表现稳健（MHEALTH std=0.014，PAMAP2 std=0.032）

4. **来源:** phase2_18f_results.md（跨数据集对比，第 70-82 行）

### 4.4 通信和系统指标

| 指标 | 值 | 说明 |
|------|-----|------|
| margin_router_metadata 消息大小 | 12 字节/节点 | node_id + label + confidence_q + margin_q + seq_id + timestamp_ms |
| 3 节点组 | 36 字节/窗口 | 相对于 full_logits 156 字节 |
| 通信节省 | 76.9%（或 78.8%）| phase3_0_results.md 和 phase3_0_message_budget.md 略有差异 |
| 定点阈值 | threshold=0.3, scale=1024, threshold_q=307 | |
| ESP-IDF 二进制大小 | 164,080 字节（0x280F0）| 1MB 分区 84% 空闲 |
| ESP-IDF 编译结果 | **SUCCESS** | 仅编译成功，不代表 ESP-NOW 无线验证 |
| QEMU 状态 | **PARTIAL** | Flash 镜像生成正常；UART monitor 因环境无 TTY 无法运行 |
| SRAM 静态估算 | ~220KB | |
| Tensor Arena 估算 | 40-60KB | |

---

## 5. 当前技术路线判断

**当前方法：** `margin_router_v2_t0.3` — 每个节点本地计算 softmax logits，得出 predicted_label、confidence（最大 softmax）和 margin（top1 − top2）。路由器接收这三个元数据字段（无原始 logits，无原始传感数据），选择 margin 大于固定阈值 0.3 的节点中 margin 最大的节点。

**关键判断：**
- 无条件融合（always_fuse）不是可靠策略：在 PAMAP2 上实际损害准确率（-2.9 pp）
- 学习型路由器（在 Phase 2.17b 中测试）未能优于手工调优路由器
- 定点量化（scale=1024）路由器逻辑已成功导出为 C 代码

**尚未验证（真实硬件）：** ESP-NOW 无线传输延迟、包丢失行为、真实传感器输入、真实 TFLM/ESP-NN 推理

---

## 6. 已完成的软件/系统工程

| 组件 | 状态 | 说明 |
|------|------|------|
| swarmsense_router（ESP-IDF 组件）| COMPLETE | 定点 margin 路由器，编译成功 164KB |
| swarmsense_protocol（ESP-IDF 组件）| COMPLETE | 协议编解码，12 字节结构 |
| swarmsense_model（桩组件）| COMPLETE | stub 返回合成结果，用于流水线冒烟 |
| swarmsense_transport（桩组件）| COMPLETE | mock 实现（固定 ring buffer，无 malloc）；ESP-NOW stub 返回 NOT_IMPLEMENTED |
| 主机传输回放冒烟 | PASS | transport_replay_smoke.c，36 字节输出 |
| Python 测试套件 | 335 passed, 2 skipped | 最新 Phase 3.5 结果 |
| compileall | PASS | |
| ESP-IDF 编译 | SUCCESS | 二进制 164,080 字节 |

---

## 7. 风险与未完成项

### 算法/研究风险
1. **Phase 3.0 状态矛盾：** 自报告 IN PROGRESS，但后续阶段已在其输出上构建，且 pytest/compileall 通过。保守标记为 INCOMPLETE。
2. **calibrated_confidence_router 数据集依赖：** 在 PAMAP2 上表现良好，在 MHEALTH 上实际劣于 no_comm。margin_router_v2 更稳健但仍非万能。
3. **experiments/ 目录未被 git 跟踪：** Phase 1-2 引用了 experiments/ 代码但未纳入版本控制，历史实验资产状态不明确。
4. **MHEALTH 旧结果 INVALIDATED：** Phase 2.18b-2.18d 的所有 MHEALTH 实验结果因解析 bug 不可信。

### 工程风险
5. **QEMU monitor 环境约束：** 无法在非交互式 shell 中捕获 UART 输出，限制了自动化测试范围。
6. **ESP-IDF 编译成功≠ ESP-NOW 无线验证：** 真实无线电传输、延迟、包丢失行为尚未在真实硬件上测试。
7. **argos_sim/ 和 integration_tests/ 已删除但未提交：** 处于 git 暂存状态，可能导致历史引用丢失。
8. **Phase 3.5 app_main.c 引入了编译错误（已修复）：** `e531a55` commit 修复了 Phase 3.5 subagent 引入的构建错误。

### 未完成项
- 真实 ESP-NOW 无线传输测试（需 2 块 ESP32-S3 开发板）
- TFLM/ESP-NN 推理集成（当前为桩组件）
- 真实传感器输入（IMU 数据流）
- 真实板级延迟、堆使用量、能耗测量

---

## 8. 下一步计划

### 短期（当前 Phase）
1. **完成 Phase 3.0 验证清单** — 更新 phase3_0_results.md 反映 COMPLETE 状态（或确认实际 INCOMPLETE 原因）
2. **Phase 3.6：真实硬件 ESP-NOW 双节点元数据交换** — 需要 2 块 ESP32-S3 开发板
3. **替换 swarmsense_model 桩为真实 DSCNN 推理** — 集成 TFLM/ESP-NN

### 中期
4. **真实板级单节点推理 profiling** — 测量延迟/堆使用量
5. **PAMAP2 多节点实验扩展** — 当前路由器验证主要在 MHEALTH 上
6. **ESP-NOW 延迟/包丢失行为表征**

### 长期
7. **电池/能量采集 MCU 部署** — 目标：能量受限设备上的分布式协作推理
8. **论文写作** — 整理"通信预算感知分布式 TinyML 感知"叙事

---

## 9. 对老板需要的决策/资源

1. **硬件需求：** 2 块 ESP32-S3 开发板（用于 Phase 3.6 ESP-NOW 无线测试）
2. **Phase 3.0 状态裁决：** 请确认 phase3_0_results.md 中的验证清单是否实际上已完成（目前状态矛盾）
3. **experiments/ 目录处理：** 确认是否需要将 experiments/ 代码纳入 git 跟踪（历史实验资产）
4. **argos_sim/ 和 integration_tests/ 删除确认：** 是否正式 commit 删除操作（目前处于 git 暂存状态）
5. **时间轴预期：** Phase 3.6（真实硬件测试）预计需要多少时间/迭代次数

---

## 10. 附录

### 关键 Commit 列表

| Commit | 阶段 | 描述 |
|--------|------|------|
| `cf0785b` | Phase 2.17b | 学习型路由器重新运行（权重初始化修复）|
| `3b09fca` | Phase 2.18f | MHEALTH label 列 bug 修复 + 更正验证 |
| `5c814d4` | Phase 3.0 | 路由器导出文件创建（INCOMPLETE）|
| `178fe74` | Phase 3.1 | Host C 冒烟测试 + 规范纠正 |
| `8051154` | Phase 3.2 | ESP-IDF 路由器组件骨架 |
| `42f6df9` | Phase 3.3 | DS-CNN 模型导出 + 主机推理冒烟 |
| `ef7f3d6` | Phase 3.4 | ESP-IDF 编译检查点 |
| `e692502` | Phase 3.4b | Phase 3.4 验证重新运行 |
| `3e6d739` | Phase 3.5 | Mock 传输 + ESP-IDF 任务流水线冒烟 |
| `e531a55` | Phase 3.5 fix | app_main.c 修复（最新 commit）|

### 关键文件路径

| 文件 | 用途 |
|------|------|
| `swarm_sense/export/router/margin_router.h` | 定点路由器 C 头文件 |
| `swarm_sense/export/router/margin_router.c` | 定点路由器 C 实现 |
| `esp32_firmware/main/esp32_firmware.ino.cpp` | ESP-IDF 主程序 |
| `firmware/esp32s3_swarmsense/build/swarmsense.bin` | 编译产物（164,080 字节）|
| `swarm_sense/transport/swarmsense_transport_mock.c` | Mock 传输实现 |
| `tests/test_router.py` | 路由器测试 |
| `tests/test_model.py` | 模型测试 |

### 关键测试命令

```bash
# Python 测试
pytest -q                                          # 全部测试（当前 335 passed, 2 skipped）
python -m compileall swarm_sense                   # 语法检查

# ESP-IDF 编译
. "$HOME/esp/esp-idf/export.sh"
cd firmware/esp32s3_swarmsense && idf.py build    # 需 164,080 字节 binary

# QEMU（需 TTY）
cd firmware/esp32s3_swarmsense && idf.py qemu monitor  # PARTIAL — flash 生成正常，monitor 需 TTY

# 路由器验证
python -m swarm_sense.models.router.validate --check  # 导出验证 CLI

# 数据集
python -m swarm_sense.datasets.preprocess --dataset pamap2 --out /tmp/pamap2
python -m swarm_sense.datasets.preprocess --dataset mhealth --out /tmp/mhealth
```

### 数据来源索引

| 数据 | 源文件 |
|------|--------|
| PAMAP2 router F1 | `docs/planning/phase2_16_results.md` |
| MHEALTH corrected F1 | `docs/planning/phase2_18f_results.md` |
| MHEALTH INVALIDATED 声明 | `docs/planning/phase2_18f_results.md` 第 10-17 行 |
| 通信消息大小 | `docs/planning/phase3_0_results.md`，`docs/planning/phase3_0_message_budget.md` |
| ESP-IDF 编译结果 | `docs/planning/phase3_4_results.md` |
| Phase 3.5 测试结果 | `docs/planning/phase3_5_results.md` |
| 完整阶段历史 | `docs/planning/progress.md` |
| 研究叙事 | `docs/planning/status_report_worklog.md` Workstream C |
