# 架构重构前的失败与根因教训

## 范围、证据等级与阅读方式

清理前的 [实验索引](../EXPERIMENT_INDEX.jsonl) 有 752 条记录。按 `lifecycle` 计，397 条 completed、166 条 development、156 条 closed、7 条 failed，其余 26 条为其他状态。执行完成也可能否定假设。下文覆盖全部 7 条显式失败、部分完成的下载，以及会改变下一版架构或评估的代表性正负结果。看板可按原始状态、编号和摘要逐项检索，按名称生成的复核提示只用于导航。

本轮逐字节校验了索引关联的本地文件哈希，包含新增的第 753 条工程基准。标明结果路径的代表性条目另核对了数值含义。标作 legacy 或仅给出行号的段落据原索引摘要，未独立重跑。升降方向都相对本行对照。论文用于说明可检验的原因与方法局限，具体故障以日志、代码和回归为准。另见[修复记录](bug_review.md)、[新研究问题](research_focus.md)和[性能证据](host_performance.md)。

## 按失败发生的阶段拆分

下表行号从 1 起，固定在 `a77e898d` 的索引，字段为 `id, lifecycle, status, summary, raw_result`。可用 `git show a77e898d:EXPERIMENT_INDEX.jsonl | sed -n '485p'` 定位。

|行号与阶段|直接原因和后果|下次如何区分|
|---|---|---|
|472 · EPA 年度拟合|合成门通过，但有节点在一至八月有效记录不足 48 条。原始输入可读，拟合支持量不足。|先按节点、时段和切分核验有效样本数。不能根据结果临时换节点。|
|484 · EPA 夹具|合成轨迹填入不在允许集中的 `deployment='synthetic'`，加载数据前被拒绝。|让合成数据走正式构造器，保留非法枚举负例。|
|485 · EPA 落盘|首个 Philadelphia K2 单元算完，未选或缺失格含 NaN，严格 JSON 拒绝，未交付完整单元。|缺失写 null，另存尝试掩码。把严格序列化和回读纳入合成门。|
|557、563、564 · LOCATA 资源|内存压力预检拒绝，停在输入之前。557 的打开标志描述阶段意图。|将请求、实际打开、读取字节与评分分别记录。恢复使用已完成前缀和新输出名，拒绝运行不能计入模型失败率。|
|560 · LOCATA 启动|输出父目录缺失，路径检查在资源检查和读输入前终止。|独立检查目标路径，保留失败记录，创建目录后用原参数重启。|
|514 · 语音下载，单列 partial|288 个预选训练片段仅 218 个验证通过，TLS 意外 EOF，缺 70 个。未跑学习曲线。|传输故障没有给出模型效果或缺失随机性的证据。固定成员身份，禁止以恰好下载成功的子集替换。|

这些故障涉及不同证据层级。[Pillai 等](https://www.usenix.org/conference/osdi14/technical-sessions/presentation/pillai)说明持久化假设需要单独测试，不能据此将 JSON 类型错误归因于磁盘。[Kapoor 与 Narayanan](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856/)分析数据泄漏和评估分布失配的危害，支持在选择模型前固定群体与切分。资源压力和 TLS 中断的更深层原因没有足够观测。

每项分为：

* **直接证据**：已发生且由冻结产物支持的事实；
* **待验证解释**：能指导设计、但尚不能当作跨环境因果结论的解释；
* **可证伪预测**：重构后应预注册并可失败的检验。

这一区分尤其重要：仿真几何、逻辑 slot、公开 PRR 或离线合成响应，均不能替代
实测无线电、能量、端到端时延或独立确认。低功耗链路本身有时变性和反向链路相关
性，不能从静态/聚合率外推（[Cerpa 等，2005](https://escholarship.org/uc/item/0sh9338g)）。

**上界的术语约束。** “chance/oracle upper bound”只在 oracle 的动作集是候选合法
策略的可执行动作集的超集、其评价工作/预算仍被计入、且 oracle 仅额外获得结果或
未来信息时，才是候选机制的条件上界；它不自动是整项任务、其他模型或其他通信协议
的上界。若 oracle 改变了可用动作、未付成本、或利用了训练/评估标签，本文只称
“hindsight/特权诊断”，不以它断言方法失败的根因。

## 有决策价值的历史失败与修正

|路线与索引证据|直接证据（含数值与方向）|待验证解释 → 可证伪预测|架构/工程教训|
|---|---|---|---|
|早期板端时序：`autorole_runtime_cadence_one_board_hil_v1`（legacy，原始载荷已封存）|两次物理 node-2 回放都在 tick 1 失败：64 MHz 计数对应 release 早于计划 **97.78090625 ms**，超过冻结的 25 ms 门；3704 B ledger 也不等于预期 3700 B。|很可能是时钟/周期换算或启动相位契约，而非无线协议。→ 在任何多板/无线试验前，同一固件的 GPIO/硬件计时必须在冷启动与复位后均通过相位门和字节账本。|把“时钟域、单位、启动条件、ledger 长度”变成启动即 fail-stop 的接口契约；不要以串口日志替代时序证据。FlockLab 的原始论文也指出 printf 会扰动时序，且应将逻辑事件与功耗/时间同步观测（[Lim 等，2013](https://pub.tik.ee.ethz.ch/people/rlim/LFZWSB2013.pdf)）。|
|早期调试/构建：`autorole_fixed_k2_five_board_full_fan_in_ble_hil_v1`、`..._v2`（legacy）|v1 在独立静态 preflight 因 build manifest 的 size-bound 行未以 `size=True` 解析而关闭，未触板；v2 两次均在 node 3 SWD/DAP（3.300 V、未发现 nRF52840 AHB-AP）失败，未进入串口或 BLE。|失败位于实验前置条件，不能归因于 K=2、BLE 或策略。→ 未来每次硬件批次若 manifest/schema/SWD 健康检查不全绿，应产生“无策略结果”的失败记录，而不是消耗科学 run。|分离 **工件有效性 → flash/debug 健康 → 时序 → 协议/任务** 四道门；每道门给出不允许解释的失败类别。现代测试床确实把本机调试、精确时序与功耗测量视作不同能力，不能互相代替（[Trüb 等，2020](https://openreview.net/pdf?id=H6a78knAFnY)）。|
|合成空间/仿真：`indoor-fire-spatial-oracle-gate-v1-20260809`；`causal-token-bucket-dagger-v1-random-n20-h3-20260825`|前者的 target-aware dynamic-K 空间上界未过冻结门，后者计划 token 仍在 6,362 内、但 retry 后实际 TX 约 **7,290**，无可行轮次，验证集未打开。|几何相关性不等于可用无线拓扑；“计划动作预算”也不等于真实执行预算。→ 用实际尝试、重传、接收/监听和队列占用计费后，若候选仍胜过共享动作的静态对照，才值得进入原生试验。|模拟器只应生成可审计反例和预算压力测试；成本 API 必须从执行事件生成，禁止由意图/调度表推断。适应性采样文献也把数据采集与通信共同视为能耗来源，而非只扣发送次数（[Alippi 等，2010](https://alippi.faculty.polimi.it/paper/An%20Adaptive%20Sampling%20Algorithm%20for%20Effective%20Energy%20Management%20in%20Wireless%20Sensor%20Networks%20With%20Energy-Hungry%20Sensors.pdf)）。|
|真实 HAR：`autorole-p1r-opportunity-pair-interaction-replay-20260901`，`outputs/p1r_opportunity/opportunity_pair_interaction_replay_20260901T152401Z.json`|冻结的二维对称双线性 selector 比 exact train-static **差 2.3889%**（0.043603 vs 0.042586），12 次均未赢、6 folds 均未赢，只恢复非法 oracle headroom 16.12% 中的 **−14.82%**；S3/S4、硬件、sweep 均未开。|不是“再调参”即可挽救的证据；该非加性交互在合法局部输入上没有可提取价值。→ 新状态/角色机制必须先以 train-only、共享 split 证明对静态基线的正增益，并单列 oracle 与合法观测差。|架构不要默认增加交互/记忆会产生价值；把信息可得性、训练选择和对照容量锁在同一契约，oracle 仅用于上限诊断。|
|空间故障恢复：`autorole-p1r-task-b-fault-recovery-validation-20260901`、`...fault-label-oracle-20260901`，`outputs/p1r_task_b/p1r_task_b_validation_20260901T0715Z/result.json`|相同 K=4 下 persistent fault-belief replacement 对完整参考在 Intel/Freiburg 分别 **−12.76%/−72.65%**；直接控制在 Intel +10.35% 但越过 recovery/excess-loss guard、在 Freiburg −9.65%。更强的非法当前 fault-label oracle 也只得 **+0.21%**（Intel，区间过零）和 **+4.89%**（Freiburg，低于 5% 门）。|该任务的可行动机会不足或跨源不稳定，比“belief 状态不够复杂”更符合现有证据。→ 新任务先跑同策略的特权当前状态上限；若仍不过跨源门，不进入学习器、角色或现场实现。|将 *oracle opportunity gate* 置于架构投入之前；匹配的 recovery、尾损失和跨源门必须与平均任务分数同等硬。|
|现场包/多跳：`autorole-p1r-flocklab-native-burst-feedback-ceiling-v1-20260903`，`outputs/p1r_flocklab/flocklab_native_burst_feedback_ceiling_v1.json`|精确非因果 top-6 oracle 相对静态 top-6 仅 **+4.0620%**（0.277293→0.266029），6 个时间块仅 2 个达 5%；最佳因果 lease 仅 **+0.0525%**，区间 −0.5176%～0.8153%，却有约 96.81 次责任切换（静态 6）、至少 1,572.93 次成功 ACK 链路传输/测试相位。K2−K1 在 627,432 单元为零。|这里是静态源饱和/任务机会不足，不是 selector 容量瓶颈；ACK 假设仍是乐观逻辑反馈。→ 只有当原生日志显示事件/故障确实改变“谁的信息量高”且 causal upper bound 越过门，才恢复动态接收者分配。|保留 static top-6、always-K2、选择性重传为网络对照；动态分配需要付费的反向反馈、切换和监听账本。测试床可支持受控可重复验证，但不是对现实争用/能耗的自动外推（[Trüb 等，2020](https://openreview.net/pdf?id=H6a78knAFnY)）。|
|现场数据完整性：`flocklab-selected-route-local-feedback-august2019-20260825`、`...september2019-20260825`|八月仅 18 个完整 snapshot（门为 73），九月 321 个测试中完整固定 roster 为 0，并有 15,983 空行和 106,667 部分/截断行；两月均在源解析停止，**没有 policy metric**。|这是观测/来源完整性失败，不是策略负效应。→ 以后每一时间段先对 roster、完整包、时间连续性和解析率做 source-admission；失败不得进入效果图或元分析。|数据层输出显式 `ADMISSION_FAILED`，与 0 效果区分；缺失不是沉默，截断不是无事件。|
|室内温湿度：`autorole-p1r-indoor-spatial-patterns-information-access-development-v1-20260904`，`outputs/p1r_indoor/indoor_spatial_patterns_information_access_development_v1.json`|w4 的当前 deadline 优先在 5-min 温度上有 +22.1076%/+15.0478%（两个已消费阶段），但 pre-update 仅 +6.8475%/+4.1053%，最小 sensing 是参考的 **3.077×**；Sample01 绝对 RMSE 仅改善 **0.00745 C**，小于 0.00908 C 的拟合内标准误 proxy，也远小于名义 0.1 C 精度。|收益依赖当前样本的 deadline 分配，不是可预测的慢状态；抽象 minislots 不能证明系统收益。→ 若切到 lagged-only 信息、实测丢包/能耗或 15-min/湿度，候选应明确失败或重做，不能沿用 5-min 当前信息结论。|快路径与慢状态必须在信息时间戳上隔离；同时报告相对分数、绝对量级、最小感知工作和跨任务迁移。|
|房间气候任务上限：`autorole-p1r-room-climate-delta-frontier-audit-v1-20260904`，`outputs/p1r_room_climate/room_climate_delta_frontier_audit_v1.json`|30-s persistent burst 在 A 为 −1.386/−1.011/−0.657% AP、B 为 +2.721/+4.366/+5.071%；16%/25% 还分别多 1,350/1,923 与 6,962/10,898 次 A/B 报告。非法 family oracle 最多 +0.574% A、+8.192% B；数学 AP=1 上限也至多 +1.273% A、+10.635% B，均不足 15% 门。|任务上限而非 burst 调参或模型容量限制。→ 对新任务先报告相同报告数约束下的 oracle、以及 AP=1/任务上限；低于物质门即关闭整族机制。|“模型没有赢”不足以指导重构；把可行动机会、工作相等和任务天花板做成第一阶段交付物。|
|Intel 运输建模：`autorole-p1r-intel-event-load-feedback-frontier-v1-20260904`，`outputs/p1r_intel/intel_event_load_feedback_frontier_v1.json`|5-min 全信息候选虽降低 RMSE **0.3722 C**、全域 +61.4041%，但付费 receipt 使 TX/RX **5.189×**、max-node TX **5.404×**、监听 **8.618×**；相同动作 hash 在两种 outcome tape 下 5-min 相对效应从 +43.92% 变 **−2.75%**（15-min −2.19%→+21.36%）。|聚合 IID PRR 和单种路径结果不足以支撑 horizon 结论；二元 confirmed-age + 每包 receipt 可能由刷新开销主导。→ 至少跨多个 edge-keyed/时间相关 outcome 种子、并用测得或回放的反向链路，候选方向才可稳定。|通信层须把链路、方向、重试、反馈延迟和监听纳入同一可重放时间线；不可用平均 PRR 为整条策略背书。|
|ChirpBox 近期负结果：`autorole-p1r-chirpbox-bounded-rework-v2-20260905`，`outputs/p1r_chirpbox/chirpbox_bounded_rework_v2.json`|fit 内 low-rank 选择看似 +5.41%，在 mechanism-select 仅 +0.077%（区间 −1.079%～1.221%）；因果 K4 sequential analog 比 cyclic AR1 **差 23.270%**，11 blocks 全负，区间 −26.198%～−20.014%。|存在同期变化，不等于变化可由可用历史预测；fit-state 邻域和低秩残差不是其机制。→ 要恢复该路线，必须给出新的、与这两种解释不同的可观测因果变量，并在未开后段上预注册测试。|把“同时可见的 oracle 机会”与“可预测、可执行的机会”分开；禁止以事后最好 reserve 诊断作为准入证据。|
|北京连续场景的正例及其失败门：`autorole-p1r-beijing-pm25-priced-access-frontier-v1-20260904`，`outputs/p1r_beijing/beijing_pm25_priced_access_frontier_v1.json`|共享 AR(1) trigger + 显式 availability/status 虽使 MSE 0.0879288954→0.0606456844（+31.0287% 相对改善），但 missing-status 相对盲目沉默仅 **+2.8816%**，低于预定 5% 贡献门；collision timer 有 36,533 collisions、MSE 0.2463277。所有是可靠逻辑固定 slot，非射频。|availability 是正确性/成本条件，而不一定是独立的大效应来源；集中解码、可靠 star 和逻辑 slot 是强假设。→ 换到有丢包/重试、分布式状态或实测 MAC 后，收益/成本排序可改变，应冻结为单独验证。|保留“显式缺失语义 + 成本计费”的设计，但不将此正例升级为无线能耗或分布式角色证据。自适应采样的已有工作也依赖空间/时间相关与数据质量假设，需逐一公开（[Gedik 等，2007](https://research.ibm.com/publications/asap-an-adaptive-sampling-approach-to-data-collection-in-sensor-networks)）。|
|当前 GAS 数据/工程：`autorole-p1r-gas-bounded-range-preflight-v1-20261101`，`outputs/p1r_spatial/gas_bounded_range_preflight_v1/result.json`|72 个 focused checks；3 个正、10 个负的合成解码响应用 768 B 小块验证。曾错误接受“同一授权用于两路径”，现已拒绝；并保留了初始 test collection 的 `SyntaxError` 修复记录。**0 provider HTTP、0 native、0 FIT、0 CONF decode**，故不是科学结果。|路径绑定、强 ETag/206、编码与重复 framing guard 可降低错误恢复风险，但尚未验证真实提供者、socket 或断电耐久。→ 获得新授权后，一次受限真实操作若任一 identity/range/ETag guard 不满足，必须 fail-stop 且不拼接旧 partial。|输入取得是架构依赖而不是后台细节：来源身份、字节流边界、原子落盘、重启语义须进入证据链；离线单元测试不得伪装数据集资格或模型结论。|

## 中后期路线：可复用的正结果、关闭条件和具体缺陷

|路线与索引证据|直接证据（字段、单位、方向）|待验证解释 → 可证伪预测|可复用结论与限制|
|---|---|---|---|
|LOCATA：`autorole-p1r-locata-paid-k1-v1-20261025`、`...send-on-change-v1-20261025`、`...paid-k2-v1-20261025`；`outputs/p1r_spatial/locata_*/*/analysis.json`|K1 的 `macroF1` 最佳静态 MLP 为 **0.8195921406**；`fixed_reporting_oracle` 的 `minerrors` 为 116 对静态 510（errors 越低越好），但所有 6 个 `legalutility` 标志为 false。一个可复用的非学习基线是 send-on-change：R1 node11 保持全部 30 条静态 class sequence、同为 510 errors/该 F1，而 `declaredpayloadbytes` **35,704→3,448 B**（287/2,975 steps；12-B posterior + 4-B descriptor）。K2 中最佳 static pair 的 F1 0.8307553，legal compiled/direct 为 0.8114563/0.8201038，且 K2 支付 5,734,080 samples、5,419 classifier calls、531 cold-node steps；hindsight 129/134 errors 的改善不算 F1 上界。|报告压缩的条件性收益来自“接收方保留当前 class”，不是保存 posterior、更不是少感知/少推理。K1/K2 的 hindsight 只能说明该固定 R1 轨迹有事后可选余地。→ 在未见录音/新 recording 上，用同一 receiver cache 语义计入 header、listen、retry 和 cold-start；若 class parity 或总成本不能同时成立则否证。|保留固定节点、class-cache、send-on-change 作为低成本强对照；不要把 LOCATA 的阵列坐标、VAD 或 in-fit posterior 当作无线链路/角色效益。LOCATA 本身是多阵列、真实环境录音及位置真值的定位/跟踪基准（[Löllmann 等，2018](https://www.locata.lms.tf.fau.de/files/2018/05/LOCATA_Paper_SAM_Workshop_2018.pdf)），并不提供无线能耗证据。|
|LibriWASN 来源资格：`autorole-p1r-libriwasn-v2-bounded-access-v1-20261020`，`outputs/p1r_spatial/libriwasn_v2_bounded_access_v1.json`|8 个受限请求得到 22,443 response-body B、**0 audio B**；验证 ZIP64 directory 20,879 B、131 members（90 WAV、10 CSV）及一个 976-B `speaker.csv` CRC。原生 CSV 为 55 个无 header 的三整数行、256-tick grid；其单位、reference clock、跨设备同步均未验证。|“目录/CRC 已对”不蕴含音频时钟、标签语义或重叠任务成立。原论文明确是 9 个异步设备、29 channels；这给出候选机制的必要条件而非性能结果。→ 只有音频、注释单位和跨设备 clock alignment 都被单独资格化后，才能评估同一因果 cut 的动作价值。|将 archive identity、member CRC、标签 clock、音频完整性分层；不得从 ZIP 目录或空间摆位跳至网络/任务结论。LibriWASN 的原始数据论文也明确以**不同步**设备为核心设定（[Schmalenstroeer 等，2023](https://ris.uni-paderborn.de/download/48270/48483/SchTgbHaeb2023Final.pdf)）。|
|Freiburg 预测/付费上下文：`autorole-p1r-freiburg-paid-report-frontier-v1-20261030`、`...paid-context-native-pilot-v1-20261030`、`...task-loss-direct-v1-20261030`|fixed-epoch paid-report 中 `DIRECT_HISTORY − EPOCH_PRIORITY RMSE = −0.000637822768005 °C`（负值表示 direct history 略低），精确 quarter-report budget 仍未过冻结 recipe。L16 paid context 为 22 arms × 2 codecs，静态 oracle 244,608，INT8 prediction/action/state 及 51 个 costs 已独立重放，却仍未准入；新的 task-loss direct controller 也未过 standard-baseline gate。|这些结果关闭所测试的 fixed epoch/L16/controller 配方，不能充分归因于“城市温度没有空间价值”或“上下文一定无用”。→ 重新开启必须改变可观测变量或任务机会，并在未消费的时间/站点上预注册；仅增大窗口、阈值或 arm 数不构成新假设。|收益量级必须连同单位和 matched budget 报告；将预测质量、发报预算、state bytes/更新成本分开。城市站网本身可揭示局地温湿差异，但数据质量、缺测处理和站点密度都是独立问题（[Freiburg WSN 数据说明](https://zenodo.org/records/12732565)）。|
|WEAR 量化与未来信息边界：`autorole-p1r-wear-masked-export-perception-pilot-v1-20261029`、`...fit-quantization-failure-audit-v1-20261029`、`...lag-fit-loro-v2-20261030`|四个冻结 FIT 模型的 384 个 guard 中 299 pass、**85 fail**；有 84 个 `float−INT8 macroF1 loss > 0.01`，另有 1 个 `INT8−float NLL > 0.05 nats`（MLP17 full/local3 subject2 = 0.0538695666），所以 DEV 未开。审计以 14,927,008 个 INT32 重建精确复现 85 个母结果；发现 Q30/rounding stage 都会改变固定决策，stage counterfactual 相互非加、不能分摊“因果贡献”。另有 `pretraining_label_dtype` admission failure 和固定 LORO recipe 负结果，均未以救援调参覆盖。|这支持“本配方的整数映射保真度不足”，不支持“INT8 普遍不可用”或“某一量化 stage 是唯一根因”。→ 新量化器必须在 FIT 前先验证每层/端到端 margin、NLL、macro-F1 guard，并以隔离 DEV 做确认；任何标签、未来段、整窗后验都不得进入实时 feature/选择。|精确整数回放、保存 optimizer/scale/rounding 语义是正资产；将 `macroF1`（高好）、`NLL`（nats，低好）、决策 margin、INT32 parity 分开门控。WEAR 的原论文是 22 参与者、18 类活动、11 个室外地点的多模态数据集，不能被简化成单一惯性泛化声明（[Bock 等，2023](https://ubi29.informatik.uni-siegen.de/usi/pdf/ubi_arx2023b.pdf)）。|
|CASAS：`autorole-p1r-casas-local-history-v1-20261027`、`...common-receiver-v1-20261027`、`...integer-native-cost-v1-20261030`|local-history 的 `macroF1`：HIST **0.3248493**、CUR 0.1873499、coarse 0.2716920；但 `NLL`（nats/onset，低好）HIST 1.7769534 劣于 coarse 1.7578722，冻结 information gate false。B12 LIFO 为 F1 0.3793884、NLL 1.7217795、TX 30,066 B，但 135-B own history + 247-B timestamped queue 的乐观下界 378 B（literal 382 B）超过 247-B total allowance；不能回填为全内存 Pareto。共同接收者对照中 LIFO−FIFO 为 **+0.0881072 macroF1、−0.0970175 nats/onset**，4 日中 3 日同向，却只是在已消费一户的 readout control。|较新事件排序可能有 readout 相关性，但不能从 FIFO/LIFO 或不同 receiver 推出“recency 因果”；标签没有进入 runtime feature/trigger，因而该限制不是已发现泄露。→ 未来比较必须同一 receiver/scaler、同一 state/clock、全 packet/expiry parity，且在不同 home/新日期确认；队列空间和 overflow 一旦超限即失败。|保留全整数 packet stream、B12 overflow、raw/feature-offload/memoized 成本对照。CASAS Aruba 是单住户日常活动数据，事件序列与活动标签的公开数据属性不等于独立家庭泛化（[CASAS 数据页](https://smarthome.ailab.wsu.edu/datasets/)，[Aruba 描述](https://github.com/strands-project/strands_documentation/blob/master/docs/datasets/person_activity.rst)）。|
|Daphnet 与 FogStar：`autorole-p1r-daphnet-delivered-local-perception-v1-20261029`、`autorole-p1r-fogstar-persistent-router-20260902`、`...paid-local-bid-test-confirmation-20260902`|Daphnet 固定 D12/D24 本地感知在 12 个 LOSO head 上 `mean macroF1=0.5782924 < 0.60`、`mean NLL=0.5469765 nats`；`cheap−full NLL=+0.0487546`，且 subject1 float gain −0.5183435，故 joint quality false；这不是量化/solver 的已识别解释。FogStar 4-s held identity 在 tune windows 使 one-byte bid traffic −87.01%、action changes −82.48%，但 held `Brier=0.04248` 仅保留 direct bidder gain 的 57.23%、5 subjects 赢 3，onset delay 2.25→3.00 s、false alarms 2.195→3.182 / non-FoG min。冻结 held test 上 local bidder Brier 0.150351 vs 0.157205（+4.36%，3/6），而**非法 outcome oracle** 0.057108（+63.67%）只显示 action-space 机会。|Daphnet 关闭此 D12/D24 固定感知 recipe，不关闭 FoG 研究或临床用途；FogStar 提示持久身份可减少 churn，但固定 cadence 牺牲事件性。→ 若恢复，先以只含决策前本地观测的 event-trigger 与等成本 direct control 比较；oracle 仅当不扩张动作集且完整计费时才可作 conditional upper bound。|避免将实验室 FoG 标签当临床部署结论；Daphnet 是髋/腿加速度、实验任务中 FoG 的基准数据（[UCI Daphnet 说明](https://archive-beta.ics.uci.edu/dataset/245/daphnet%2Bfreezing%2Bof%2Bgait)）。有价值的正信号是“显式 held identity 优于清空状态”，但须在新主体验证。|
|费用核算与典型实现 bug：`autorole-p1r-message-aware-runtime-operator-cost-model-prospective-20260902`；另见 GAS/WEAR/CASAS 上列条目|冻结 83.738-call + 43.822-log-weight-span 的 two-parameter cycle model 在 mid24/two-layer 预测 `945.537 cycles`、实测 781–782，绝对误差 163.537–164.537 cycles，违反 96-cycle gate；其余六 cell 为 42.586–86.644 cycles。静态 RAM 增长 576–640 B、每 step <20 ms，但这不是 RF/能量。典型修复性缺陷包括 GAS 的同授权双路径曾被错误接受、WEAR 的 `pretraining_label_dtype` admission failure/量化 guards、CASAS 的 total-memory 下界超标；它们都被保留而非用后续结果抹除。|log weight span 不足以表征 CMSIS loop/tail primitive，不能据一部分正 savings 外推执行成本。→ 新 cost model 必须用未参与拟合的形状/层数/MCU 预注册误差门，并报告 `cycles/call`、RAM B、wall time ms 和是否无 RF；超门则降级为诊断。|把“成本模型失败”与“算法失败”分开记录；先有所有权/生命周期/峰值证明，再谈 byte、cycle、RAM、J 或 deadline 的 Pareto。|

## 哪些简单对照会改变架构选择

以下数值来自同一索引各行的 `summary`。macro-F1 以 0 到 1 计，越大越好。负对数似然 NLL 越低越好。

|行号与对象|观察|下一版需要的判别|
|---|---|---|
|498 · EPA 确认消息|在 12 个配对中，共享承诺相对 ACK 清除多发的正报告为 0。无丢包探测中 FN/FP 同为 6/1，发送却从 1,944 增至 2,232 B。|先检查机制能否改变目标动作，再谈质量。将多发字节、接收和唤醒都计入。|
|516、520 · 语音|旧开发集 256 训练片段的 MLP 准确率 40.625%，低于 50% 门。另一次新说话人验证中，预选 AB 为 42/64，单做 A 为 40/64。相差 +3.125 个百分点，按 25 组配对的 95% 区间为 [−11.25, 22.81] 个百分点。|局部识别可行，B 在 A 之上的增益未定。保留低成本的时间增强对照，不能把两次不同群体当成一条学习曲线。|
|521、522 · 声学迁移|同一批 32 段、两个位置，单位滤波 K2 正确 29/64，K10 为 27/64。训练侧 40 频带均值对齐后 K2 为 40/64、标量对齐 32/64、全融合 39/64。|先比校准再比节点选择。两个位置共享片段，已看过的 10 组只可诊断。|
|607 · DiPCo|对照保留时间和来源，只遮蔽前一份报告的值。频带历史相对遮蔽的 macro-F1 低 0.00586，NLL 高 0.00171 nat/拍。廉价头的相应变化是 −0.01139 和 +0.03797。|保存第二份报告未过门。分离新鲜度、历史内容、状态容量，另测真实更新频率。|
|644 · WIDAR|两折中均匀投影减 PCA 的 int8 NLL 分别为 −0.6843 和 +0.1735 nat，未达到两折均 ≥0.05。8 个量化检查都过关。|某折表征退化已经存在于浮点端。逐折对比浮点、整数与同预算简单投影，防止平均值掩盖方向反转。|
|647 · DSADS|五折平均 FULL 相对廉价头 macro-F1 高 0.09124，NLL 低 0.41358 nat。但受试者 2 的廉价头量化损失 0.01345 F1，超过 0.01。|优化收敛、整数核对齐和任务保真分别验收。保留失败折，不能凭平均改善通过联合门。|

[Dwork 等](https://arxiv.org/abs/1506.02629)解释反复按留出集反馈选型的泛化风险。[Jacob 等](https://openaccess.thecvf.com/content_cvpr_2018/html/Jacob_Quantization_and_Training_CVPR_2018_paper.html)给出训练与纯整数推理匹配的方案。它们分别支持保留新鲜独立单元和逐层检查量化误差，无法单独证明某个受试者或录音失败的原因。

## 重构的最低约束

1. **两时钟、两类状态。** 快路径只消费在决策前可得的本地观测；慢路径（角色、资源、receipt）必须有明确拥有者、更新率、过期和字节/监听/重试成本。当前信息、未来标签、集中 sink 状态都不得免费穿越边界。
2. **先机会，后机制。** 每条新路线先以共享切分、匹配工作和非因果 oracle 量化“合法机制最多可赢多少”；oracle 不过门即关闭，不以容量、阈值或 sweep 复活。
3. **统一执行账本。** TX、RX、采样、队列、失败尝试、重试、ACK/receipt、切换及监听从实际事件而非计划生成；逻辑成本、测量功耗和几何代理分别命名、分别声明。
4. **来源与实验资格 fail-stop。** 不完整 roster/截断记录、manifest/schema 不匹配、调试不可达、身份/哈希不符均产出资格失败；不生成策略排名，更不与零增益合并。
5. **分层外推。** 仿真 → 离线回放 → 原生 trace/实测链路/功耗是不同证据级别；每次跨层都保留同一对照、信息集与成本字段。FlockLab 类平台提供精密观测，仍不能取代真实部署环境的独立确认。

## 论文简表（已核查原文，供来源登记）

|文献|支持的限缩结论|不支持的推断|
|---|---|---|
|Cerpa, Wong, Potkonjak & Estrin (2005), [*Temporal Properties of Low Power Wireless Links*](https://escholarship.org/uc/item/0sh9338g)|低功耗链路具有短/长期时变与反向相关，路由/反馈模型须显式检验时间结构。|不证明本项目任何特定 PRR、能耗或策略排名。|
|Lim et al. (2013), [*FlockLab*](https://pub.tik.ee.ethz.ch/people/rlim/LFZWSB2013.pdf)|同步 GPIO trace、actuation 与功耗 profiling 能改善分布式嵌入式调试；printf 会影响时序。|不证明一次测试床 trace 代表野外 RF 或长期部署。|
|Trüb et al. (2020), [*FlockLab 2*](https://openreview.net/pdf?id=H6a78knAFnY)|本机 debug/trace、精确 timing、高动态功耗测量应共同用于可重复验证；仿真不能取代硬件实验。|不授权将未采集的物理量由 slot/几何补出。|
|Alippi et al. (2010), [*Adaptive Sampling … Energy-Hungry Sensors*](https://alippi.faculty.polimi.it/paper/An%20Adaptive%20Sampling%20Algorithm%20for%20Effective%20Energy%20Management%20in%20Wireless%20Sensor%20Networks%20With%20Energy-Hungry%20Sensors.pdf)|感知本身可能主导能耗，成本模型不能只计无线发送。|不为任一具体传感器、平台或本项目 byte→joule 换算背书。|
|Gedik, Liu & Yu (2007), [*ASAP*](https://research.ibm.com/publications/asap-an-adaptive-sampling-approach-to-data-collection-in-sensor-networks)|密集/相关场景可通过动态采样与预测换取数据质量和资源；假设须公开。|不证明相关性、集中预测或动态角色能跨数据集泛化。|
|Löllmann et al. (2018), [*LOCATA Challenge Data Corpus*](https://www.locata.lms.tf.fau.de/files/2018/05/LOCATA_Paper_SAM_Workshop_2018.pdf)|LOCATA 提供多阵列、静/动声源与位置真值的声学定位/跟踪 benchmark。|不提供分布式无线传输、设备时钟同步或能耗结论。|
|Schmalenstroeer, Gburrek & Haeb-Umbach (2023), [*LibriWASN*](https://ris.uni-paderborn.de/download/48270/48483/SchTgbHaeb2023Final.pdf)|随机摆放的异步录音设备适合检验 clock synchronization、分离、diarization、识别。|不证明目录或单个 CSV 已够资格化任何音频任务。|
|Bock et al. (2023), [*WEAR*](https://ubi29.informatik.uni-siegen.de/usi/pdf/ubi_arx2023b.pdf)|WEAR 的传感器/相机模态、参与者、地点和活动构成特定的室外 HAR 条件。|不把 FIT 内整数量化结果升级为新环境确认。|
|UCI, [*Daphnet Freezing of Gait*](https://archive-beta.ics.uci.edu/dataset/245/daphnet%2Bfreezing%2Bof%2Bgait)|三处加速度传感器、实验室步行任务和逐样本标签界定了可声称的 FoG 基准范围。|不证明临床效益、自由生活部署或未来事件可预测。|
|CASAS, [数据集目录](https://smarthome.ailab.wsu.edu/datasets/)|Aruba 是单住户日常活动数据，适合将 event stream 与标签语义显式审计。|不把一个 home 的已消费天数当独立家庭总体。|

## 覆盖缺口（不得用本文填补）

* 没有一条已确认的端到端原生无线电 + 能量 + 时延 + 任务质量 Pareto；逻辑 slot、公开 PRR 和计数均不替代它。
* GAS 仍没有获授权的真实完整来源、native 解码或冻结 FIT/DEV；750 的运输预检不能改变此结论。
* FlockLab 现场路线的反馈/第二跳/争用仍大多是 counterfactual 模板或乐观可靠 ACK，缺联合多跳时间线。
* 多个早期 legacy 条目的原始载荷已封存而未在当前工作树重放；本文只使用其索引摘要，不能将其标作独立再现。
* 房间气候、室内和北京的开发/已消费分区不是新鲜确认；跨场地、跨季节、真实缺失和部署约束仍需单独冻结。
* LOCATA/LibriWASN 尚未形成跨录音、真实无线传输与已验证时钟的因果角色结果；Freiburg、WEAR、CASAS、Daphnet/FogStar 的正信号大多仍为已消费开发切分或对照，不是 paper-ready 发现。
