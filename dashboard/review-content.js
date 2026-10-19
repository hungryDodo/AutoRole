/* Editorial interpretation. Numeric experiment tables come from the canonical index. */
window.AUTOROLE_REVIEW = {
  literatureVerifiedOn: '2026-10-13',
  navigation: [
    {id:'overview', label:'总体复盘', items:[['verdict','总览与判断'],['system','系统构想'],['task','任务定义反思'],['hardware','板端可行性']]},
    {id:'evidence', label:'证据与实验', items:[['routes','路线地图'],['results','关键结果与图表'],['ledger','实验台账'],['insights','Insights 与根因']]},
    {id:'plan', label:'机会与计划', items:[['directions','三个候选落点'],['experiments','下一轮实验'],['blockers','障碍与推进条件']]},
    {id:'library', label:'资料与历史', items:[['papers','近期高价值论文'],['archive','历史与归档'],['provenance','证据口径与更新']]}
  ],
  verdict: {
    title:'值得继续，但要把“角色”落到真正有价值的责任上。',
    body:'目前最薄弱的是统一的科学主张：还没有证明慢角色状态在强静态、解析和直接控制器之上带来稳定收益。已有的观测时序、检测规则和板端执行能力，足以支持一次更聚焦的后续验证。',
    conclusion:'推荐落点：有付费历史、交接成本和故障恢复要求的分布式监测。角色必须改变谁持续观察、谁保存与交接证据、谁汇总或转发，以及谁可以安全休眠。',
    guard:'先验证任务与信息价值，再验证自适应，最后检验慢状态的必要性。论文级成果取决于后面的实验，当前不能承诺。'
  },
  routes: [
    {key:'p1',name:'P1 · 空间重建',status:'negative',label:'已测机制失败',question:'动态选择能否优于验证集选出的静态子集？',finding:'O2-lite 在两种原生空间源、两个预算上全部负增益。它是一个弱启发式的失败，不能推出所有因果选择器都无效。',insight:'优先检查静态饱和、选择器—解码器匹配、信息时点；O1 只作非法机会诊断。',next:'保留负结果，不用阈值微调重新打开同一机制。',ids:['autorole-p1-data-semantics-headroom-20260901']},
    {key:'beijing',name:'北京 · 自触发采样',status:'positive',label:'限定正向',question:'本地历史能否减少采样而保留突发观测收益？',finding:'8 个传输种子均优于无 burst；便携本地状态保留约 90.7–92.2% 固定 burst 收益，采样为 0.8101×。',insight:'本地状态有用，但单节点自触发不等于协作或角色必要性。',next:'作为强直接控制基线；保留迁移失败。',ids:['autorole-p1r-beijing-pm25-context-fresh-confirmation-v1-20260905','autorole-p1r-indoor-spatial-patterns-context-transfer-v1-20260905']},
    {key:'battledim',name:'BattLeDIM / Exathlon',status:'open',label:'正向但未迁移',question:'付费同伴信息与鲁棒阈值能否改善故障检测？',finding:'BattLeDIM 已消费年份中的鲁棒量化检测改善了 AP；Exathlon 迁移未通过。所谓 clean 正常校准区也曾被数据审计推翻。',insight:'标签、校准污染、共模与分布漂移会掩盖或制造机制收益。',next:'把数据适配问题与控制器问题分开；不当成跨域确认。',ids:['autorole-p1r-battledim-robust-quantile-diagnostic-v1-20260903','autorole-p1r-exathlon-robust-quantile-exploratory-v1-20260904']},
    {key:'lab',name:'LAB1 · 消息时序互补',status:'positive',label:'真实互补机会',question:'同样的信息预算，错开观测和消息时机是否有价值？',finding:'复现面板中 staggered 相对 static pair 改善约 11.1–16.6%，配对区间为正。',insight:'消息的时序与新鲜度有真实价值；这仍可能被固定时间表吸收。',next:'必须比较编译时间表、直接有状态控制器与内容驱动交接。',ids:['autorole-p1r-indoor-local-timing-validation-v1-20260912','autorole-p1r-indoor-own-age-compileability-audit-v1-20260921']},
    {key:'epa',name:'EPA · 延迟与预测选择',status:'negative',label:'多机制负结果',question:'哨兵先观察，再安排 t+2 节点，是否能捕捉事件？',finding:'延迟几何/身份选择、线性历史预测和 task-loss factorial 均输给强匹配控制。短时事件中位数仅 1 小时。',insight:'未来动作 oracle 的机会不一定能由合法过去信息实现；决策延迟与事件时长必须匹配。',next:'不要靠更大模型掩盖缺乏可预测信息。',ids:['autorole-p1r-epa-aqs-pm25-causal-acquisition-feasibility-v1-20260921','autorole-p1r-epa-aqs-pm25-tplus2-predictive-utility-preflight-v1-20260922','autorole-p1r-epa-aqs-pm25-tplus2-task-loss-factorial-v1-20260922']},
    {key:'frontier',name:'EPA · 付费历史监测',status:'negative',label:'协方差未形成共同收益',question:'慢事件监测能否在低采样预算下保留质量？',finding:'32 行读出对照没有共同简单补救；随后 full/diagonal covariance 的 16 行对照仅 Chicago K2/K4 的 2/8 格 MSE 较低，严格任务门槛 0/8。Gaussian mean 的局部事件变化不是稳健增益。',insight:'不能把 Gaussian 优势归因于 peer covariance；independent Gaussian 仍是强基线。这仍是中央统计重建，不是分布式、能耗或角色证据。',next:'先做 42 个周期相位 × 2 个协方差假设的解析风险与生产输出一致性检查；再单独检验付费预测残差；尚未执行，非原生增益。',ids:['autorole-p1r-epa-aqs-pm25-partial-history-v2-20260922','autorole-p1r-epa-aqs-pm25-periodic-cost-frontier-v1-20260922','autorole-p1r-epa-aqs-pm25-periodic-threshold-audit-v1-20260922','autorole-p1r-epa-aqs-pm25-estimator-readout-control-v1-20261019','autorole-p1r-epa-aqs-pm25-peer-covariance-control-v1-20261019']},
    {key:'batadal',name:'BATADAL · 时间证据聚合',status:'positive',label:'任务门槛已过',question:'异常信号是否存在，哪种时间聚合能稳定报警？',finding:'pressure-only 校准规则弱；all-SCADA 的 count-W24 与 EWMA 检出 7/7，误报发射率低于 10/1000 安全小时。',insight:'“压力规则失败”不等于“数据没有异常”；时间累积是强解析基线。',next:'测试付费稀疏消息能否保留中央检测能力，先解决同构节点与异构通道的映射。',ids:['autorole-p1r-batadal-pressure-suitability-v1-20260921','autorole-p1r-batadal-all-scada-temporal-accumulation-rootcause-v1-20260921']},
    {key:'flocklab',name:'FlockLab · 原生包与监听成本',status:'open',label:'质量收益有代价',question:'机会转发是否真的改善接收，并在监听与反馈计价后仍有价值？',finding:'K2 receiver-priority 的 loss 从 0.299651 降到 0.271268，改善 9.47%、6/6 格超过5%；但候选监听窗口翻倍。最终动态 ACK lease 最好仅改善 0.0525%。',insight:'接收集增大有真实包级任务信号，但质量收益不能替代资源前沿；更强静态 retry 控制必须保留。',next:'保留为通信/监听对照，不将 burst 动态责任包装成已证实角色获益。',ids:['autorole-p1r-flocklab-native-opportunistic-forwarding-pilot-v1-20260903','autorole-p1r-flocklab-native-burst-feedback-ceiling-v1-20260903']},
    {key:'synthetic',name:'早期合成 · 学习与恢复',status:'negative',label:'泛化主张未过',question:'局部 learner 与协调模拟中的正向机会能否支持合法角色智能？',finding:'G2e GRU8 优于弱固定路由，但相对强 G2d 对照的 fault-window loss 为 1.085592×、恢复 AUC 为 1.143687×，超过 1.05 门槛。',insight:'强对照与 actor-local 时点很关键；G2d 的 projector 也含预承诺动作，不能当成合法分布式策略证明。',next:'作为历史 confound 与负对照；新的角色机制必须从合法输入重建。',ids:['autorole_g2e_learned_local_route_scheduler_dev_v1','autorole_g2d_recoverable_reprobe_dev_v1']},
    {key:'runtime',name:'Runtime · 小板执行',status:'engineering',label:'硬件能力已测',question:'相同 int8 语义与多速率调度是否能在 nRF52840 上执行？',finding:'存在单板调度、精确 Q7 推理、双板广播、PPK2 与 Runtime 加速记录。',insight:'板子不是当前算法无收益的证据；核函数性能与整系统能耗、任务质量仍需分开测。',next:'当科学机制通过后，用同一 trace 完成 int8、全系统资源与无线验证。',ids:['autorole_s43_matched_s42_runtime_v2','autorole_runtime_cadence_one_board_hil_v2','autorole_direct_radio_two_board_hil_v1','autorole_structured_role_power_ppk2_hil_v3']}
  ],
  insights: [
    ['问题不是单一的“太简单”','平稳空间重建常被强静态子集饱和；另一方面，EPA 快事件又短到反应式唤醒来不及。应该找“变化持续足够久、局部信息不同、资源/交接真的昂贵”的任务。'],
    ['上限必须对应相同信息时点','看到了当前或未来真值的 oracle 很容易变好。它能测动作空间机会，却不能证明合法过去信息可预测该动作。'],
    ['采样前与报告前是不同问题','先决定是否测量，不能使用这次尚未付费的读数；已经测完再决定是否报告，优化的是通信。混淆两者会夸大节能收益。'],
    ['历史本身是资源','18/24 的滚动观测要求让冷启动与换岗变得昂贵。一个真正的慢责任状态应维护连续证据，并以计价的消息完成交接，而不只是更改标签。'],
    ['解码器弱会制造控制器机会','32 行读出对照没有共同简单补救；16 行 full/diagonal covariance 对照也未支持把 Gaussian 优势归因于 peers（仅 2/8 MSE 较低，严格门槛 0/8）。independent Gaussian 必须保留为强基线。'],
    ['成功检测不代表角色有效','BATADAL 的中央时间检测已过门槛；还缺分布式稀疏证据、通信成本和角色干预。7/7 不是整系统收益。'],
    ['能编译成时间表的“自适应”要剔除','只依赖 own-age 与确定性 credit 的策略，可能在运行前就能完全计算。LAB1 的该机制已被编译对照证伪。'],
    ['不同任务不能合成一个增益数字','AP、MSE、事件检出、字节、p99 与能耗分别对应不同目标。当前不能把北京的采样节省、LAB1 的时序收益和 Runtime 加速拼成一个 Pareto 结论。']
  ],
  directions: [
    {id:'history',rank:1,title:'持续监测中的付费历史与责任交接',status:'优先验证',story:'同构节点按局部证据与历史成熟度接续监测责任，在故障和漂移下以更少采样/通信维持检测质量。',problem:'冷节点缺少完整历史；随意切换观测者会损失有效证据。',mechanism:'快路径执行采样、报告和本地检测；慢路径维护观测责任、交接摘要和资源状态。',evidence:'EPA 暖机成本已量化；读出与 covariance 对照均未得共同重建收益；LAB1 存在消息时序互补；角色必要性尚未证明。',closest:'固定哨兵 KF–GLR–wakeup、周期/年龄调度、direct independent-Gaussian 控制器。',probe:'先排除生产解码器的代数问题，再单独检验付费预测残差；后续在相同源与故障 tape 上比较无交接、计价历史交接、静态冗余和 direct recurrent。',metrics:'6 小时检出、误报、恢复时间、历史覆盖、总采样、消息字节与换岗成本；后续实测能耗。',success:'先以预登记门槛通过强匹配控制；历史 reset / swap / freeze 干预显著消除收益，才保留慢责任主张。',kill:'简单插值/固定冗余/直接控制已吸收收益，或交接流量抵消质量收益；转向最小控制方案。',landing:'可复现的持续监测协议 + 共享 int8 控制器 + 故障恢复演示。',risk:'高：原生任务的合法信息价值仍待确认。'},
    {id:'aggregation',rank:2,title:'任务感知的稀疏证据汇总与转发',status:'并列备选',story:'局部节点交换短统计量而非持续原始流，在稀疏/共模异常及丢包下保留全局检测能力。',problem:'单个节点可能无法区分局部噪声、全局异常和邻居故障；全部上报成本高。',mechanism:'MOSUM / GLR / EWMA 等解析统计量作为强基线；研究信息年龄、局部责任和 relay 摘要的额外价值。',evidence:'BATADAL 中央时间检测通过 7/7；北京自触发和 LAB1 peer 信息可复用。',closest:'检测用 Distributed MOSUM / mixFOCuS；数值跟踪用 FEDAMON；另有 DE-CuSum、全量/阈值报告与固定 relay。',probe:'将中央检测重放为有计价消息的分布式汇总，对比固定 Top-K、局部 censoring、随机/年龄策略与直接控制。',metrics:'事件检出与延迟、false emissions/1000h、字节/监听/重试、稀疏与密集异常分层。',success:'跨拓扑/故障下优于强稀疏解析控制；收益能归因于消息内容或交接而非重新设阈值。',kill:'中央收益无法保留到稀疏信息；异构通道无法形成合理同构节点任务。',landing:'可部署的分布式异常监测与证据路由系统。',risk:'中高：BATADAL 是模拟水网且含异构 SCADA，不能直接冒充同构空间部署。'},
    {id:'runtime',rank:3,title:'消息感知的多速率 TinyML 执行',status:'条件备份',story:'将稳定的共享模型、异步消息和多速率状态更新编译为可预测的小内存执行。',problem:'小板同时承担 mailbox、角色状态、推理与通信，单次 MAC 加速不等于系统收益。',mechanism:'固定 arena、状态/消息更新复用、AOT 与调度；对照 CMSIS-NN / TFLM 与常规调度。',evidence:'已有单板核函数 0.8303× 时间和整数一致性；通用性与整系统 p99 尚缺。',closest:'成熟 TinyML Runtime、early-exit 与固定多速率调度。',probe:'选择代表性模型和任务，保留完全相同 trace、整数语义与无线负载，再测全系统 Flash/SRAM/stack/p99。',metrics:'完整资源、最大/尾部时延、消息吞吐、整数 trace 一致性及实际能耗。',success:'跨模型/任务稳定改善且优于成熟基线；不是仅一个定制 kernel 的加速。',kill:'成熟内核或简单缓存能覆盖结果，或质量/无线开销主导整体成本。',landing:'可复现 Runtime / AOT 系统贡献，角色智能不作为默认 claim。',risk:'中：已有工程能力，论文新颖性与一般性门槛高。'}
  ],
  experimentPlan: [
    {step:'E0',title:'解码器 / 读出可用性',state:'已完成：32 行 / 104 对照',purpose:'区分当前分数损失与采样信息损失。',design:'同一 K2/K4 周期动作；Gaussian probability、Gaussian mean、hold、bracketed linear；同一校准切分和读出对照。',cost:'85.4327 s 总计，峰值 99,201,024 B；单进程、单数值线程。',decision:'简单估计器未保留全部强 K4 控制；不得把中央统计对照描述成角色、能耗或分布式收益。'},
    {step:'E1',title:'Gaussian 空间协方差小消融',state:'已完成：16 行 / 8 对照',purpose:'隔离跨节点信息是否来自 full Gaussian spatial covariance。',design:'full covariance 对 diagonal；均值、边际分布、rho、nugget、窗口、动作、校准切分/规则及读出完全相同。',cost:'109.7609 s 总计，峰值 116,609,024 B；单进程、单数值线程。',decision:'仅 2/8 MSE 较低、严格任务门槛 0/8；不能把 Gaussian 优势归因于 peers，independent Gaussian 留作强基线。'},
    {step:'E2',title:'source-free exact-Gaussian risk sanity',state:'待执行；非原生增益实验',purpose:'核对已知高斯假设下的期望风险与生产解码器输出；不直接检验原生漂移或因果信任策略。',design:'42 个周期相位 × 2 个 assumed-truth worlds，共 84 个 cases；不改变原生动作/任务结果。',cost:'受限单进程 / 单数值线程的同路径检查。',decision:'它只能决定风险解释是否可信；不形成 covariance 年份迁移、角色或能耗 claim。'},
    {step:'E3',title:'责任与历史交接干预',state:'候选路线，未验证',purpose:'证明慢状态具有无法被固定时间表或直接控制吸收的价值。',design:'无交接/计价交接、固定冗余、matched recurrent；reset / swap / shuffle / freeze；同一故障 tape。',cost:'先短回放，再在固定新评估边界扩展。',decision:'效果必须伴随历史/恢复机制证据；否则删除角色必要性 claim。'},
    {step:'E4',title:'int8 与全系统部署',state:'已有工程资产，待新任务适配',purpose:'让科学收益在真实资源与通信开销下仍然成立。',design:'同一浮点/int8 trace；mailbox 最大负载、Flash/SRAM/stack/p99；随后一板再多板与 PPK2。',cost:'主机静态检查先行；物理操作按既有硬件授权执行。',decision:'量化或通信吞掉收益时回到模型/协议设计。'},
    {step:'E5',title:'冻结确认与论文故事',state:'当前尚未达到',purpose:'得到可投稿的稳定贡献而非一条漂亮 demo。',design:'新年份/域、跨 N/密度/拓扑/故障，固定 seeds 和边界；置信区间、失败分层、强对照与复现脚本。',cost:'只有 pilot 有信号才扩展；未打开的 held 数据保持封闭。',decision:'在贡献机制、一般性和整系统指标都支持之后形成论文与真实 simulator 演示。'}
  ],
  papers: [
    {id:'li_kontar2022',date:'2022',verifiedOn:'2026-10-19',title:'On Negative Transfer and Structure of Latent Functions in Multioutput Gaussian Processes',status:'主来源：SIAM/ASA Journal on Uncertainty Quantification；DOI 10.1137/21M1436816',url:'https://arxiv.org/pdf/2004.02382',method:'分析多输出 GP 的负迁移与潜在函数结构，提出可减少无效跨输出共享的模型。',result:'理论工作指出强制共享/错设相关结构可能伤害预测，不是本项目实测。',use:'将 full covariance 相对 diagonal 的混合结果视为需控制的结构错设风险，而非默认 peer benefit。',limit:'卷积潜在函数的条件不能直接套用于本项目的满秩经验协方差；未提供付费在线 actor、MCU 或能耗结论。'},
    {id:'wang_li_yue_wu2025',date:'2025',verifiedOn:'2026-10-19',title:'Nonstationary and Sparsely-Correlated Multioutput Gaussian Process with Spike-and-Slab Prior',status:'主来源：INFORMS Journal on Data Science；DOI 10.1287/ijds.2023.0022',url:'https://doi.org/10.1287/ijds.2023.0022',method:'动态 spike-and-slab 先验筛选时变相关输出，以离线 EM 估计；含手势缺失块插值案例。',result:'说明动态/稀疏 cross-relations 是可建模对象，不是 AutoRole 的任务收益。',use:'只启发“因果付费预测残差可信度”这一待检验假设。',limit:'离线 EM 和 future missing-block interpolation 不能导入付费因果在线 actor，也不构成 MCU 或能耗证明。'},
    {id:'sentinel2026',date:'2026-07-16',title:'Adaptive Sampling for Spatiotemporal Anomaly Monitoring in Wireless Sensor Networks',status:'作者报告 ISSC 2026 已接收；arXiv v1',url:'https://arxiv.org/abs/2607.15235',method:'连续哨兵 + KF 不确定性采样 + GLR + 一跳唤醒与恢复锁存。',result:'Intel 54 节点、4 小时、10 个注入事件；AWSR 0.439 → 0.933。',use:'最接近的结构性对照。研究付费历史交接与故障后的责任延续是否有增量。',limit:'注入异常与能耗代理；未证明 nRF52840、原生事件、多种子或角色必要性。'},
    {id:'fedamon2026',date:'2026-05-21 在线 / 2026年卷期',title:'FEDAMON: A fully automated framework for communication-efficient continuous distributed monitoring with error guarantees',status:'Information Systems 2026 扩展版；DEBS 2025 原始方法',url:'https://doi.org/10.1016/j.is.2026.102751',method:'节点与中心同步预测，超出误差界才发送历史 buffer；按数据变化选择预测模型。',result:'2026 作者报告平均约 10% 的 baseline 更新量与低于 2% 平均误差；不作为 AutoRole 实测。',use:'数值跟踪任务的强上报基线；记录同步、buffer 回传、重试和模型切换成本。',limit:'每轮仍观测本地数据，所以通信减少不等于采样减少。2026 全文直开失败；方法结合 2025 作者全文核对，扩展结果来自出版方摘要/索引。'},
    {id:'mixfocus2026',date:'2025-05-09 在线 / 2026年卷期',title:'mixFOCuS: A Communication-Efficient Online Changepoint Detection Method in Distributed System for Mixed-Type Data',status:'Journal of Time Series Analysis 47(3), 701–714',url:'https://doi.org/10.1111/jtsa.12834',method:'局部 expFOCuS 与发送门限，中心并行看 max 与 sum，应对稀疏和密集变化。',result:'原文比较高斯近似与混合分布；更严格通信限制也可能增加误报或延迟。',use:'把“分布建模错误”作为根因；同时测试 sparse/dense 异常，避免只用全局 sum。',limit:'一参数指数族与独立流假设；中央汇总，尚无本项目小板、radio 或角色证据。'},
    {id:'tinyml2025',date:'2025-01-08',title:'Decentralised Resource Sharing in TinyML: Wireless Bilayer Gossip Parallel SGD for Collaborative Learning',status:'arXiv 首发 2025；页面列 IEEE Pervasive Computing 2026',url:'https://arxiv.org/abs/2501.04817',method:'地理 DK-means 与层内/层间 gossip 的协同训练。',result:'MCUNet / CIFAR-10；IID 相对 CFL 多约 1.8 轮，适度 non-IID 损失低于 8%。',use:'借鉴短摘要与拓扑协调，评估 relay/慢状态的信息价值。',limit:'训练通信与固定模型推理是不同任务；未证明本项目小板上协同训练可行。'},
    {id:'multiview2024',date:'2024-09-24',title:'Edge-device Collaborative Computing for Multi-view Classification',status:'arXiv v1 / 技术稿',url:'https://arxiv.org/abs/2409.15973',method:'共享相关视图与中间表征，选择性协作推理。',result:'作者报告相对集中式推理减少 18–74% 传输，部分方案精度高于 90%。',use:'用“信息冗余和任务贡献”决定发什么，而非只看拓扑距离。',limit:'摄像头和边缘服务器场景；其模型、网络和时延不可直接移植到 nRF52840。'},
    {id:'rate2024',date:'2024-09-17',title:'Optimizing TinyML: The Impact of Reduced Data Acquisition Rates for Time Series Classification on Microcontrollers',status:'arXiv v1；单节点 MCU 实验',url:'https://arxiv.org/abs/2409.10942',method:'比较固定降采样率对时间序列分类和资源的影响。',result:'UCIHAR 表中 75% 降采样：准确率 0.928 → 0.904，推理 25.0 → 7.69 ms。',use:'固定低采样率是必须加入的强基线；适应性必须在其之上建立。',limit:'分类任务不同于空间异常检出；没有分布式通信和角色分工证据。'},
    {id:'wafl2024',date:'2024-07-16',title:'Detection of Global Anomalies on Distributed IoT Edges with Device-to-Device Communication',status:'arXiv 首发 2024；作者标注 MobiHoc AIoT 2023',url:'https://arxiv.org/abs/2407.11308',method:'WAFL Autoencoder 与分布式全局异常阈值学习。',result:'图像 benchmark 上交换模型并寻找全域稀有异常；未提供本项目小板实测。',use:'区分“本地少见”与“全局异常”，可以探测压缩统计摘要的价值。',limit:'联邦训练与图像分布；不能作为本项目固定 int8 模型部署或节能的证明。'},
    {id:'mosum2024',date:'2024-03-27',title:'A communication-efficient, online changepoint detection method for monitoring distributed sensor networks',status:'arXiv v2 2024-04-09',url:'https://arxiv.org/abs/2403.18549',method:'本地 MOSUM 统计与发送门限，中心汇总后做全局检测。',result:'模拟中减少发送，并保持接近全量中心监测的统计能力；依赖其分布条件。',use:'稀疏消息方案的核心非神经对照，适合对照 BATADAL 时间证据聚合。',limit:'中心汇总和跨流独立假设；仍需实测相关性、延迟、丢包与资源。'}
  ],
  archived: [
    ['UWA 接收责任路线','已测机制未通过 observable scheduled-update proxy 的门槛。专用适配/执行/测试代码退出工作树，两个原始结果与 CC BY 来源说明保留；按索引中的 Git commit 恢复历史实现。'],
    ['早期合成学习与 projector','学习 scorer 输给强恢复对照；协调 projector 的预承诺不等于本地因果决策。保留为设计警示，不移植成原生结论。'],
    ['FlockLab burst ACK 动态责任','原生包质量前沿仍有价值，但已测 ACK lease 的提升不足以抵消反馈、监听与切换开销。'],
    ['O2-lite 直接晋级','P1 四格均负收益；保留原始表与配对区间，用于解释为何不沿原启发式扩展。'],
    ['own-age 确定性 lease','策略可以编译成固定时间表；保持为负对照，后续需要内容或随机局部结果驱动。'],
    ['EPA 反应式 t+2 唤醒','一小时事件与两小时动作迟滞不匹配；保留延迟与 task-loss factorial 的失败。'],
    ['固定阈值补救','已有精确事后阈值上限；全部低率格仍落后。该上限不能用作可部署参数。'],
    ['单域阈值即普适方法','BattLeDIM 正向没有迁移到 Exathlon；不再把单域结果泛化。'],
    ['治理、清理与过时审批文档','可查历史状态；旧 STOP / REVIEW 等文字不构成当前执行指令。'],
    ['ESP32 / 机器人 / 在线板端训练','不属于当前同构 nRF52840 共享模型主线；不为寻找正分数而自动恢复。']
  ]
};
