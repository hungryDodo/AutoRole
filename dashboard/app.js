(function () {
  'use strict';
  const D = window.AUTOROLE_EVIDENCE;
  const C = window.AUTOROLE_REVIEW;
  const esc = x => String(x ?? '').replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
  const num = (x, digits=3) => x == null ? '—' : Number(x).toLocaleString('en-US', {maximumFractionDigits:digits});
  const pct = (x, digits=2) => x == null ? '—' : num(x*100, digits)+'%';
  const bytes = x => x >= 1073741824 ? num(x/1073741824,2)+' GiB' : x >= 1048576 ? num(x/1048576,2)+' MiB' : x >= 1024 ? num(x/1024,1)+' KiB' : num(x,0)+' B';
  const shortField = x => ({philadelphia_selection_2022:'费城 2022',philadelphia_temporal_replication_2023:'费城 2023',chicago_cross_geometry_replication_2023:'芝加哥 2023',minneapolis_cross_geometry_replication_2023:'明尼阿波利斯 2023'}[x] || x);
  const base = typeof document === 'undefined' ? './' : document.documentElement.dataset.repoBase;
  const repoLink = path => base+String(path).split('/').map(encodeURIComponent).join('/');
  const badge = (text, kind='history') => `<span class="badge ${esc(kind)}">${esc(text)}</span>`;
  const head = (eyebrow,title,description) => `<div class="page-head"><div><div class="eyebrow">${esc(eyebrow)}</div><h1>${esc(title)}</h1><p>${esc(description)}</p></div><span class="stamp">复盘 ${esc(D.as_of)} · 证据 ${esc(D.evidence_until)}</span></div>`;
  const panel = (title, body, description='', tag='') => `<section class="panel"><div class="panel-heading"><div><h2>${esc(title)}</h2>${description?`<p>${esc(description)}</p>`:''}</div>${tag}</div>${body}</section>`;
  const jump = (text,path) => `<button class="jump" data-go="${esc(path)}">${esc(text)} ↗</button>`;
  const source = key => `<button class="record-button evidence-link" data-record="${esc(D.featured_ids[key])}">证据 · ${esc(D.featured_ids[key])} ↗</button>`;
  const table = (headers, rows) => `<div class="table-wrap"><table><thead><tr>${headers.map(h=>`<th>${esc(h)}</th>`).join('')}</tr></thead><tbody>${rows.map(r=>`<tr>${r.map((c,i)=>`<td class="${i?'number':''}">${c}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
  const prose = (title,text) => `<li><strong>${esc(title)}</strong><span>${esc(text)}</span></li>`;
  const routeRecord = id => `<button class="record-button evidence-link" data-record="${esc(id)}">${esc(id)} ↗</button>`;
  function parseRoute(hash) {
    const [section,item] = hash.replace(/^#/, '').split('/');
    const group = C.navigation.find(n=>n.id===section) || C.navigation[0];
    return [group.id,group.items.some(x=>x[0]===item)?item:group.items[0][0]];
  }
  function filterRecords(records, query='', family='', archived=false) {
    const featured = new Set(C.routes.flatMap(r=>r.ids));
    const q=query.toLowerCase().trim();
    return records.filter(r=>(!family || r.family===family) && (!archived || !featured.has(r.id)) &&
      (!q || [r.id,r.summary,r.status,r.evidence_class,r.date].join(' ').toLowerCase().includes(q)))
      .slice().sort((a,b)=>b.date.localeCompare(a.date));
  }
  function groupedChart(rows, metric='detection') {
    const fields=[...new Set(rows.map(r=>r.field))];
    const colors={1:'#9faec2',2:'#4d7ece',4:'#1b8a81'};
    const value = r=>metric==='detection'?100*r.hits/r.episodes:metric==='FPR'?100*r.FPR:r.MSE;
    const maximum=metric==='detection'?100:Math.max(...rows.map(value))*1.16;
    const W=880,H=255,left=52,right=12,top=24,bottom=48,plot=H-top-bottom;
    const scale=v=>top+plot-(v/maximum)*plot;
    let svg=`<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(metric)}：K1 K2 K4 四个原生场景"><title>周期采样质量成本比较</title>`;
    for(let i=0;i<=4;i++) {const v=maximum*i/4,y=scale(v);svg+=`<line x1="${left}" y1="${y}" x2="${W-right}" y2="${y}" stroke="#e5ebf2"/><text x="${left-9}" y="${y+4}" text-anchor="end">${num(v,metric==='MSE'?2:1)}</text>`;}
    const groupWidth=(W-left-right)/fields.length;
    fields.forEach((field,index)=>{
      const items=rows.filter(r=>r.field===field).sort((a,b)=>a.budget-b.budget);
      const width=Math.min(43,groupWidth/(items.length+2));
      items.forEach((r,j)=>{
        const x=left+groupWidth*index+groupWidth/2+(j-(items.length-1)/2)*(width+8)-width/2;
        const y=scale(value(r));
        svg+=`<rect x="${x}" y="${y}" width="${width}" height="${top+plot-y}" rx="3" fill="${colors[r.budget]}"><title>${esc(shortField(field))} K${r.budget}：${num(value(r),4)}；${r.hits}/${r.episodes}；${r.attempts} 次采样</title></rect><text class="value" x="${x+width/2}" y="${y-7}" text-anchor="middle">${metric==='detection'?r.hits+'/'+r.episodes:num(value(r),metric==='MSE'?3:2)}</text>`;
      });
      svg+=`<text x="${left+groupWidth*(index+.5)}" y="${H-22}" text-anchor="middle">${esc(shortField(field))}</text>`;
    });
    return svg+'</svg>';
  }
  function p1Chart() {
    const rows=D.tables.p1,W=850,H=240,left=160,right=68,min=-120,max=0;
    const x=v=>left+(v-min)/(max-min)*(W-left-right);
    let svg=`<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="P1 O2-lite 四格负向结果"><title>O2-lite 相对静态参照的增益及95%区间</title>`;
    [-120,-90,-60,-30,0].forEach(v=>svg+=`<line x1="${x(v)}" x2="${x(v)}" y1="16" y2="205" stroke="#e5ebf2"/><text x="${x(v)}" y="232" text-anchor="middle">${v}%</text>`);
    rows.forEach((r,i)=>{const y=31+i*48;const gain=r.relative_improvement*100;
      svg+=`<text x="148" y="${y+8}" text-anchor="end">${esc(r.dataset_id==='intel_lab'?'Intel Lab':'Freiburg')} · ${r.budget_id==='fixed_k_4'?'K=4':'20%'}</text><rect x="${x(gain)}" y="${y-6}" width="${x(0)-x(gain)}" height="21" fill="#cd7780" rx="3"/><line x1="${x(r.paired_bootstrap_95_low*100)}" x2="${x(r.paired_bootstrap_95_high*100)}" y1="${y+4}" y2="${y+4}" stroke="#873c48" stroke-width="2"/><text class="value" x="${x(0)+8}" y="${y+8}">${num(gain,2)}%</text>`;
    });return svg+'</svg>';
  }
  function topology() {
    const g=D.tables.lab_geometry,positions=g.physical_positions;
    const x=n=>45+n*52,y=n=>370-n*43;
    let svg='<svg class="chart" viewBox="0 0 480 425" role="img" aria-label="LAB1 原生13节点位置及建模通信边"><title>原生位置；通信边按连接半径建模，非无线实测</title>';
    for(const [a,b] of g.undirected_edges)svg+=`<line class="radio-edge" x1="${x(positions[a][0])}" y1="${y(positions[a][1])}" x2="${x(positions[b][0])}" y2="${y(positions[b][1])}" stroke="#9eb8d5" stroke-width="2" stroke-dasharray="4 4"/>`;
    positions.forEach((p,i)=>svg+=`<g tabindex="0" role="button" data-node="${i}" aria-label="查看索引节点${i}坐标"><circle cx="${x(p[0])}" cy="${y(p[1])}" r="12" fill="#386bba" stroke="#fff" stroke-width="2"/><text x="${x(p[0])}" y="${y(p[1])+4}" text-anchor="middle" style="fill:white;font-size:10px">${i}</text></g>`);
    return svg+'<text x="44" y="405">位置单位：m · 模型半径 '+num(g.radius,2)+' m · 13 个索引节点</text></svg>';
  }
  function overview() {
    const v=C.verdict;
    return head('DECISION BRIEF','AutoRole，现在应该落在哪里？','把整体构想、真实收益、失败机制与可执行的下一步放到同一个证据视图。')+
      `<section class="hero"><div><div class="eyebrow">CURRENT JUDGMENT / 当前判断</div><h2>${esc(v.title)}</h2><p>${esc(v.body)}</p></div><div class="hero-summary"><div><strong>科学目标 · 尚待证明</strong><span>强匹配基线上，慢责任状态是否必要</span></div><div><strong>系统能力 · 已有实测</strong><span>共享 local int8、快动作与慢角色/资源状态</span></div><div><strong>当前动作 · 付费状态报告</strong><span>E2m positive-only 控制已完成；E2n 已完成；E2o 已完成；E2p 已完成；下一步诊断稀疏 onset 启动与信息 / 资源冲突</span></div></div></section>`+
      `<div class="stats"><div class="stat"><label>索引记录</label><strong>${num(D.counts.records,0)}</strong><small>${num(D.counts.contracts,0)} 个非空实验/工程定义 · 非独立样本数</small></div><div class="stat"><label>保留 artifact</label><strong>${num(D.counts.artifacts,0)}</strong><small>元数据与存在性；图表来源单独核验</small></div><div class="stat"><label>动态角色收益</label><strong>尚未确认</strong><small>已有正向子机制，尚缺端到端证据</small></div><div class="stat"><label>核心硬件</label><strong>nRF52840</strong><small>64 MHz · 1 MB Flash · 256 KB RAM</small></div></div>`+
      `<div class="grid">${panel('推荐的论文 / 系统落点',`<p>${esc(v.conclusion)}</p><div class="note blue">${esc(v.guard)}</div>${jump('看三个候选方向','plan/directions')}`)}${panel('已经找到的价值',`<ul class="checklist">${prose('本地自触发状态','北京 8 种子保留固定 burst 收益，并减少采样。')}${prose('观测与消息的时序互补','LAB1 有正向配对区间，但固定时间表也是强解释。')}${prose('可用的时间检测任务','BATADAL count-W24 / EWMA 均通过 7/7 与误报门槛。')}${prose('真实的小板执行能力','共享 local int8 推理、快动作与慢角色/资源状态都有工程基础。')}</ul>`)}</div>`+
      panel('当前证据链的位置',`<div class="phase-strip"><span class="past">数据 / 语义审计</span><span class="current">任务价值 · P1R</span><span>合法自适应</span><span>角色必要性</span><span>部署 / 确认</span></div><p class="muted">代码与硬件资产比较成熟，论文核心证据仍在任务与机制层。索引数量和工程完成度不能代替角色必要性。</p>${jump('查看关键结果','evidence/results')}`)+
      `<div class="note">页面更新于 ${esc(D.as_of)}；已索引实验截至 ${esc(D.evidence_until)}。此页不会把后续计划或未提交实现当成新实验结果。</div>`;
  }
  function system() {
    return head('SYSTEM INTENT','一个模型，按局部信息形成不同责任','集中式训练在主机上完成；每块板运行同一份小模型，行为由观测、收到的消息、历史与资源状态决定。')+
      `<div class="grid">${panel('快 / 慢两条路径',`<ul class="checklist">${prose('快路径：每轮具体动作','sense、compute、report、forward、listen、sleep；所有动作计价，并遵守数据可用时点。')}${prose('慢路径：持续责任与资源状态','谁保持监测历史、谁聚合、谁转发、何时交接；切换需要明确成本和证据。')}${prose('训练与执行边界','主机训练允许全局信息；部署只见合法本地输入和已付费消息，参数在节点间共享。')}${prose('角色必须通过干预','reset / swap / shuffle / freeze 加匹配 direct recurrent，判断角色状态是否因果必要。')}</ul>`)}`+
      `${panel('三层拓扑',`<div class="topology"><div class="layer"><span class="layer-icon">Gₛ</span><div><h3>物理 / 感知</h3><p>真实位置、感知范围与空间相关。无拓扑数据的合成布局单独标记。</p></div></div><div class="layer"><span class="layer-icon">Gᵣ</span><div><h3>网络 / 无线</h3><p>可达性、丢包、延迟和重试；实测、重放、建模不能混称。</p></div></div><div class="layer"><span class="layer-icon">Gᵢ</span><div><h3>已消费的信息</h3><p>实际发送、到达、可见与被决策消费；潜在边不等于信息流。</p></div></div></div>`)} </div>`+
      `<div class="grid">${panel('一个真实几何入口',topology()+`<div class="controls"><label><input type="checkbox" id="radio-toggle" checked> 显示建模通信边</label></div><p id="node-inspector" class="source-box">点击一个节点查看保留坐标。信息消费逐步轨迹尚未接入，图中不画假消息流。</p>${source('lab')}`,'来自 LAB1 记录；固定位置，不用网络布局算法移动节点。')}${panel('可落地与尚缺的部分',`<ul class="checklist">${prose('已存在','本地模型、bounded mailbox、因果 transport、Q7 导出、固件调度与硬件计量入口。')}${prose('当前 dashboard','显示证据和规划；统计图全部由保留结果驱动。')}${prose('未来 simulator 展示','真实 step/replay、节点故障、消息轨迹与因果干预；按已有可视化 roadmap 接入。')}${prose('合成的验证条件','仅在原生校准、空间/时间统计和任务排序通过后，作为受控反事实；cluster 不是永久角色簇。')}</ul><a href="${repoLink('docs/simulator_visualization.md')}">查看 simulator roadmap ↗</a>`)}</div>`;
  }
  function task() {
    return head('PROBLEM FORMULATION','任务太简单，还是任务与机制不匹配？','增加复杂度本身没有价值。合适的任务应让动态责任解决一个强固定方案确实解决不了的问题。')+
      panel('四种已经出现的任务问题',`<ul class="checklist">${prose('静态饱和','平稳空间重建可能被强固定子集解决，角色切换只增加代价。')}${prose('事件短于反应链','EPA 快事件中位时长 1h，t+2 新采样理想情况下只能覆盖约 25.9–28.9% 的事件；这只限制该反应机制。')}${prose('目标依赖未付费历史','18/24 滚动观测要求意味着睡眠节点无法醒来后立即拥有完整目标窗口。')}${prose('目标没有可检测信号','BATADAL 压力规则失败，但全 SCADA 时间累积有效；不能把信息/检测器问题交给角色 learner。')}</ul>`)+
      `<div class="grid">${panel('应保留的任务特征',`<ul class="checklist">${prose('非平稳且可及时响应','变化、故障或漂移持续时间必须与观察—消息—动作链一致。')}${prose('空间互补与局部不确定性','同伴消息应提供本地观测不能替代的信息；给出 no-peer 干预。')}${prose('资源与交接确实昂贵','采样、监听、重试、冷启动与历史迁移统一核算。')}${prose('动态责任可以被证伪','固定冗余、固定哨兵、编译时间表和 direct controller 都必须公平比较。')}</ul>`)}${panel('最小的判断顺序',`<div class="timeline">${[['01','任务能被强检测器完成吗？','先验证信号、标签、截止时间与校准。'],['02','合法局部信息能指导动作吗？','把当前/未来 oracle 与因果 reference 分开。'],['03','自适应超过强固定控制吗？','同一预算、decoder、划分和 evaluator。'],['04','慢角色状态额外有用吗？','相同容量与历史的直接控制加状态干预。']].map(x=>`<div class="timeline-item"><small>${x[0]}</small><h3>${x[1]}</h3><p>${x[2]}</p></div>`).join('')}</div>`)}</div>`+
      panel('可执行的新任务，不靠“更复杂”制造正结果',`<p>优先研究持续监测和故障恢复：一部分节点维护成熟历史，另一部分安全休眠；故障时通过有限消息完成责任接续。将冷启动、历史损失和交接字节显式计价。若固定冗余或简单直接控制已经最好，结果应收缩到那个真实机制。</p><div class="note blue">可以调整 task，但变化之后仍属于新的探索版本；已有负结果保留，新任务必须有新的评估边界。</div>${jump('看下一轮矩阵','plan/experiments')}`);
  }
  function hardware() {
    const r=D.tables.runtime,m=r.measurements,b=r.resources;
    return head('DEPLOYMENT FEASIBILITY','在这块板子上跑，并不荒谬','nRF52840 已执行小型共享整数模型和调度。当前欠缺的是任务收益到完整系统成本的闭环。')+
      `<div class="stats"><div class="stat"><label>板端 CPU</label><strong>64 MHz</strong><small>Arm Cortex-M4F</small></div><div class="stat"><label>Flash / RAM</label><strong>1 MB / 256 KB</strong><small>厂商规格，不等于应用可用预算</small></div><div class="stat"><label>已测最大 step</label><strong>${num(m.maximum_step_nanoseconds/1e6,3)} ms</strong><small>S43 核函数 trace</small></div><div class="stat"><label>主栈最少剩余</label><strong>${num(m.minimum_main_stack_free_bytes,0)} B</strong><small>该实测构建，不泛化到无线系统</small></div></div>`+
      panel('同板、同整数语义的 Runtime 对照',table(['指标','Scalar','Combined'],[
        ['Trace median cycles',num(m.scalar_median_trace_total_cycles,0),num(m.combined_median_trace_total_cycles,0)],
        ['Trace p95 cycles',num(m.scalar_p95_trace_total_cycles,0),num(m.combined_p95_trace_total_cycles,0)],
        ['Flash bytes',num(b.scalar_flash_bytes,0),num(b.combined_flash_bytes,0)],
        ['Static RAM bytes',num(b.scalar_ram_bytes,0),num(b.combined_ram_bytes,0)]
      ])+`<div class="note green">核函数时间为 ${num(m.combined_to_scalar_median_ratio,4)}×，下降 ${num(m.runtime_reduction_percent,2)}%；Flash 增长 ${num(b.flash_growth_percent,3)}%，静态 RAM 未增长。</div><p class="footnote">这是保留的 controller-kernel 构建和 trace；不代表完整 BLE 栈、全系统 p99、任务精度或能耗 Pareto。该工程记录 paper_eligible=false。</p>${source('runtime')}`)+
      `<div class="grid">${panel('已有板端能力',`<ul class="checklist">${prose('共享 int8 / Q7','静态 activation arena、int32 累加与精确 trace 对齐。当前配置 hidden=16、message=8、最多6邻居。')}${prose('调度与周期','两次单板 cadence：64/64 入队、零队列失败和 deadline miss；最大相位误差低于 1ms。')}${prose('双板广播','两板 packet-window 工程验证通过，静默窗口可控；尚无完整 ACK / retry / multihop task 证据。')}${prose('功耗计量入口','已有 PPK2 marker 与电流安全记录；新任务必须重新测完整系统。')}</ul>`)}`+
      `${panel('真正受板子约束的设计',`<ul class="checklist">${prose('主机训练，板上推理','CTDE 训练在主机；板上不承担大型全局 teacher 或大模型训练。')}${prose('短消息与 bounded mailbox','传小表征/统计摘要，限制邻居、缓存、重试与状态维度。')}${prose('无线工作不是免费','监听、拥塞、重试、时延和 payload 都进入预算。')}${prose('可扩展不等于无限扩展','通过跨 N、密度和拓扑实验测泛化，不能靠连线图推断可靠性。')}</ul><a href="https://www.nordicsemi.com/products/nrf52840" target="_blank" rel="noopener">Nordic 官方规格 ↗</a>`)}</div>`;
  }
  function routes() {
    return head('RESEARCH MAP','各条路线的保留价值','失败的机制进入历史，但能够解释任务与系统的负结果仍是当前决策证据。')+
      C.routes.map(r=>panel(r.name,`<p>${esc(r.question)}</p><div class="note ${r.status==='positive'?'green':'blue'}">${esc(r.finding)}</div><dl class="definition"><dt>Insight</dt><dd>${esc(r.insight)}</dd><dt>后续处理</dt><dd>${esc(r.next)}</dd></dl><div>${r.ids.map(routeRecord).join('<br>')}</div>`,'',badge(r.label,r.status))).join('');
  }
  function results() {
    const f=D.tables.frontier;
    const b=D.tables.batadal;
    const e=D.tables.estimator;
    const c=D.tables.covariance;
    const r=D.tables.risk;
    const p=D.tables.prequential;
    const h=D.tables.history;
    const a=D.tables.actionvalue;
    const ca=D.tables.chronological_actionvalue;
    const dw=D.tables.chronological_dwell;
    const dc=D.tables.dwell_ceiling;
    const df=D.tables.dwell_fixed;
    const cc=D.tables.continuous;
    const ts=D.tables.tied_static;
    const tr=D.tables.task_reporting;
    const rf=D.tables.reporting_refresh;
    const pf=D.tables.positive_refresh;
    const rv=D.tables.rendezvous;
    const ack=D.tables.ack_clearing;
    const promise=D.tables.ack_promise;
    const rendezvousTable=rows=>table(['阶段','策略','seed / 丢失率','FN / FP','6h 检出 / 可评估','全部 onset 延迟 h','DATA / ACK / beacon TX bytes','radio TX / RX 子时隙','wake / sleep / switch','sink / beacon 监听','延迟发送机会','计划更新 / lease 授予 / 撤销'],rows.map(x=>[esc(x.phase),esc(x.policy),x.seed+' / '+num(x.erasure_probability,1),x.fn+' / '+x.fp,x.evaluable_detected_within6h+' / '+x.evaluable_onsets,x.onset_delays.map(e=>e.delay_hours===null?'未检出':e.delay_hours).join(', ')||'—',x.data_tx_bytes+' / '+x.ack_tx_bytes+' / '+x.beacon_tx_bytes,x.radio_tx_subslots+' / '+x.radio_rx_subslots,x.radio_wake_events+' / '+x.radio_sleep_events+' / '+x.radio_tx_rx_switches,x.sink_data_listen_slots+' / '+x.beacon_listen_attempts,x.deferred_opportunities,x.receiver_plan_updates+' / '+x.lease_grants+' / '+x.lease_revocations]));
    const reportingTable=rows=>table(['阶段','策略','seed','DATA / ACK 丢失率','FN / FP','6h 检出 / 可评估','DATA + ACK TX bytes','源 ACK 监听','sink 监听','空监听','本地采样尝试'],rows.map(x=>[esc(x.phase),esc(x.policy),x.seed,num(x.erasure_probability,1),x.fn+' / '+x.fp,x.evaluable_detected_within6h+' / '+x.evaluable_onsets,num(x.data_tx_bytes+x.ack_tx_bytes,0),num(x.source_ack_listen_slots,0),num(x.sink_data_listen_slots,0),num(x.sink_listen_without_data_delivery,0),num(x.local_sensing_attempts,0)]));
    return head('QUANTITATIVE EVIDENCE','关键结果，保持原来的单位与对照','每张图只比较兼容的目标；正结果、负结果与不可部署诊断分别解释。')+
      panel('EPA：降低采样率，损失发生在哪里？',`<div class="controls"><div class="segmented" id="metric-control">${[['detection','6h 检出率'],['FPR','误报率'],['MSE','节点 MSE']].map(([v,t])=>`<button data-metric="${v}" class="${v==='detection'?'active':''}">${t}</button>`).join('')}</div></div><div class="legend">${[[1,'#9faec2'],[2,'#4d7ece'],[4,'#1b8a81']].map(([k,c])=>`<span><i class="swatch" style="background:${c}"></i>K=${k} · ${num(k*8760,0)} 次尝试/年</span>`).join('')}</div><div id="epa-chart">${groupedChart(f)}</div><p id="chart-unit" class="footnote">检出率 = 已知 onset 中在 6 小时内检出的事件占比。每组标注分子/分母；预算不同，不能声称等预算算法优越。</p>`+
        table(['场景','K','6h 检出','FPR %','MSE (μg/m³)²','AP','采样尝试'],f.map(r=>[shortField(r.field),'K'+r.budget,r.hits+'/'+r.episodes,num(r.FPR*100,4),num(r.MSE,6),num(r.AP,6),num(r.attempts,0)]))+source('frontier'),'冻结模型、各预算单独在原 fit-year suffix 校准。')+
      panel('阈值上限：事后知道评估真值，也无法补齐差距',table(['场景','K','原检出','事后上限','事件数','共同误报小时上限'],D.tables.threshold.map(r=>[shortField(r.field),'K'+r.budget,r.frozen_detected_within6h,r.oracle_detected_within6h,r.known_onsets,r.common_false_alarm_cap]))+`<div class="note">8 个低采样率格仍落后于冻结或同样获准选阈值的 K4。此表使用评估真值，绝不能把阈值作为部署参数；它只约束当前固定分数族。</div>${source('threshold')}`)+
      panel('EPA：相同付费动作下的 estimator / readout 对照（完整 32 行）',table(['场景','Arm','K','6h 检出','已知','FPR %','MSE (μg/m³)²','AP','采样尝试'],e.rows.map(r=>[shortField(r.field),esc(r.arm),'K'+r.budget,r.hits,r.episodes,num(r.FPR*100,4),num(r.MSE,6),num(r.AP,6),num(r.attempts,0)]))+`<p class="footnote">${esc(e.decision)}。四个 arm、四个场景、K2/K4；没有共同 K2 arm 保留所有强 K4 控制。Gaussian mean 在费城 2022 K2 多检出 1 个事件，2023 K2 则少 1 个，非稳健增益；16 个 hold/linear MSE 均差于 Gaussian。这是中央估计器对照，不是分布式部署、能耗或角色收益。</p><div class="note">保留运行：${num(e.resources.wall_time_seconds,4)} s 总计；峰值 ${bytes(e.resources.peak_rss_bytes)}。随后完成的 full/diagonal covariance 对照在下方保留。</div>${source('estimator')}`)+
      panel('EPA：full / diagonal Gaussian covariance（完整 16 行、8 个配对）',table(['场景','Arm','K','6h 检出','已知','FPR %','MSE (μg/m³)²','AP','采样尝试'],c.rows.map(r=>[shortField(r.field),esc(r.arm),'K'+r.budget,r.hits,r.episodes,num(r.FPR*100,4),num(r.MSE,6),num(r.AP,6),num(r.attempts,0)]))+table(['场景','比较','Δ MSE','检出率差 95% CI（比例）','FPR 不增','任务保留','严格门槛'],c.contrasts.map(r=>[shortField(r.field),esc(r.candidate+' vs '+r.control),num(r.absolute_MSE_change_ug_m3_squared,6),r.interval95.map(v=>num(v,4)).join(' ～ '),r.nonworse_false_alarm?'是':'否',r.observed_primary_preservation?'是':'否',r.strict_superiority_pass?'是':'否']))+`<p class="footnote">${esc(c.decision)}：full covariance 仅在 Chicago K2/K4 的 2/8 格 MSE 更低；其余六格更差，严格任务门槛 0/8、观察保留 2/8。不能把 E0 的 Gaussian 优势归因于 peer covariance；independent Gaussian 仍是强基线，也没有 covariance 年份迁移、角色或能耗 claim。</p><div class="note">保留运行：${num(c.resources.wall_time_seconds,4)} s 总计；峰值 ${bytes(c.resources.peak_rss_bytes)}。随后 42 个周期相位 × 2 个协方差假设的 84 个解析案例已通过；其后的付费 prequential surrogate 仍未给出原生 task gain，详见下表。</div>${source('covariance')}`)+
      panel('source-free exact-Gaussian risk sanity（12 个汇总）',table(['fit','K','assumed truth world','phases','full expected MSE','diagonal expected MSE','wrong − correct risk'],r.rows.map(x=>[esc(x.fit_id),'K'+x.budget,esc(x.truth_world),x.phases,num(x.full_covariance_mean_node_risk,6),num(x.diagonal_covariance_mean_node_risk,6),num(x.mean_wrong_minus_correct_risk,6)]))+`<p class="footnote">单位均为 (μg/m³)²；这是 EXACT ASSUMED MODEL 下的期望风险，不是原生经验 MSE 或区间。full-assumed world 中 full 在 6/6 汇总胜过 diagonal（4.6–68.9%）；diagonal world 中 diagonal 在 6/6 胜过 full。84/84 identity 与 dominance 通过，最大 parity error ${num(r.max_parity_error,15)}。</p><div class="note">仅使用保存的训练 priors 与确定性 tapes：${num(r.resources.elapsed_seconds,4)} s，峰值 ${bytes(r.resources.peak_rss_bytes)}。原生 6/8 的相反排序意味着未验证 Gaussian 合成正结果不能替代原生证据；随后的付费 residual surrogate 也未跨越原生 task gate，且不构成角色或能耗收益。</div>${source('risk')}`)+
      panel('EPA：付费 prequential feedback surrogate（完整 40 行、32 个对照）',table(['场景','Arm','K','6h 检出','已知','FPR %','MSE (μg/m³)²','AP','采样尝试'],p.rows.map(x=>[shortField(x.field),esc(x.arm),'K'+x.budget,x.hits,x.episodes,num(x.FPR*100,4),num(x.MSE,6),num(x.AP,6),num(x.attempts,0)]))+`<p class="footnote">${esc(p.decision)}。付费 feedback 与四个强控制逐格比较；严格任务门槛 ${p.strict_superiority_count_of32}/32，all-control cells ${p.strict_allcontrol_cells}/8。所有 arm 保持同一周期付费动作；这仍是中央估计器的原始 current-raw residual surrogate，不是 rolling truth、角色、能耗或新确认。</p>`+table(['场景','K','feedback MSE','static MSE','feedback / static 检出','平均 full 权重','full / diagonal 等节点归一化损失'],p.adaptation.map(x=>[shortField(x.field),'K'+x.budget,num(x.feedback_MSE,6),num(x.static_MSE,6),x.feedback_hits+' / '+x.static_hits,num(x.mean_full_weight,4),num(x.mean_full_loss,5)+' / '+num(x.mean_diagonal_loss,5)]))+table(['fit prefix','K','静态 full 系数 α'],p.static_weights.map(x=>[esc(x.fit_id),'K'+x.budget,num(x.full_weight,6)]))+`<div class="note">损失只来自采样前预测与随后成功的已付费 selected current observation，并按节点累计/成功数（未见节点为零）后等权平均。α 只在原始 training prefix 的有效 rolling targets 上 in-sample 拟合；没有用 calibration/evaluation truth。运行 ${num(p.resources.wall_time_seconds,6)} s，峰值 ${bytes(p.resources.peak_rss_bytes)}。费城 2023 K2 feedback/static MSE 为 1.810781 / 1.633460；明尼阿波利斯 2023 K2 为 0.286154 / 0.252696。平均 full 权重多为半数以上（约 0.51–0.74），但没有广泛因果错排证明。</div>${source('prequential')}`)+
      panel('EPA：原生付费历史可观测性（E2c，12 行证书审计）',table(['场景','K','策略','6h 检出 / 已知','FPR %','付费尝试','完整尝试 origin·h / 有效 origin·h'],h.rows.map(x=>[shortField(x.field),'K'+x.budget,esc(x.policy),x.hits+'/'+x.episodes,num(x.FPR*100,4),num(x.attempts,0),num(x.exact_origin_hours,0)+' / '+num(x.valid_origin_hours,0)]))+table(['场景','静态证书检出','保存的 Gaussian 对照','对照检出','已知 onset'],h.controls.map(x=>[shortField(x.field),x.certificate_hits,esc(x.control),x.control_hits,x.known_onsets]))+table(['N','K','24h 预算 slots','18 样本上界（非充分）','模型无关完整均值上界','全节点 24h slots','两完整 origins 后 audit slots'],h.cost_bounds.map(x=>[x.nodes,'K'+x.budget,x.available_attempt_slots,x.eligible_origin_upper_bound_necessary,x.exact_complete_origin_upper_bound_necessary,x.exact_all_nodes_window_attempts,x.audit_slots_after_two_fully_attempted_origins]))+`<p class="footnote">18 个成功样本只满足标签 eligibility，不能识别完整 24h 原生均值。K2/K4 的周期证书为 0 是因为没有任何完整 origin-window，不是“没有有用信息”。所有 12 行 FPR=0 仅在原生可用性真实、理想传输下成立；源缺失的负例仍被保留。运行 ${num(h.resources.wall_time_seconds,7)} s，阶段峰值 ${bytes(h.resources.peak_rss_bytes)}。</p><div class="note">同一冻结静态子集原为 Gaussian 选择，不为 certificate 优化；此审计不拒绝所有 warm-up 或所有 Bayesian inference。origin A 的历史不能变成 site B；计算交接尚未测试。它不是角色、radio、能耗或在线奖励结果。</div>${source('history')}`)+
      panel('EPA：训练前缀 action-value pilot（E2d，18 行）',table(['fit 场景','K','当前动作族','FN','FP','正 / 负 valid','INVALID endpoints','Pareto windows','cell 唯一改善'],a.rows.map(x=>[esc(x.fit_id),'K'+x.budget,esc(x.arm),x.FN,x.FP,x.positive_valid+' / '+x.negative_valid,x.invalid_endpoints,x.pareto_wins,x.unique_improving_windows]))+`<p class="footnote">三种当前 action family 仅在已消费 training prefix 中比较；模型、α 与阈值均复用 parent，未来 23h 固定周期。6 个 cell 的唯一改善窗口依次为 0, 0, 0, 0, 1, 1，未有 cell ≥2；这不是 policy、完整 6h 指标、local role 或能耗结果。明尼阿波利斯每 arm 为 44 正、412 负 valid，${num(1152-44-412,0)} 个 INVALID endpoints，不能当作零。</p><div class="note">评分会改变，但 frozen in-sample baseline FN 仅为 0 或 1；没有 FN rescue 不付 FP 代价（Chicago K2 的 −1 FN 伴随 +3 Brier / +5 variance FP）。Chicago K4 variance 的 1152 个评分端点发生变化，报警判定零次翻转（并非没有报警）；这不构成稳健自适应收益或一般机会天花板。运行 ${num(a.resources.wall_time_seconds,7)} s，报告的阶段峰值 ${bytes(a.resources.peak_rss_bytes)}。${esc(a.decision)}。</div>${source('actionvalue')}`)+
      panel('EPA：时间顺序 cold-probe action-value（E2e，6 cell 状态 / 6 arm 行）',table(['fit 场景','K','状态','支持边界'],ca.statuses.map(x=>[esc(x.fit_id),'K'+x.budget,x.status==='complete'?'complete':'unsupported',x.status==='complete'?'50% fit / 25% calibration / 25% cold probe':esc(x.reason)+'；first-half '+(x.support.fit_observations_per_node.filter(v=>v===0).length)+' 个 origin 为零观测']))+table(['fit 场景','K','动作族','FN','FP','正 / 负 valid','Pareto windows','α / threshold'],ca.rows.map(x=>[esc(x.fit_id),'K'+x.budget,esc(x.arm),x.FN,x.FP,x.positive_valid+' / '+x.negative_valid,x.pareto_wins,num(x.parameters.full_weight,6)+' / '+num(x.parameters.threshold,6)]))+`<p class="footnote">仅 Chicago K2/K4 完成：两格合计 2 × 48 个决策 × 3 arms = 288 个 case；每 arm 40 正、1112 负 valid、0 INVALID endpoint，unique Pareto wins 均为 0。Philadelphia 的 11 个 origin 中 1 个首半段零观测、Minneapolis 的 7/7 全零为 prespecified insufficient support，保留为 unsupported / null，而不是零收益或反证。</p><div class="note">模型和 baseline 都在原已消费 prefix 的前 50% 新拟合，阈值仅用后续 25% calibration；最终 25% cold probe 不参与 fit。它不证明 overfit 因果、不打开新确认数据，也不是 local role、energy 或部署策略结论。运行 ${num(ca.resources.wall_time_seconds,7)} s；gate ${num(ca.resources.gate_wall_time_seconds,7)} s；报告阶段峰值 ${bytes(ca.resources.peak_rss_bytes)}。${esc(ca.decision)}。</div>${source('chronological_actionvalue')}`)+
      panel('EPA：24 小时持有分支（E2f，8 arm 行）',table(['fit 场景','K','动作族','FN','FP','正 / 负 valid','INVALID','分别优于两控制的窗口','cell 唯一窗口'],dw.rows.map(x=>[esc(x.fit_id),'K'+x.budget,esc(x.arm),x.FN,x.FP,x.positive_valid+' / '+x.negative_valid,x.invalid_endpoints,x.pareto_wins_both_controls,x.unique_improving_windows]))+`<p class="footnote">已消费 Chicago cold probe：2 × 48 决策 × 4 arms = 384 个 case。K2 的 Brier、K4 的 variance 各有 1 个同时严格 Pareto 优于两控制的窗口；两个预算的唯一窗口分别为 1、1，均未达到各至少 2 的门槛。总 FN / FP 上没有 held arm 优于逐小时 periodic；窗口数不等同于总体收益。</p><div class="note">public periodic 每小时轮换；compiled periodic hold、variance 与 Brier 持有其预决策子集 24h。同一初始子集不意味着 D1 与 D24 是同一策略。阈值按连续 periodic 校准，此处是固定分支干预，不是重新校准的闭环持有策略，也不是因果 learner、角色、能耗或新确认。运行 ${num(dw.resources.wall_time_seconds,7)} s，gate ${num(dw.resources.gate_wall_time_seconds,7)} s，最长阶段 ${num(dw.resources.max_stage_seconds,7)} s，报告阶段峰值 ${bytes(dw.resources.peak_rss_bytes)}。${esc(dw.decision)}。</div>${source('chronological_dwell')}`)+
      panel('EPA：精确 D24 hindsight 机会上界（E2g）',table(['K','完整枚举窗口','零误差证明剪枝','每窗口子集','双控制改善窗口'],dc.cells.map(x=>['K'+x.budget,x.enumerated,x.pruned,x.subsets,x.improving_windows+' / 48']))+table(['K','窗口 / 小时','public FN / FP','compiled FN / FP','最佳 FN / FP','双控制获胜子集数'],dc.windows.map(x=>['K'+x.budget,x.index+' / '+x.decision_hour,x.public.fn+' / '+x.public.fp,x.compiled.fn+' / '+x.compiled.fp,x.best_fn+' / '+x.best_fp,x.winning_subsets]))+`<p class="footnote">每预算 4 个窗口枚举全部子集，合计 4 × (28 + 70) = 392 个 subset-window case；其余 44 个窗口因至少一个控制零误差而证明无法严格同时改进。每预算 3 个窗口有机会，对照 E2f 启发式各 1 个；候选弱不等于机会不存在。</p><div class="note">这是使用未来信息的非法 hindsight 诊断，不是 teacher、训练目标、因果策略、local role、能耗或新确认；剪枝窗口未计算全部固定子集，故不是完整固定子集前沿。E2h 已补算各预算 4 个候选的其余窗口；总体吸收不等同于逐窗口吸收。运行 ${num(dc.resources.wall_time_seconds,7)} s，gate ${num(dc.resources.gate_wall_time_seconds,7)} s，最长阶段 ${num(dc.resources.max_stage_seconds,7)} s，报告峰值 ${bytes(dc.resources.peak_rss_bytes)}。${source('dwell_ceiling')}</div>`)+
      panel('EPA：固定子集总体控制检查（E2h）',table(['K','public FN / FP','compiled FN / FP','完整候选','下界剪枝'],df.cells.map(x=>['K'+x.budget,x.controls.public_periodic.fn+' / '+x.controls.public_periodic.fp,x.controls.compiled_periodic_hold.fn+' / '+x.controls.compiled_periodic_hold.fp,x.candidates,x.pruned]))+table(['K','固定子集','FN / FP','双控制获胜窗口','public 受损窗口'],df.rows.map(x=>['K'+x.budget,x.subset.join(', '),x.fn+' / '+x.fp,x.wins_both_indices.join(', ')||'—',x.public_harm_indices.join(', ')||'—']))+`<p class="footnote">每预算 4 个固定候选总体均优于 public；8 × 48 = 384 cut 行，32 行复用、352 行补算，其余 90 个子集由非负误差下界排除。K4 没有固定子集赢下全部 3 个 oracle 正窗口：总体吸收不等于逐窗口吸收。</p><div class="note">固定子集由 hindsight 筛选，不是合法部署基线；每个窗口重置 paid history，非连续持有策略。仅证明相对 public 的固定子集总体存在性，不是完整固定子集前沿，也不证明角色、能耗或新确认。E2i 已进行训练 / 校准选择的连续控制比较，不能直接与重置分支比较。运行 ${num(df.resources.wall_time_seconds,7)} s，gate ${num(df.resources.gate_wall_time_seconds,7)} s，最长阶段 ${num(df.resources.max_stage_seconds,7)} s，报告峰值 ${bytes(df.resources.peak_rss_bytes)}。${source('dwell_fixed')}</div>`)+
      panel('EPA：连续 cold 控制比较（E2i）',table(['K','选择静态子集','候选 / 最佳平局'],cc.selections.map(x=>['K'+x.budget,x.subset.join(', '),x.candidates+' / '+x.best_ties]))+table(['K / 阶段','策略','FN / FP','MSE','未选节点 MSE','6h 检出 / 可评估','尝试 / 成功'],cc.rows.map(x=>['K'+x.budget+' / '+esc(x.phase),esc(x.policy),x.fn+' / '+x.fp,num(x.mse,6),num(x.unselected_mse,6),x.evaluable_detected_within6h+' / '+x.evaluable_onsets,x.attempts+' / '+x.successes]))+`<p class="footnote">校准 / probe 分别 118 / 52 正、1316 / 1382 负有效小时，均排除 24 小时暖机。K4 Brier probe 为 0 FN / 7 FP，public 0 / 14、训练校准选定 static 0 / 22，均检出 2 / 2 可评估事件；但 Brier MSE 高于 public。K2 没有动态策略同时严格优于两控制。</p><div class="note">这是已消费数据上的有界描述性结果，不是显著性、角色、能耗或新确认。K4 Brier 对 public 的配对 FP-rate 95% 区间 [-0.016268, 0]、对 static [-0.034237, 0.001408] 均包含零；正事件块不足 5，FNR 区间不支持。静态最佳平局 K2 4 / 28、K4 16 / 70，按索引选择，不能声称所有静态均失败。连续运行不同于 E2h 重置分支，不可直接比较。E2j 已完成保存评分交叉及全部静态平局重放，暂不训练 learner。运行 ${num(cc.resources.wall_time_seconds,7)} s，gate ${num(cc.resources.gate_select_seconds,7)} + ${num(cc.resources.gate_rollout_seconds,7)} s，最长阶段 ${num(cc.resources.max_stage_seconds,7)} s，报告峰值 ${bytes(cc.resources.peak_rss_bytes)}。${source('continuous')}</div>`)+
      panel('EPA：保存评分的阈值交叉审计（E2j）',table(['阶段','评分策略','阈值来自','阈值','FN / FP'],cc.score_audit.crossings.filter(x=>x.budget===4&&['public_periodic','threshold_brier'].includes(x.score_policy)&&['public_periodic','threshold_brier'].includes(x.threshold_policy)).map(x=>[esc(x.phase),esc(x.score_policy),esc(x.threshold_policy),num(x.threshold,6),x.fn+' / '+x.fp]))+`<div class="note">固定点的描述性差异仍然真实，但不能归因于采样动作：periodic 使用 Brier 阈值时，校准仍为 0 / 13，probe 为 0 / 7，与 Brier 自身 0 / 7 相同；periodic 自身阈值 probe 为 0 / 14。Brier 评分使用 periodic 阈值则为校准 0 / 17、probe 0 / 11。该 post-hoc 对照不重拟合阈值、不重放原生数据，不是新确认或部署决策。已记录静态最佳平局 K2 4 / 28、K4 16 / 70；平局候选连续重放已完成；不能用 probe 结果反选合法基线。${source('continuous')}</div>`)+
      panel('EPA：全部预 probe 静态平局敏感性（E2j）',table(['K','成员数','原选择完整行一致'],ts.cells.map(x=>['K'+x.budget,x.members,x.original_member_parity?'是':'否']))+table(['K','子集','校准 FN / FP','probe FN / FP','校准 / probe MSE','probe 6h 检出','校准 / probe 尝试与成功'],ts.rows.map(x=>['K'+x.budget,x.subset.join(', '),x.calibration.fn+' / '+x.calibration.fp,x.probe.fn+' / '+x.probe.fp,num(x.calibration.mse,5)+' / '+num(x.probe.mse,5),x.probe.evaluable_detected_within6h+' / '+x.probe.evaluable_onsets,x.calibration.attempts+' / '+x.calibration.successes+'；'+x.probe.attempts+' / '+x.probe.successes]))+`<p class="footnote">20 个成员均由 probe 前等排名确定：K2 4 个、K4 16 个；原选成员完整校准与 probe 行均精确一致。K2 probe FN 0–3、FP 3–14；K4 FN 0–2、FP 7–26，每个成员 2 / 2 可评估事件检出。</p><div class="note">K2 [1,4] 为 0 / 14，K4 [2,3,4,5] 为 0 / 7，与 Brier 自身固定点相同；这只是事后描述，不能按 probe 反选合法基线。更换子集同时改变采样历史和阈值，不能单独归因于其中之一；不是角色、能耗、新确认或独立复现。E2m positive-only 控制已完成；E2n 付费 rendezvous 已完成；下一步检查根因和强 MAC 控制，不继续阈值调优。运行 ${num(ts.resources.wall_time_seconds,7)} s，gate ${num(ts.resources.gate_wall_time_seconds,7)} s，最长阶段 ${num(ts.resources.max_stage_seconds,7)} s，报告峰值 ${bytes(ts.resources.peak_rss_bytes)}。${source('tied_static')}</div>`)+
      panel('EPA：付费本地任务状态报告（E2k，完整 36 行）',reportingTable(tr.rows)+`<p class="footnote">probe 无丢失时 periodic 与 heartbeat 均为 2 FN / 2 FP，TX 分别 157,464 / 52,839 bytes；20% 丢失各 seed 的配对结果完整保留上表。calibration 20% 时 heartbeat 的 FN 为 0 / 4 / 6，periodic 为 0 / 2 / 4，后两种子多 2 FN。transition-only 不刷新并在 6h 过期，是消融而非协调收益的强基线：无丢失时 calibration / probe 分别有 87 / 38 FN，尽管 6h onset 均检出。</p><div class="note">所有策略每阶段都付费全部 11,664 次本地采样及 5,832 次 sink 监听；无丢失三种 seed 是重复而非独立复现。字节和丢失是合成单跳传输，不是实测无线、能耗、角色或 learner 收益；不要以弱的无刷新消融证明协调价值。E2m positive-only heartbeat 控制已完成；E2n 已完成；E2o 已完成；E2p 已完成；下一步诊断稀疏 onset 启动与信息 / 资源冲突。运行 ${num(tr.resources.wall_time_seconds,7)} s，gate ${num(tr.resources.gate_wall_time_seconds,7)} s，最长阶段 ${num(tr.resources.max_stage_seconds,7)} s，报告峰值 ${bytes(tr.resources.peak_rss_bytes)}。${source('task_reporting')}</div>`)+
      panel('EPA：六小时 refresh 控制（E2l，完整 36 行）',reportingTable(rf.rows)+`<p class="footnote">probe 无丢失时 age / public 为 6 FN / 9 FP、52,488 TX bytes，transition heartbeat 为 2 / 2、52,839 bytes；20% 丢失下各 seed 和 calibration 结果见上表。E2k 中 heartbeat 相对逐小时 periodic 在 calibration 的两个丢失 seed 各多 2 FN，该风险仍保留；此处 age 与 public 控制也并非等流量。</p><div class="note">保存结果验证 ${rf.parity.retained_heartbeat_exact_rows} 个 heartbeat 行与 E2k 精确一致、${rf.parity.zero_loss_age_public_exact_pairs} 个零丢失 age / public 配对一致。无丢失 seed 不是独立重复；全部本地采样与 sink 监听均未减少。这是已消费 Chicago 数据与合成链路上的解析对照，不是角色、能耗、实测无线或新确认；E2m positive-only heartbeat 控制已完成，E2n 已完成；E2o 已完成；E2p 已完成；下一步诊断稀疏 onset 启动与信息 / 资源冲突。运行 ${num(rf.resources.wall_time_seconds,7)} s，gate ${num(rf.resources.gate_wall_time_seconds,7)} s，最长阶段 ${num(rf.resources.max_stage_seconds,7)} s，报告峰值 ${bytes(rf.resources.peak_rss_bytes)}。${source('reporting_refresh')}</div>`)+
      panel('EPA：positive-only heartbeat 控制（E2m，完整 36 行）',reportingTable(pf.rows)+`<p class="footnote">probe 无丢失时 heartbeat / positive-only 均为 2 FN / 2 FP，TX 分别 52,839 / 2,133 bytes；20% 丢失的三组 seed 也逐对保持 FN / FP，TX 为 64,018 / 64,064 / 64,656 对 2,760 / 2,765 / 2,749 bytes。calibration 全部行保留，E2k 相对逐小时 periodic 的两组 +2 FN 风险没有消失。</p><div class="note">${pf.parity.positive_path_exact_pairs} 个 positive-path 配对一致、${pf.parity.retained_control_exact_rows} 个旧控制行一致，${pf.parity.strict_tx_savings_pairs} 个配对 TX 严格减少；这是固定时隙、逐时丢失的任务特定解析结果，不是所有 cache 状态一致。所有策略仍需每阶段 11,664 次本地感知、5,832 次 sink 监听；positive-only 的空监听更多。合成字节不等于实测无线、能耗、角色或新颖性证明。E2n 已完成；E2o 已完成；E2p 已完成；下一步诊断稀疏 onset 启动与信息 / 资源冲突。运行 ${num(pf.resources.wall_time_seconds,7)} s，gate ${num(pf.resources.gate_wall_time_seconds,7)} s，最长阶段 ${num(pf.resources.max_stage_seconds,7)} s，报告峰值 ${bytes(pf.resources.peak_rss_bytes)}。${source('positive_refresh')}</div>`)+
      panel('EPA：付费 rendezvous（E2n，完整 48 行）',rendezvousTable(rv.rows)+`<p class="footnote">probe 无丢失：dense 1 / 1、sparse2 6 / 4、sparse3 6 / 4、paid watch 7 / 1 FN / FP；paid watch TX 5,157 bytes 中 beacon 3,159 bytes。calibration 无丢失 paid watch 9 / 1，对 sparse3 8 / 1；有丢失时结果混合，未见一致优势。固定两小时控制是质量—成本权衡的强控制。</p><div class="note">所有节点仍付费本地感知；合成同步时隙和无线子时隙不等于实测能耗或 RI-MAC。此轮轮换 owner 与 E2m 不同，不能要求旧行配对一致；不支持 learner、角色、新颖性或新确认主张，也不关闭所有路线。E2o 已完成；E2p 已完成；下一步诊断稀疏 onset 启动与信息 / 资源冲突。运行 ${num(rv.resources.wall_time_seconds,7)} s，gate ${num(rv.resources.gate_wall_time_seconds,7)} s，最长阶段 ${num(rv.resources.max_stage_seconds,7)} s，报告峰值 ${bytes(rv.resources.peak_rss_bytes)}。${source('rendezvous')}</div>`)+
      panel('EPA：ACK lease clearing（E2o，完整 60 行）',rendezvousTable(ack.rows)+`<p class="footnote">probe 无丢失 ACK clearing 6 / 1 FN / FP、1,944 TX bytes、4,248 RX 子时隙，对 sparse2 6 / 4、1,944 bytes、3,888 RX。calibration 无丢失为 7 / 0 对 7 / 9，但 RX 4,616 对 3,888；20% 丢失 probe 的 seed 结果分别为 8 / 4、8 / 0、8 / 3，对 sparse2 6 / 4、8 / 0、8 / 4，质量损害与收益混合。calibration seed 05 仅 2 / 3 onset 在 6h 内检出。</p><div class="note">${ack.parity.retained_rendezvous_exact_rows} 个 E2n 控制行完整一致。lease 来自已付 ACK 和公共协议，不增加 beacon，也不读取实际接收端唤醒状态；额外 RX 并非免费。全部本地感知每阶段仍为 11,664 次；未通告的 sink reset 不在保证内。独立的保存协议重建核对了 12 行 / 1,479 次 DATA 事务，但不是独立原生复现。丢失 seed 04 的 probe 第 473–474 小时，sparse2 的过时 origin 3 正缓存凑成了报警票数；较早诚实清除后，其他当前正节点尚未报告，反而漏报。这暴露了当前全局信息缺口，不应靠调阈值掩盖。零丢失 seed 是重复而非独立样本；每小时计划更新和 lease 操作是逻辑次数，不是 CPU 周期。此合成解析对照不是角色、新颖性、实测能耗或新确认；下一步先诊断边际休眠 / 控制冲突，不训练 learner 或继续调阈值。运行 ${num(ack.resources.wall_time_seconds,7)} s，gate ${num(ack.resources.gate_wall_time_seconds,7)} s，最长阶段 ${num(ack.resources.max_stage_seconds,7)} s，报告峰值 ${bytes(ack.resources.peak_rss_bytes)}。${source('ack_clearing')}</div>`)+
      panel('EPA：ACK shared promise（E2p，完整 72 行）',rendezvousTable(promise.rows)+table(['阶段 / seed / 丢失率','promise offer / decode / extension','未计费尾部小时 / 截断'],promise.rows.filter(x=>x.policy==='ack_promise2').map(x=>[esc(x.phase)+' / '+x.seed+' / '+num(x.erasure_probability,1),x.promise_offers+' / '+x.promise_decodes+' / '+x.promise_extensions,x.boundary.unpaid_tail_hours+' / '+(x.boundary.costs_horizon_censored?'是':'否')]))+`<p class="footnote">probe 无丢失与 ACK clearing 同为 6 / 1 FN / FP，但 TX 2,232 对 1,944 bytes、RX 4,288 对 4,248 子时隙；calibration 同为 7 / 0，TX 4,681 对 4,077，RX 4,688 对 4,616。20% 丢失 probe 三 seed 为 8 / 4、8 / 0、8 / 2，对 clearing 8 / 4、8 / 0、8 / 3；仅最后一组少 1 个 FP 小时。calibration 六配对 FN / FP 均相同，丢失 seed 05 仍只在 6h 内检出 2 / 3 onset。</p><div class="note">${promise.parity.retained_rendezvous_exact_rows} 个旧控制行完整一致。每个 ACK 增加 4 bytes，包含丢失 ACK 和零 deadline；最后正状态清除或 ACK 丢失也不能撤销已承诺 RX。事后机制诊断：${promise.posthoc_attribution.paired_rows} 个配对中新增正状态报告为 ${promise.posthoc_attribution.extra_positive_reports}，${promise.posthoc_attribution.exact_alarm_paths} 条完整报警轨迹相同；可构造的机会未在当前任务激活。独立保存协议重建核对了 12 行 / 1,480 次 DATA 事务，不是独立原生复现。12 个真实行未计费尾部均为 0、无截断；source-free 测试另有 5h 尾部。合成 15-byte ACK 放入 16-byte 子时隙，丢失率不随长度变化；不是角色、新颖性、实测能耗或新确认。另据原配置的条件容量核对：无丢失、每跳预留 2 ms、最大三跳时，N=41 / K=8 的全局串行上界为逐条路由 288 ms、树汇总 128 ms，均小于原 300 ms 截止；这不是原生质量、能耗或丢包结果（见 tests/test_event_network.py）。下一步核对真正时间对齐的空间共享推理任务，不继续 ACK 参数补救、收紧截止时间或盲目训练 learner。运行 ${num(promise.resources.wall_time_seconds,7)} s，gate ${num(promise.resources.gate_wall_time_seconds,7)} s，最长阶段 ${num(promise.resources.max_stage_seconds,7)} s，报告峰值 ${bytes(promise.resources.peak_rss_bytes)}。${source('ack_promise')}</div>`)+
      panel('P1 O2-lite：全部负结果',p1Chart()+table(['数据 / 预算','静态 MSE','O2-lite MSE','原表相对增益'],D.tables.p1.map(r=>[esc(r.dataset_id+' / '+r.budget_id),num(r.reference_test_mse,6),num(r.o2_lite_test_mse,6),pct(r.relative_improvement,3)]))+`<p class="footnote">误差条为原表的 paired bootstrap 95% 区间。相对增益直接取 summary.csv 的 relative_improvement，不用表中 MSE 均值二次推导。</p>${source('p1')}`)+
      panel('BATADAL：中央时间累积有明确正向任务信号',table(['Arm','事件检出','False emissions / 1000h','平均删失延迟 h','F1'],b.map(r=>[esc(r.arm),r.hits+'/'+r.episodes,num(r.false_per_1000,6),num(r.mean_delay,3),num(r.F1,6)]))+`<p class="footnote">安全时段分母为 3661 h；count-W24 与 EWMA 的真实 gate 都为 PASS。中央 all-SCADA、消费过的开发集、模拟水网；角色与无线收益未验证。</p>${source('batadal')}`)+
      panel('LAB1：四个复现格的消息时序互补',table(['Roster','训练 seed','MSE 改善 %','绝对改善','3日配对95%区间'],D.tables.lab.map(r=>[r.roster,r.seed,num(r.gain_percent,5),num(r.absolute_gain,6),r.interval95.map(v=>num(v,6)).join(' ～ ')]))+`<p class="footnote">staggered vs static pair 的 pooled 结果；湿度等单通道区间可能跨零，不能声称所有节点/通道都改善。收益仍可能由固定时序实现。</p>${source('lab')}`)+
      panel('北京：保留每个 transport seed 的结果',`<p class="intro">完整 64 行保留在派生数据中。下表逐 seed 显示 portable_local_state_wake；8/8 优于无 burst，采样/通信为模拟工作量。</p>`+table(['Decoder','Seed','MSE','采样次数','TX bytes','RX bytes'],D.tables.beijing.filter(r=>r.policy==='portable_local_state_wake').map(r=>[esc(r.decoder),r.transport_seed,num(r.full_field_mse,6),num(r.sensing_attempts,0),num(r.total_tx_bytes,0),num(r.total_rx_bytes,0)]))+source('beijing'));
  }
  function recordControls(archived=false) {
    const families=[...new Set(D.ledger.map(r=>r.family))].sort();
    return `<div class="controls"><input id="record-search" aria-label="搜索实验" placeholder="搜索实验 ID、状态、insight 或日期"><select id="family-filter" aria-label="选择路线"><option value="">所有路线</option>${families.map(f=>`<option>${esc(f)}</option>`).join('')}</select></div><div id="ledger-table" data-archived="${archived}"></div>`;
  }
  function ledger() {
    return head('EXPERIMENT EXPLORER','完整实验台账','读取唯一 EXPERIMENT_INDEX.jsonl 的派生快照；记录包括实验、失败执行、分析与工程验证，不能当作独立统计样本。')+
      panel('搜索、筛选并打开证据详情',recordControls())+
      `<div class="note blue">点击实验 ID 可查看原状态、结论、commit、配置和所有 artifact。已从工作树移除的历史配置会标为“Git 历史”，而不是制造失效入口。</div>`;
  }
  function insights() {
    return head('ROOT-CAUSE REVIEW','为什么当前没有稳定角色收益？','这些解释来自不同任务与对照，不把一个数据集的失败扩展为整个方向不可能。')+
      C.insights.map(([t,p],i)=>panel(String(i+1).padStart(2,'0')+' · '+t,`<p>${esc(p)}</p>`)).join('')+
      panel('目前最值得排除的解释',`<p>16 行 covariance 对照未让 full cross-node reconstruction 成为共同解释：仅 Chicago 的 K2/K4 MSE 更低，严格任务门槛 0/8。E2c 确认证书不等于全局真值；E2d 未有 cell ≥2，E2e 的两个完整 cold-probe cell 也均为 0 unique Pareto wins，四格 explicit unsupported 不能算作零收益。事后 oracle 不能当因果。</p>${jump('实验 E2e','plan/experiments')}`);
  }
  function directions() {
    return head('OPPORTUNITY REVIEW','三个可落地的候选方向','排名是基于现有证据与实现复用的内部判断，未测假设不会显示成成功实验。')+
      C.directions.map(r=>`<article class="plan-card"><header><span class="rank">0${r.rank}</span><div><div class="chips">${badge(r.status,'open')}</div><h2>${esc(r.title)}</h2><p>${esc(r.story)}</p></div></header><dl class="definition">${[['问题',r.problem],['机制',r.mechanism],['已有依据',r.evidence],['最近对照',r.closest],['最小实验',r.probe],['主要指标',r.metrics],['继续条件',r.success],['停止 / 转向',r.kill],['最终落点',r.landing],['不确定性',r.risk]].map(([k,v])=>`<dt>${k}</dt><dd>${esc(v)}</dd>`).join('')}</dl></article>`).join('')+
      `<div class="note blue">E2j 阈值交叉与静态平局敏感性均已完成；后续转向付费消息和故障状态机制，保留强解析与直接控制，不用阈值调优重开。</div>`;
  }
  function experiments() {
    return head('EXECUTION ROADMAP','下一轮实验如何回答问题？','先做能改变路线判断的小实验，再投入训练、系统实现与确认。')+
      C.experimentPlan.map(e=>panel(e.step+' · '+e.title,`<dl class="definition"><dt>要解决什么</dt><dd>${esc(e.purpose)}</dd><dt>对照设计</dt><dd>${esc(e.design)}</dd><dt>资源约束</dt><dd>${esc(e.cost)}</dd><dt>结果后动作</dt><dd>${esc(e.decision)}</dd></dl>`,'',badge(e.state,'open'))).join('')+
      panel('当前研究状态',`<div class="source-box"><strong>当前 experiment：</strong>${esc(D.state.current_experiment?.id)}<br><strong>阶段：</strong>${esc(D.state.current_experiment?.stage)}<br><strong>最新决定：</strong>${esc(D.state.latest_decision?.status)}</div><p class="footnote">从 ACTIVE_RESEARCH_STATE.yaml 提取；当前状态与已索引证据分开呈现，不把计划或实现写成测量结果。</p>`);
  }
  function blockers() {
    return head('OPEN QUESTIONS','障碍与推进条件','主要障碍是科学证据链和公平对照；人工硬件操作是某些路径的物理前提。')+
      panel('当前必须解决的五项',`<ul class="checklist">${prose('任务与动态信息价值','强固定方法是否已足够？存在的 oracle 机会是否可以合法预测？')}${prose('共享模型与数据适配','原生坐标直接用；无拓扑数据的合成要校准和验证。异构 SCADA 不能直接当成同构传感场。')}${prose('评估边界','开发集已被多轮查看。最终 claim 必须基于新的冻结边界，不能边看 test 边修设计。')}${prose('成本完整性','传感、监听、重试、历史暖机、计算、交接分别计价；几何不代替 radio measurement。')}${prose('角色必要性','与相同输入/容量/历史/更新频率的 direct controller 比较并做状态干预。')}</ul>`)+
      `<div class="grid">${panel('机器与执行资源',`<p>此前桌面卡顿约束继续生效：实验串行、小段、单数值线程、低 CPU / I/O 优先级。此 dashboard 只读取已有证据，未启动训练、原生评估或物理实验。</p><div class="note">自动化任务不能为了达到阶段标签忽略用户机器的可用性。并行只用于本次轻量只读证据与网络检索。</div>`)}`+
      `${panel('人工操作的边界',`<p>接线、上电、探头、刷板、BLE/PPK2 实测需要相应硬件授权与实际设备。单条硬件路径阻塞时，可以继续主机语义、模型与构建工作。</p><p class="footnote">当前 state 的 hard_blockers：${D.state.hard_blockers?.length?'请检查 state':'空；不表示最终所有部署前提已满足'}</p>`)}</div>`;
  }
  function papers() {
    return head('LITERATURE RADAR','近期论文给出的具体启示','既有条目的文献核验日 '+C.literatureVerifiedOn+'；新增主来源单独标注核验日，不重写早期文献的核验口径。')+
      C.papers.map(p=>panel(p.title,`<div class="paper-card"><div class="paper-meta">${esc(p.date)} · ${esc(p.status)}${p.verifiedOn?' · 新增核验 '+esc(p.verifiedOn):''}</div><dl class="definition"><dt>核心机制</dt><dd>${esc(p.method)}</dd><dt>作者结果</dt><dd>${esc(p.result)}</dd><dt>可借鉴点</dt><dd>${esc(p.use)}</dd><dt>迁移边界</dt><dd>${esc(p.limit)}</dd></dl><p><a href="${esc(p.url)}" target="_blank" rel="noopener">打开原始论文 ↗</a></p></div>`)).join('')+
      `<div class="note">“哨兵 + 局部唤醒”“稀疏统计消息”“地理 cluster”都已有接近工作。AutoRole 的新贡献必须落在明确的机制与测量上；cluster 在合成/协调中不等于永久角色簇。</div>`;
  }
  function archive() {
    return head('HISTORY & RETENTION','归档的是执行方向，不是销毁证据','负结果与工程验证仍能解释当前路线。这里的“历史”表示不直接驱动下一步，不表示 artifact 无效。')+
      C.archived.map(([t,p])=>`<details><summary>${esc(t)} ${badge('历史处理')}</summary><p>${esc(p)}</p></details>`).join('')+
      panel('其余历史记录',recordControls(true),'精选路线之外的记录；可以按实验 ID、日期或关键词搜索。');
  }
  function provenance() {
    return head('EVIDENCE CONTRACT','这个页面的数据从哪里来？','HTML 是一个可再生成的阅读视图，不会注册新实验，也不会代替唯一证据索引。')+
      panel('来源与口径',`<dl class="definition"><dt>唯一索引</dt><dd><a href="${repoLink('EXPERIMENT_INDEX.jsonl')}">EXPERIMENT_INDEX.jsonl</a></dd><dt>状态文件</dt><dd><a href="${repoLink('ACTIVE_RESEARCH_STATE.yaml')}">ACTIVE_RESEARCH_STATE.yaml</a></dd><dt>来源登记</dt><dd><a href="${repoLink('configs/datasets/sources.yaml')}">configs/datasets/sources.yaml</a></dd><dt>派生视图更新</dt><dd>${esc(D.as_of)}</dd><dt>证据最后日期</dt><dd>${esc(D.evidence_until)}</dd><dt>构建时 HEAD</dt><dd><code>${esc(D.commit)}</code></dd><dt>分支</dt><dd>${esc(D.branch)}</dd><dt>artifact 覆盖</dt><dd>${D.counts.artifacts} 个唯一路径；${D.counts.missing_artifacts} 个本地缺失。存在性检查不等于全部哈希重验。</dd></dl>`)+
      panel('图表所用的原始 artifact',table(['实验 ID','原路径','校验'],D.tables.checked_artifacts.map(a=>[esc(a.id),`<a href="${repoLink(a.path)}">${esc(a.path)}</a>`,badge('大小 / SHA 匹配','positive')])))+
      panel('如何更新与独立查看',`<div class="source-box"><code>OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n19 ionice -c3 .venv/bin/python scripts/evidence/build_research_dashboard.py --as-of YYYY-MM-DD</code></div><p class="footnote">输出根目录 AutoRole_research_dashboard.html 与 dashboard/evidence-data.js。完整 HTML 含图表和所有台账摘要，可直接双击离线阅读；原始 artifact 的链接在当前仓库内解析，外部复制后路径可能不可用。</p><p class="footnote">保留未提交工作：${D.dirty_paths.length} 条构建时 Git 状态。不在这个页面重跑旧实验、打开 held 数据或更新实验阈值。</p>`)+
      panel('可靠性边界',`<ul class="checklist">${prose('数据和判断分开','表中的数字来自保留 artifact；路线排名、任务设计与下一步是当前内部判断。')}${prose('正负结果均保留','错误或中止输出不进入主图；执行失败保留在台账，不能作为算法负结果。')}${prose('不同层级不混称','模拟字节不等于测量能耗；HIL pass 不等于任务获益；非法 oracle 不等于可部署 teacher。')}${prose('没有伪造实时 simulator','本页只展示证据与结构；真实消息轨迹与手动故障的计算反馈留给正式 simulator 接口。')}</ul>`);
  }
  const renderers={ 'overview/verdict':overview,'overview/system':system,'overview/task':task,'overview/hardware':hardware,
    'evidence/routes':routes,'evidence/results':results,'evidence/ledger':ledger,'evidence/insights':insights,
    'plan/directions':directions,'plan/experiments':experiments,'plan/blockers':blockers,
    'library/papers':papers,'library/archive':archive,'library/provenance':provenance };
  window.AutoRoleDashboardModel={parseRoute,filterRecords,groupedChart,renderers,escape:esc};
  if(typeof document==='undefined')return;
  let currentMetric='detection',page=0,recordRows=[];
  function renderLedger() {
    const target=document.getElementById('ledger-table');if(!target)return;
    recordRows=filterRecords(D.ledger,document.getElementById('record-search').value,document.getElementById('family-filter').value,target.dataset.archived==='true');
    const count=20;page=Math.min(page,Math.max(0,Math.ceil(recordRows.length/count)-1));
    const shown=recordRows.slice(page*count,(page+1)*count);
    target.innerHTML=table(['日期 / 路线','实验 ID / 结果状态','结论摘要'],shown.map(r=>[
      `${esc(r.date)}<br><span class="source-id">${esc(r.family)}</span>`,
      `<button class="record-button" data-record="${esc(r.id)}">${esc(r.id)}</button><br><span class="source-id">${esc(r.status||r.lifecycle)}</span>`,
      `<span style="white-space:normal;font-family:inherit">${esc(r.summary?.slice(0,230) || '原记录没有摘要')}${r.summary?.length>230?'…':''}</span>`
    ]))+`<div class="pagination"><span>${recordRows.length} 条 · 第 ${page+1} / ${Math.max(1,Math.ceil(recordRows.length/count))} 页</span><div><button data-page="-1" ${page===0?'disabled':''}>上一页</button> <button data-page="1" ${(page+1)*count>=recordRows.length?'disabled':''}>下一页</button></div></div>`;
  }
  function recordDetail(id) {
    const row=D.ledger.find(r=>r.id===id);if(!row)return;
    document.getElementById('record-detail').innerHTML=`<h2 id="record-title">${esc(row.id)}</h2><div class="dialog-meta">${esc(row.date)} · ${esc(row.family)} · ${esc(row.evidence_class || '历史记录')}</div>${badge(row.status||row.lifecycle)}<p style="margin:18px 0;font-size:12px;overflow-wrap:anywhere">${esc(row.summary||'无摘要')}</p><div class="source-box"><strong>Commit：</strong>${esc(row.commit)}<br><strong>Config：</strong>${row.config_exists?`<a href="${repoLink(row.config)}">${esc(row.config)}</a>`:esc(row.config)+' · Git 历史'}<br><strong>原状态：</strong>${esc(row.status)}<br><strong>生命周期：</strong>${esc(row.lifecycle)}</div><h3 style="margin:22px 0 10px">${row.artifacts.length} 个保留 artifact</h3>${row.artifacts.map(a=>`<div class="artifact"><span>${a.exists?`<a href="${repoLink(a.path)}">${esc(a.path)}</a>`:esc(a.path)+' · 本地缺失'}</span><small>${bytes(a.size_bytes)}</small></div>`).join('')}<p class="footnote">原状态和摘要是历史证据，不是本页执行指令。标题中的 PASS / REJECT 需结合该任务的具体 claim 边界解释。</p>`;
    document.getElementById('record-dialog').showModal();
  }
  function render() {
    if(!D||!C){document.getElementById('content').textContent='请先运行 build_research_dashboard.py 生成证据快照。';return;}
    const [section,item]=parseRoute(location.hash);const key=section+'/'+item;
    document.getElementById('top-nav').innerHTML=C.navigation.map(n=>`<button class="top-tab ${n.id===section?'active':''}" data-go="${n.id}/${n.items[0][0]}" ${n.id===section?'aria-current="page"':''}>${esc(n.label)}</button>`).join('');
    const group=C.navigation.find(n=>n.id===section);
    document.getElementById('side-nav').innerHTML=group.items.map(([id,label],i)=>`<button class="side-tab ${id===item?'active':''}" data-go="${section}/${id}" ${id===item?'aria-current="page"':''}><span class="num">0${i+1}</span>${esc(label)}</button>`).join('');
    document.getElementById('snapshot-date').innerHTML=`证据截至 ${esc(D.evidence_until)}<br>视图更新 ${esc(D.as_of)}<br>${esc(D.branch)}`;
    document.getElementById('content').innerHTML=renderers[key]()+`<footer class="dashboard-footer"><span>AutoRole · 有价值的结果继续使用，负结果保留解释力。</span><span>Derived from EXPERIMENT_INDEX.jsonl · ${esc(D.as_of)}</span></footer>`;
    document.title=group.items.find(x=>x[0]===item)[1]+' · AutoRole';page=0;currentMetric='detection';renderLedger();
  }
  document.addEventListener('click', e=>{
    const go=e.target.closest('[data-go]');if(go){location.hash=go.dataset.go;return;}
    const rec=e.target.closest('[data-record]');if(rec){recordDetail(rec.dataset.record);return;}
    if(e.target.closest('.dialog-close')){document.getElementById('record-dialog').close();return;}
    const metric=e.target.closest('[data-metric]');if(metric){currentMetric=metric.dataset.metric;document.getElementById('epa-chart').innerHTML=groupedChart(D.tables.frontier,currentMetric);document.querySelectorAll('[data-metric]').forEach(b=>b.classList.toggle('active',b===metric));document.getElementById('chart-unit').textContent=currentMetric==='detection'?'已知 onset 的6小时检出率 (%)；标注分子/分母。':currentMetric==='FPR'?'负例小时误报率 (%)；不同预算使用各自原 fit-year 校准。':'所有有效节点的重建 MSE，单位 (μg/m³)²；不是归一化误差或能耗。';return;}
    const pg=e.target.closest('[data-page]');if(pg){page+=Number(pg.dataset.page);renderLedger();return;}
    const node=e.target.closest('[data-node]');if(node){const i=Number(node.dataset.node),p=D.tables.lab_geometry.physical_positions[i];document.getElementById('node-inspector').textContent=`索引节点 ${i} · x=${p[0]} m, y=${p[1]} m · 通信边由 ${num(D.tables.lab_geometry.radius,2)}m 半径建模；没有该节点的在线角色/电池或消费消息实测。`;}
  });
  document.addEventListener('input',e=>{if(e.target.id==='record-search'){page=0;renderLedger();}});
  document.addEventListener('change',e=>{
    if(e.target.id==='family-filter'){page=0;renderLedger();}
    if(e.target.id==='radio-toggle')document.querySelectorAll('.radio-edge').forEach(edge=>edge.style.display=e.target.checked?'':'none');
  });
  document.addEventListener('keydown',e=>{if((e.key==='Enter'||e.key===' ')&&e.target.matches('[data-node]')){e.preventDefault();e.target.dispatchEvent(new MouseEvent('click',{bubbles:true}));}});
  window.addEventListener('hashchange',()=>{render();window.scrollTo(0,0);});
  render();
})();
