import { useEffect, useMemo, useState } from 'react'
import { Activity, ArrowRight, Boxes, Cpu, GitBranch, Network, Play, RotateCcw, ShieldCheck, Timer } from 'lucide-react'
import { baselineStages, simulatePipeline } from './domain'

type Evidence = { engine: string; workload: {samples:number; microbatch:number}; result: {loss:number; outputs:number[]; gradients:number[]; parameters:number[]; sample_ids:number[]; microbatches:number[][]}; measurement: {median_wall_ms:number; python_traced_peak_bytes:number}; reference_max_abs_error: {gradients:number} }
type PipelineEvidence = { engine: string; workload: {samples:number; microbatch:number}; result: {events:Array<{parameter_version:number}>; max_inflight_microbatches:number}; measurement: {median_wall_ms:number; python_traced_peak_bytes:number}; baseline_measurement: {median_wall_ms:number}; reference_max_abs_error: {outputs:number; gradients:number; parameters:number} }
type DualLedgerChecks = { all_ok: boolean; forward_ledger_max_abs_residual: number; merge_gradient_fanout_max_abs: number; gradient_additivity_max_abs: number; cross_branch_max_abs: number; closed_path_silent_ok: boolean; cancel_merge_max_abs: number; cancel_ok: boolean; inflight_bounded: boolean; single_parameter_version: boolean }
type DualGroupContribution = { group: string; path: string; count: number; grad_total_max_abs: number; grad_main_max_abs: number; grad_cross_max_abs: number; grad_total_l2: number; grad_main_l2: number; grad_cross_l2: number }
type DualRegime = { cross_gate: number; expect_cancel: boolean; loss: number; reference_max_abs_error: { outputs: number; gradients: number; parameters: number }; reference_loss_abs_error: number; branch_reference_max_abs_error: { main: number; cross: number }; ledger_checks: DualLedgerChecks; parameter_contribution_groups: DualGroupContribution[]; outputs: number[]; gradients: number[]; parameters: number[]; max_inflight_microbatches: number; max_inflight_samples: number; measurement: { median_wall_ms: number; python_traced_peak_bytes: number }; single_chain_pipeline_bitwise_match?: boolean; single_chain_reference_max_abs_error?: Record<string, number> }
type DualSegRun = { microbatch: number; chunks: number; tail_size: number; covered_samples: number; max_inflight_microbatches: number; max_inflight_samples: number; reference_max_abs_error: Record<string, number>; invariance_vs_whole_batch_max_abs: Record<string, number>; ledger_all_ok: boolean; accepted: boolean }
type DualEvidence = { schema: number; kind: string; engine: string; workload: { samples: number; microbatch: number; inputs: number; hidden: number; learning_rate: number; regime_gates: Record<string, number>; cancel_construction: string }; acceptance_atol: number; regimes: Record<'closed' | 'open' | 'cancel', DualRegime>; segmentation: { microbatch_sizes: number[]; runs: DualSegRun[]; all_ok: boolean }; tail_stress: { samples: number; microbatch: number; chunks: number; tail_size: number; covered_samples: number; max_inflight_microbatches: number; max_inflight_samples: number; reference_max_abs_error: Record<string, number>; ledger_all_ok: boolean; all_ok: boolean }; source_sha256: Record<string, string> }

const dualRegimeMeta = {
  closed: { title: '跨层路径关闭', gate: 'gate = 0', desc: '跨层贡献严格为零；主路径前缀与原两阶段单链管道逐位一致，跨层参数梯度全零。' },
  open: { title: '跨层路径开启', gate: 'gate = 1', desc: '同一阶段0表征经主头与跨层投影两路在汇合点相加，共享阶段0同时收到两路反向贡献。' },
  cancel: { title: '两路数值相消', gate: 'Wc = −W2, bc = −b2', desc: '主日志值与跨层日志值逐位反号，汇合值为 0；共享阶段0梯度对消，两个头的梯度叠加。' },
} as const

const modules = ['运行时间线']
export default function App() {
  const [evidence, setEvidence] = useState<Evidence | null>(null)
  const [evidenceError, setEvidenceError] = useState('')
  const [pipelineEvidence, setPipelineEvidence] = useState<PipelineEvidence | null>(null)
  const [pipelineError, setPipelineError] = useState('')
  const [dualEvidence, setDualEvidence] = useState<DualEvidence | null>(null)
  const [dualError, setDualError] = useState('')
  useEffect(() => { fetch('./training-benchmark.json').then(r => { if (!r.ok) throw new Error('基准文件缺失'); return r.json() }).then(setEvidence).catch(e => setEvidenceError(String(e))) }, [])
  useEffect(() => { fetch('./pipeline-benchmark.json').then(r => { if (!r.ok) throw new Error('流水线基准文件缺失'); return r.json() }).then(setPipelineEvidence).catch(e => setPipelineError(String(e))) }, [])
  useEffect(() => { fetch('./dual-path-benchmark.json').then(r => { if (!r.ok) throw new Error('双路径基准文件缺失'); return r.json() }).then(setDualEvidence).catch(e => setDualError(String(e))) }, [])
  const [tab, setTab] = useState(0)
  const [batches, setBatches] = useState(4)
  const [slow, setSlow] = useState(-1)
  const stages = useMemo(() => baselineStages.map((stage, index) => index === slow ? { ...stage, computeMs: stage.computeMs * 1.8 } : stage), [slow])
  const run = useMemo(() => simulatePipeline(stages, batches), [stages, batches])
  return <div className="app-shell"><header className="topbar"><a className="brand"><span className="brand-mark"><span /></span><span><strong>PIPELINE LAB</strong><small>TRAINING SCHEDULE SANDBOX</small></span></a><div className="project-status"><span className="live-dot" />确定性模拟 <span className="status-divider" /> forward-only / simulated</div><div className="top-actions"><span className="model-tag">4 STAGES <ArrowRight size={12} /> {batches} MICRO-BATCHES</span><button className="icon-button" title="恢复基线" onClick={() => { setBatches(4); setSlow(-1) }}><RotateCcw size={16} /></button></div></header><main><section className="workspace-heading"><div><div className="eyebrow">PIPELINE PARALLELISM / BUBBLE STUDY</div><h1>流水线并行空泡调度沙盘</h1><p>追踪微批次依赖、阶段等待与尾部空闲。</p></div><div className="heading-metrics"><div><span>模拟总时间</span><strong>{run.makespanMs.toFixed(1)}<i> ms</i></strong></div><div><span>模拟吞吐</span><strong>{run.throughput.toFixed(0)}<i> mb/s</i></strong></div><div><span>激活粗略估计</span><strong>{run.activationEstimateMb}<i> MiB</i></strong></div></div></section><div className="toolbar"><nav className="view-tabs">{modules.map((m,i)=><button key={m} className={tab===i?'view-tab active':'view-tab'} onClick={()=>setTab(i)}>{[Boxes,Network,Activity,ArrowRight,Timer].map((Icon,j)=>j===i?<Icon size={15} key={j}/>:null)}<span>{m}</span></button>)}</nav><button className="run-button" onClick={()=>setBatches((n)=>n===8?2:n+2)}><Play size={15}/>调整微批次</button></div><section className="panel module-view"><div className="module-title"><div className="panel-kicker">{modules[tab].toUpperCase()} / DEVICE TRACE</div><h2>{modules[tab]}</h2><p>单向阶段依赖；同设备串行，按微批次提交顺序安排。模拟值不代表CPU或GPU实测。</p></div><div className="pipeline-controls"><label>微批次数<select value={batches} onChange={e=>setBatches(Number(e.target.value))}><option value={2}>2</option><option value={4}>4</option><option value={6}>6</option><option value={8}>8</option></select></label><label>变慢阶段<select value={slow} onChange={e=>setSlow(Number(e.target.value))}><option value={-1}>无（基线）</option>{stages.map((s,i)=><option value={i} key={s.id}>{s.id}</option>)}</select></label></div><div className="stage-row">{stages.map((stage,i)=><article key={stage.id} className={'stage-card '+(i===slow?'slow-stage':'')}><span>STAGE {i}</span><strong>{stage.id}</strong><small>虚拟设备 {stage.device} · {stage.computeMs.toFixed(1)} ms</small><i>{stage.activationMb} MiB / mb</i></article>)}</div><div className="timeline-title"><strong>Execution timeline</strong><span>wait propagation → downstream dependency</span></div><div className="timeline">{run.timeline.map((event,i)=><div key={i} className="timeline-row"><span>MB{event.microbatch}</span><div className="timeline-track"><i style={{left:`${event.start/run.makespanMs*100}%`,width:`${(event.end-event.start)/run.makespanMs*100}%`}}>{stages[event.stage].id}</i></div><small>{event.start.toFixed(1)}–{event.end.toFixed(1)} ms</small></div>)}</div><div className="record-footer"><span><Cpu size={13}/> {run.idleMs.reduce((a,b)=>a+b,0).toFixed(1)} ms aggregate idle</span><span>tail idle {run.tailIdleMs.at(-1)?.toFixed(1)} ms</span><span>activation transfer modeled as dependency only</span></div></section><section className="panel" style={{padding:24,marginTop:20}}><h2>真实 CPU 微型训练 / 最近命令生成结果</h2><p>此结果来自 Python 命令，独立于上方调度控件；修改模拟参数不会重新训练。</p>{evidence ? <><p>{evidence.engine}</p><p>样本 {evidence.workload.samples} · 微批次 {evidence.workload.microbatch} · loss {evidence.result.loss.toPrecision(8)}</p><p>墙钟中位数 {evidence.measurement.median_wall_ms.toFixed(3)} ms · Python 跟踪分配峰值 {evidence.measurement.python_traced_peak_bytes} bytes（不含解释器及输入）</p><p>梯度参考最大绝对误差 {evidence.reference_max_abs_error.gradients.toExponential(2)}</p><details><summary>样本、真实输出、梯度与更新参数</summary><pre style={{maxHeight:320,overflow:"auto"}}>{JSON.stringify(evidence.result,null,2)}</pre></details><a href={'./training-benchmark.json'}>完整基准 JSON 与环境</a></> : <p>{evidenceError || "读取实测结果…"}</p>}</section><section className="panel" style={{padding:24,marginTop:20}}><h2>两阶段数值训练 · 独立命令快照</h2><p>单进程 CPU 交错执行真实微批前向与反向；与上方四阶段 forward-only 模拟分离，不代表物理并行或 1F1B 吞吐。</p>{pipelineEvidence ? <><p>{pipelineEvidence.engine}</p><p>样本 {pipelineEvidence.workload.samples} · 微批大小 {pipelineEvidence.workload.microbatch} · 阶段事件 {pipelineEvidence.result.events.length} 条 · 最多在途 {pipelineEvidence.result.max_inflight_microbatches} 个微批</p><p>墙钟中位数 {pipelineEvidence.measurement.median_wall_ms.toFixed(3)} ms · 原同步入口 {pipelineEvidence.baseline_measurement.median_wall_ms.toFixed(3)} ms · Python 跟踪分配峰值 {pipelineEvidence.measurement.python_traced_peak_bytes} bytes</p><p>独立参考最大绝对误差：输出 {pipelineEvidence.reference_max_abs_error.outputs.toExponential(2)} · 梯度 {pipelineEvidence.reference_max_abs_error.gradients.toExponential(2)} · 参数 {pipelineEvidence.reference_max_abs_error.parameters.toExponential(2)}</p><p>事件参数版本 {Array.from(new Set(pipelineEvidence.result.events.map(event => event.parameter_version))).join(', ')}；修改模拟控件不会重新执行数值训练。</p><a href="./pipeline-benchmark.json">完整数值链基准 JSON 与环境</a></> : <p>{pipelineError || '读取数值链基准…'}</p>}</section>
<section className="panel dual-panel" style={{ padding: 24, marginTop: 20 }}>
  <h2>双路径跨层汇合 · 关闭 / 开启 / 相消三工况账本</h2>
  <p>同一输入经主路径（共享阶段0 tanh 表征 → 主头）与跨层路径（同一前面表征再次送入跨层投影）在加法汇合点共同决定唯一输出；样本 ID 原序保留，全部微批标记同一参数版本，所有反向贡献归约后只更新一次。数值由 <code>native/dual_path.py</code> 真实执行，页面不重新训练。</p>
  {dualEvidence ? (() => {
    const regimes = dualEvidence.regimes
    const regimeNames = ['closed', 'open', 'cancel'] as const
    const ledgerResidual = Math.max(...regimeNames.map(n => regimes[n].ledger_checks.forward_ledger_max_abs_residual))
    const additivityResidual = Math.max(...regimeNames.map(n => regimes[n].ledger_checks.gradient_additivity_max_abs))
    const fanoutResidual = Math.max(...regimeNames.map(n => regimes[n].ledger_checks.merge_gradient_fanout_max_abs))
    return <>
      <p className="dual-engine">{dualEvidence.engine}</p>
      <p>样本 {dualEvidence.workload.samples} · 微批 {dualEvidence.workload.microbatch} · 维度 {dualEvidence.workload.inputs}→{dualEvidence.workload.hidden} · lr {dualEvidence.workload.learning_rate} · 验收门槛 {dualEvidence.acceptance_atol} · 相消构造：{dualEvidence.workload.cancel_construction}</p>
      <div className="dual-regime-grid">
        {regimeNames.map((name) => {
          const r = regimes[name]
          const meta = dualRegimeMeta[name]
          return <article key={name} className={'dual-regime-card' + (name === 'cancel' ? ' dual-cancel-card' : '') + (name === 'closed' ? ' dual-closed-card' : '')}>
            <header><GitBranch size={15} /><strong>{meta.title}</strong><span>{meta.gate}</span></header>
            <p className="dual-regime-desc">{meta.desc}</p>
            <dl className="dual-stat-list">
              <dt>loss</dt><dd>{r.loss.toPrecision(8)}</dd>
              <dt>输出 vs 整批参考</dt><dd>{r.reference_max_abs_error.outputs.toExponential(2)}</dd>
              <dt>总梯度 vs 整批参考</dt><dd>{r.reference_max_abs_error.gradients.toExponential(2)}</dd>
              <dt>主路参数贡献误差</dt><dd>{r.branch_reference_max_abs_error.main.toExponential(2)}</dd>
              <dt>跨层参数贡献误差</dt><dd>{r.branch_reference_max_abs_error.cross.toExponential(2)}</dd>
              <dt>汇合处账本</dt><dd className={r.ledger_checks.all_ok ? 'dual-ok' : 'dual-bad'}>{r.ledger_checks.all_ok ? '平衡 ✓' : '不平 ✗'}</dd>
              <dt>汇合值最大绝对值</dt><dd>{r.ledger_checks.cancel_merge_max_abs.toExponential(2)}</dd>
              <dt>墙钟中位数 / 跟踪峰值</dt><dd>{r.measurement.median_wall_ms.toFixed(3)} ms · {r.measurement.python_traced_peak_bytes} B</dd>
            </dl>
            {name === 'closed' && <p className="dual-bitwise"><ShieldCheck size={13} /> 与原两阶段单链管道输出/梯度/参数逐位一致：{String(r.single_chain_pipeline_bitwise_match)}</p>}
            <details className="dual-groups-details"><summary>参数贡献分组（L2 范数：总计 / 主路来源 / 跨层来源）</summary>
              <table className="dual-table"><thead><tr><th>参数组</th><th>归属</th><th>总梯度 L2</th><th>主路 L2</th><th>跨层 L2</th></tr></thead>
                <tbody>{r.parameter_contribution_groups.map(g => <tr key={g.group}><td>{g.group}</td><td>{g.path}</td><td>{g.grad_total_l2.toExponential(2)}</td><td>{g.grad_main_l2.toExponential(2)}</td><td>{g.grad_cross_l2.toExponential(2)}</td></tr>)}</tbody>
              </table>
            </details>
          </article>
        })}
      </div>
      <p className="dual-ledger-line"><ShieldCheck size={14} /> 三工况相遇账本最大残差：前向 M + gate·C − 汇合值 <b>{ledgerResidual.toExponential(1)}</b>；汇合梯度扇出 <b>{fanoutResidual.toExponential(1)}</b>；参数贡献可加性 总梯度 − (主路+跨层) <b>{additivityResidual.toExponential(1)}</b>；所有事件 parameter_version 均为 0。</p>
      <h3 className="dual-subhead">微批分段 / 非整除尾批矩阵（独立 11 样本，跨分段与整批参考双向核对）</h3>
      <div className="dual-table-scroll"><table className="dual-table dual-seg-table">
        <thead><tr><th>微批大小</th><th>块数</th><th>尾批</th><th>覆盖样本</th><th>最大在途</th><th>梯度参考误差</th><th>跨分段不变误差</th><th>账本</th></tr></thead>
        <tbody>{dualEvidence.segmentation.runs.map(run => <tr key={run.microbatch}>
          <td>{run.microbatch}</td><td>{run.chunks}</td><td>{run.tail_size}</td><td>{run.covered_samples}</td>
          <td>{run.max_inflight_microbatches} 微批 / {run.max_inflight_samples} 样本</td>
          <td>{run.reference_max_abs_error.gradients.toExponential(1)}</td>
          <td>{run.invariance_vs_whole_batch_max_abs.gradients.toExponential(1)}</td>
          <td className={run.accepted ? 'dual-ok' : 'dual-bad'}>{run.accepted ? '通过' : '失败'}</td>
        </tr>)}</tbody>
      </table></div>
      <p>尾压测 {dualEvidence.tail_stress.samples} 样本 / 微批 {dualEvidence.tail_stress.microbatch}：{dualEvidence.tail_stress.chunks} 块、尾批 {dualEvidence.tail_stress.tail_size} 个、覆盖 {dualEvidence.tail_stress.covered_samples} 个（无漏算/重复），最大在途固定 {dualEvidence.tail_stress.max_inflight_microbatches} 微批 / {dualEvidence.tail_stress.max_inflight_samples} 样本（不随样本数增长），梯度参考误差 {dualEvidence.tail_stress.reference_max_abs_error.gradients.toExponential(2)}，账本 {dualEvidence.tail_stress.all_ok ? '平衡' : '异常'}。</p>
      <p>分段矩阵总判定：{dualEvidence.segmentation.all_ok ? '全部通过' : '存在失败'}；修改上方调度控件不会重新执行该数值链。</p>
      <a href="./dual-path-benchmark.json">完整双路径基准 JSON（三工况输出与参数贡献、逐样本汇合账本、事件轨迹、分段矩阵与源码 SHA256）</a>
    </>
  })() : <p>{dualError || '读取双路径基准…'}</p>}
</section>
<div className="pipeline-note"><Activity size={15}/> 激活数值是固定假设的粗略估计，不是驻留峰值；无通信带宽、GPU执行或显存容量模型。</div></main><footer className="app-footer"><span><i className="footer-mark"/>PIPELINE LAB <span className="footer-sep">/</span> simulator</span><span>4 stages · {batches} micro-batches</span></footer></div>
}
