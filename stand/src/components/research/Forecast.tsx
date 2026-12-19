'use client'
/**
 * «Прогноз» (task 2.2): average errors of the forecast methods, the single-query check with
 * the 20 s boundary, per-person errors and the explanation of the largest jump. Competition
 * values come from evidence.json, the six-method experiment from forecast.json.
 */
import { useShallow } from 'zustand/react/shallow'
import { Ic, Sep, Dots } from '@/lib/icons'
import { BarsH, BarsV, Lines, Scatter, type Mark } from '@/lib/charts'
import { useExport, type Load } from '@/lib/research-data'
import { parseForecast, type ForecastExport } from '@/lib/research-parse'
import { pick, setResearch, useResearch } from '@/lib/research-store'
import type { Competition, ForecastMethod } from '@/lib/research-types'
import { Act, Call, DataTable, Fallback, Hypothesis, List, Metric, Note, OkMark, Options, Panel, Source, Switches, useNum, useRT, type T } from './common'

/** Horizons of the competition data in the order of the prediction arrays. */
const HZ_KEYS = ['5', '10'] as const

/** Time axis of a query: window centres from forecast.json when present, otherwise window numbers. */
function timeAxis(fc: ForecastExport | null, n: number) {
  const q = fc ? Object.values(fc.splits).flatMap(s => s.queries).find(x => x.t.length === n) : undefined
  if (!q) return { t: Array.from({ length: n }, (_, i) => i + 1), boundary: n + 0.5, unit: 'window' as const, step: 1 }
  const step = q.t.length > 1 ? q.t[1] - q.t[0] : 1
  return { t: q.t, boundary: fc!.boundary ?? q.t[q.t.length - 1] + step / 2, unit: 'time' as const, step }
}

/**
 * X position of the target at horizon h (k-th horizon): the centre of its exported target window,
 * else the last visible window shifted by h seconds; on a window-number axis the k-th slot after the boundary.
 */
function targetX(fc: ForecastExport | null, axis: ReturnType<typeof timeAxis>, h: number, k: number) {
  const w = fc?.targetWindows[h]
  if (w && Number.isFinite(w[0]) && Number.isFinite(w[1])) return (w[0] + w[1]) / 2
  return axis.unit === 'time' ? axis.t[axis.t.length - 1] + h : axis.t.length + 1 + k
}

/** Text of the method-choice note computed from the competition list. */
function choiceNote(t: T, num: (n: number, d?: number) => string, ms: ForecastMethod[]) {
  const sel = pick(ms, null)!
  const worst = [...ms].sort((a, b) => b.loso.mae - a.loso.mae)[0]
  const valBest = [...ms].sort((a, b) => a.validation.mae - b.validation.mae)[0]
  const out = [t('fc.choice', { name: sel.name, a: num(worst.loso.mae), w: worst.name, b: num(sel.loso.mae) })]
  if (valBest.id !== sel.id) out.push(t('fc.valLeader', { name: valBest.name, d: num(sel.validation.mae - valBest.validation.mae, 5) }))
  return out.join(' ')
}

/** Chart of one validation query: ten visible values, the boundary, truth and predictions. */
function QueryChart({ history, truth, preds, fc, horizon, title }: {
  history: number[]; truth: number[]; preds: { id: string; name: string; values: number[]; selected: boolean }[]; fc: ForecastExport | null; horizon: number | null; title: string
}) {
  const t = useRT(), num = useNum()
  const axis = timeAxis(fc, history.length)
  const hs = fc?.horizons.length ? fc.horizons : HZ_KEYS.map(Number)
  const shapes: Mark['shape'][] = ['diamond', 'square', 'circle', 'ring']
  const tones = ['a', 'b', 'sky', 'soft'] as const
  const marks: Mark[] = []
  hs.forEach((h, k) => {
    if (horizon != null && k !== horizon) return
    const x = targetX(fc, axis, h, k)
    if (Number.isFinite(truth[k])) marks.push({ x, y: truth[k], tone: 'coral', shape: 'ring', label: t('fc.truthAt', { h }) })
    preds.forEach((p, j) => { if (Number.isFinite(p.values[k])) marks.push({ x: x + (j - (preds.length - 1) / 2) * 0.35, y: p.values[k], tone: p.selected ? 'a' : tones[(j % 3) + 1], shape: shapes[j % shapes.length], label: t('fc.predAt', { m: p.name, h }) }) })
  })
  const lastX = targetX(fc, axis, hs[hs.length - 1], hs.length - 1)
  return (
    <Lines title={title} desc={t('fc.chartDesc')} unitX={axis.unit === 'time' ? t('unit.s') : t('fc.window')} unitY={t('unit.index')}
      fmtX={v => num(v, 0)} fmtY={v => num(v, 2)} domainX={[0, lastX + axis.step]} domainY={[0, Math.max(0.2, ...history, ...truth.filter(Number.isFinite), ...preds.flatMap(p => p.values).filter(Number.isFinite)) * 1.08]}
      series={[{ label: t('fc.visible'), tone: 'fg', points: history.map((v, i) => [axis.t[i], v] as [number, number]), markers: true }]}
      vlines={[{ value: axis.boundary, label: t('fc.boundary', { s: num(axis.boundary, 0) }), tone: 'soft' }]}
      bands={[{ x0: axis.boundary, x1: lastX + axis.step, label: t('fc.hidden'), tone: 'soft' }]}
      marks={marks} height={250} legend={false} />
  )
}

/** Legend of the prediction markers of QueryChart. */
function MarkLegend({ preds }: { preds: { name: string; selected: boolean }[] }) {
  const t = useRT()
  const shapes = ['M7 1l6 6-6 6-6-6z', 'M2 2h10v10H2z', 'M12 7a5 5 0 1 1-10 0 5 5 0 1 1 10 0', 'M12 7a5 5 0 1 1-10 0 5 5 0 1 1 10 0']
  const tones = ['b', 'sky', 'soft']
  return (
    <ul className="rx-legend">
      <li className="rx-t-coral"><svg width="16" height="16" aria-hidden="true"><circle cx="8" cy="8" r="5.5" className="rx-mk rx-ring" /></svg>{t('fc.truth')}</li>
      {preds.map((p, j) => <li key={j} className={'rx-t-' + (p.selected ? 'a' : tones[j % 3])}><svg width="14" height="14" aria-hidden="true"><path d={shapes[j % 4]} className={'rx-mk' + (j === 3 ? ' rx-ring' : '')} /></svg>{p.name}</li>)}
    </ul>
  )
}

/** «Прогноз» on both pages: average errors (algorithms) or one query at a time (errors). */
export function ForecastMain({ comp, errors, act }: { comp: Competition; errors: boolean; act: Act }) {
  const t = useRT(), num = useNum()
  const fcLoad = useExport('forecast', parseForecast)
  const fc = fcLoad.status === 'ok' ? fcLoad.data : null
  const st = useResearch(useShallow(s => ({ split: s.forecastSplit, method: s.forecastMethod, query: s.forecastQuery, horizon: s.horizon })))
  const ms = comp.evidence.forecast.methods
  const qs = comp.evidence.forecast.queries
  const split = st.split
  const model = pick(ms, st.method)!
  const sel0 = pick(ms, null)!
  const worst = qs.reduce((b, x, i) => (Math.abs((x.predictions[sel0.id]?.[0] ?? NaN) - x.actual[0]) > Math.abs((qs[b].predictions[sel0.id]?.[0] ?? NaN) - qs[b].actual[0]) ? i : b), 0)
  const qi = st.query ? Math.max(0, qs.findIndex(q => q.id === st.query)) : worst
  const q = qs[qi]
  const truth = q.actual[st.horizon]
  const pred = q.predictions[model.id]?.[st.horizon] ?? NaN
  const people = (s: string) => fc?.splits[s]?.people
  const hz = fc?.horizons.length ? fc.horizons.map(String) : [...HZ_KEYS]
  const hName = (k: number) => '+' + hz[k] + ' ' + t('unit.s')
  const jumpId = fc?.jump?.id
  const visibleMax = Math.max(...q.history)
  const right = (
    <div className="sheet">
      <div className="row"><h2>{t('fc.check')}</h2><Switches items={hz.map((_, k) => hName(k))} k={st.horizon} fn="hz" act={act} label={t('col.horizon')} /></div>
      <div className="opt"><small>{t('split.validation')}<Sep /><Dots text={model.name} /></small><Options items={qs.map((r) => r.id)} k={qi} fn="query" title={t('col.query')} act={act} /></div>
      <QueryChart history={q.history} truth={q.actual} preds={[{ id: model.id, name: model.name, values: q.predictions[model.id] ?? [], selected: model.selected }]} fc={fc} horizon={st.horizon} title={t('fc.chartTitle', { id: q.id })} />
      <MarkLegend preds={[{ name: model.name, selected: model.selected }]} />
      <div className="row"><span className="good">{t('fc.predV', { v: num(pred) })}</span><span className="accent">{t('fc.truthV', { v: num(truth) })}</span></div>
      <Metric name={t('fc.absErr')} value={num(Math.abs(pred - truth), 4)} />
      <p>{truth > visibleMax ? t('fc.aboveVisible', { v: num(truth), m: num(visibleMax) }) : t('fc.chartNote')}</p>
    </div>
  )
  const left = errors ? (
    <>
      <h2>{t('fc.errTitle')}</h2>
      <p>{t('fc.errLead')}</p>
      <List items={ms} activeId={model.id} fn="forecast" values={ms.map((m) => Math.abs((q.predictions[m.id]?.[st.horizon] ?? NaN) - truth))} digits={4} act={act} />
      <p className="muted">{t('fc.barNote')}</p>
      <Note>{t('fc.medianNote')}</Note>
      <Call txt={t('fc.toMeans')} fn="alg" i={1} act={act} />
    </>
  ) : (
    <>
      <div className="opt"><h2>{t('fc.mean')}<Ic name="arrowDown" /></h2><Switches items={[t('split.loso'), t('split.validation')]} k={split === 'validation' ? 1 : 0} fn="protocol" act={act} label={t('split.label')} /></div>
      <p className="muted">{split === 'validation' ? t('split.validation') : t('split.loso')}{people(split) ? <><Sep />{t('fc.people', { n: people(split)! })}</> : null}<Sep />{t('fc.bothH')}</p>
      <List items={ms} activeId={model.id} fn="forecast" values={ms.map((m) => m[split].mae)} digits={5} act={act} />
      <Metric name={t('fc.maeAt', { h: hz[0] })} value={num(model[split].mae5, 4)} />
      <Metric name={t('fc.maeAt', { h: hz[1] })} value={num(model[split].mae10, 4)} />
      <Note><strong>{t('fc.why')}</strong> {choiceNote(t, num, ms)}</Note>
      <Call txt={t('fc.toJump')} fn="err" i={1} act={act} />
    </>
  )
  return <><div data-jump={jumpId}>{left}</div>{right}</>
}

/** Detailed forecast charts of the algorithms page. */
export function ForecastDetails({ comp }: { comp: Competition }) {
  const t = useRT(), num = useNum()
  const fcLoad = useExport('forecast', parseForecast)
  const split = useResearch(s => s.forecastSplit)
  const ms = comp.evidence.forecast.methods
  const compPanels = (
    <Panel title={t('fc.p.byH')} kind="comp" caption={t('fc.p.byHCap', { s: t('split.' + split) })}
      table={<DataTable head={[t('col.method'), 'MAE', 'RMSE', 'MAE +5', 'MAE +10', 'RMSE +5', 'RMSE +10']} num={[false, true, true, true, true, true, true]}
        rows={ms.map(m => { const s = m[split]; return [m.name + (m.selected ? ' *' : ''), num(s.mae, 4), num(s.rmse, 4), num(s.mae5, 4), num(s.mae10, 4), num(s.rmse5, 4), num(s.rmse10, 4)] })} />}>
      <BarsH title={'MAE - ' + t('fc.p.byH')} desc={t('fc.p.byHDesc')} unit="MAE" fmt={v => num(v, 3)}
        rows={ms.map(m => ({ id: m.id, label: m.name + (m.selected ? ' *' : ''), values: [m[split].mae5, m[split].mae10] }))}
        series={[{ label: '+5 ' + t('unit.s'), tone: 'a' }, { label: '+10 ' + t('unit.s'), tone: 'b', fill: 'hatch' }]} />
      <BarsH title={'RMSE - ' + t('fc.p.byH')} desc={t('fc.p.byHDesc')} unit="RMSE" fmt={v => num(v, 3)}
        rows={ms.map(m => ({ id: m.id, label: m.name + (m.selected ? ' *' : ''), values: [m[split].rmse5, m[split].rmse10] }))}
        series={[{ label: '+5 ' + t('unit.s'), tone: 'a' }, { label: '+10 ' + t('unit.s'), tone: 'b', fill: 'hatch' }]} />
    </Panel>
  )
  if (fcLoad.status !== 'ok') return <div className="rx-grid">{compPanels}<Panel title={t('fc.p.six')} kind="exp"><Fallback load={fcLoad} name="forecast" /></Panel></div>
  const fc = fcLoad.data
  const sp = fc.splits[split] ?? Object.values(fc.splits)[0]
  const em = fc.methods
  const sel = pick(em, null)!
  const cand = em.find(m => m.id === fc.decision?.candidate) ?? em.find(m => m.experimental)
  const people = sel && cand ? [...new Set([...(sp.byMethod[sel.id]?.perPerson ?? []), ...(sp.byMethod[cand.id]?.perPerson ?? [])].map(p => p.person))] : []
  const mae = (m: string, p: string) => sp.byMethod[m]?.perPerson.find(x => x.person === p)?.mae ?? null
  const better = cand ? people.filter(p => (mae(cand.id, p) ?? Infinity) < (mae(sel.id, p) ?? -Infinity)).length : 0
  const allQ = Object.entries(fc.splits).flatMap(([s, v]) => v.queries.map(q => ({ s, q })))
  return (
    <div className="rx-grid">
      <Panel title={t('fc.p.six')} kind="exp" wide caption={<>{t('fc.p.sixCap', { n: em.length, p: sp.people, s: t('split.' + split) })}</>}
        table={<DataTable head={[t('col.method'), 'MAE', 'RMSE', 'MAE +5', 'MAE +10', 'RMSE +5', 'RMSE +10', t('fc.improved')]} num={[false, true, true, true, true, true, true, true]}
          rows={em.map(m => { const s = sp.byMethod[m.id]; return s ? [m.name + (m.selected ? ' *' : ''), num(s.mae, 4), num(s.rmse, 4), num(s.mae5, 4), num(s.mae10, 4), num(s.rmse5, 4), num(s.rmse10, 4), s.improved + ' / ' + sp.people] : [m.name, '-', '-', '-', '-', '-', '-', '-'] })} />}>
        <div className="rx-pair">
          <BarsH title={'MAE - ' + t('fc.p.six')} desc={t('fc.p.byHDesc')} unit="MAE" fmt={v => num(v, 3)}
            rows={em.map(m => ({ id: m.id, label: m.name + (m.selected ? ' *' : ''), values: [sp.byMethod[m.id]?.mae5 ?? null, sp.byMethod[m.id]?.mae10 ?? null] }))}
            series={[{ label: '+5 ' + t('unit.s'), tone: 'a' }, { label: '+10 ' + t('unit.s'), tone: 'b', fill: 'hatch' }]} />
          <BarsH title={'RMSE - ' + t('fc.p.six')} desc={t('fc.p.byHDesc')} unit="RMSE" fmt={v => num(v, 3)}
            rows={em.map(m => ({ id: m.id, label: m.name + (m.selected ? ' *' : ''), values: [sp.byMethod[m.id]?.rmse5 ?? null, sp.byMethod[m.id]?.rmse10 ?? null] }))}
            series={[{ label: '+5 ' + t('unit.s'), tone: 'a' }, { label: '+10 ' + t('unit.s'), tone: 'b', fill: 'hatch' }]} />
        </div>
      </Panel>
      {cand && <Panel title={t('fc.p.person', { a: sel.name, b: cand.name })} kind="exp" wide caption={t('fc.p.personCap', { k: better, n: people.length, s: t('split.' + split) })}
        table={<DataTable head={[t('col.person'), sel.name, cand.name]} num={[false, true, true]} rows={people.map(p => [p, num(mae(sel.id, p) ?? NaN, 4), num(mae(cand.id, p) ?? NaN, 4)])} />}>
        <BarsV title={t('fc.p.person', { a: sel.name, b: cand.name })} desc={t('fc.p.personDesc')} unit="MAE" fmt={v => num(v, 2)} showValues={false}
          cols={people.map(p => ({ id: p, label: p, values: [mae(sel.id, p), mae(cand.id, p)] }))}
          series={[{ label: sel.name, tone: 'a' }, { label: cand.name, tone: 'b', fill: 'hatch' }]} />
      </Panel>}
      {fc.decision && <Panel title={t('fc.p.decision')} kind="exp" caption={t('fc.p.decisionCap', { d: em.find(m => m.id === fc.decision!.defaultMethod)?.name ?? fc.decision.defaultMethod })}>
        <p className="rx-verdict"><OkMark ok={fc.decision.accepted === true} />{fc.decision.accepted ? t('fc.accepted', { m: cand?.name ?? fc.decision.candidate }) : t('fc.rejected', { m: cand?.name ?? fc.decision.candidate })}</p>
        <ul className="rx-checks">{Object.entries(fc.decision.checks).map(([k, v]) => <li key={k}><OkMark ok={v} />{t('fc.chk.' + k) === 'fc.chk.' + k ? k : t('fc.chk.' + k)}</li>)}</ul>
        <p className="rx-cap">{t('fc.peopleImproved', { a: fc.decision.people, b: fc.decision.valPeople })}</p>
        {fc.leak && <p className="rx-cap"><OkMark ok={fc.leak.passed === true} />{t('fc.leak', { n: fc.leak.variants.length, d: num(fc.leak.maxChange, 6), b: fc.boundary == null ? '-' : num(fc.boundary, 0) })}</p>}
      </Panel>}
      {fc.curve.length > 0 && <Panel title={t('fc.p.curve')} kind="exp" caption={t('fc.p.curveCap')}
        table={<DataTable head={[t('fc.k'), 'MAE +5', 'MAE +10']} num={[true, true, true]} rows={fc.curve.map(c => [c.k, num(c.mae5, 4), num(c.mae10, 4)])} />}>
        <Lines title={t('fc.p.curve')} desc={t('fc.p.curveDesc')} unitX={t('fc.k')} unitY="MAE" fmtX={v => num(v, 0)} fmtY={v => num(v, 3)} height={230}
          series={[{ label: '+5 ' + t('unit.s'), tone: 'a', points: fc.curve.map(c => [c.k, c.mae5] as [number, number]), markers: true }, { label: '+10 ' + t('unit.s'), tone: 'b', dash: 'dash', points: fc.curve.map(c => [c.k, c.mae10] as [number, number]), markers: true }]} />
      </Panel>}
      {compPanels}
      {fc.largest.length > 0 && <Panel title={t('fc.p.largest')} kind="exp" wide caption={t('fc.p.largestCap', { n: fc.largest.length })}>
        <div className="rx-scroll"><DataTable head={['#', t('col.query'), t('split.label'), t('col.method'), t('col.horizon'), t('fc.truth'), t('col.pred'), t('col.error')]} num={[true, false, false, false, true, true, true, true]}
          rows={fc.largest.map((r, i) => [i + 1, r.id, t('split.' + r.split), em.find(m => m.id === r.method)?.name ?? r.method, '+' + r.horizon + ' ' + t('unit.s'), num(r.truth, 3), num(r.pred, 3), num(r.err, 3)])} /></div>
      </Panel>}
      {allQ.length > 0 && cand && <Panel title={t('fc.p.scatter')} kind="exp" caption={t('fc.p.scatterCap', { m: cand.name })}>
        <Scatter title={t('fc.p.scatter')} desc={t('fc.p.scatterDesc')} unitX={t('fc.truth')} unitY={t('col.pred')} fmt={v => num(v, 1)} domain={[0, 1]}
          points={allQ.flatMap(({ s, q }) => fc.horizons.map(h => ({ id: s + q.id + h, x: q.truth[h], y: q.pred[cand.id]?.[h] ?? NaN, tone: s === 'validation' ? 'coral' as const : h === fc.horizons[0] ? 'a' as const : 'b' as const, shape: h === fc.horizons[0] ? 'circle' as const : 'square' as const, label: `${q.id} +${h} ${t('unit.s')} (${t('split.' + s)})` }))).filter(p => Number.isFinite(p.x) && Number.isFinite(p.y))} />
      </Panel>}
      <Source name="forecast" code={fc.code} />
    </div>
  )
}

/** Detailed forecast charts of the error page: every validation query and the jump explanation. */
export function ForecastErrorDetails({ comp }: { comp: Competition }) {
  const t = useRT(), num = useNum()
  const fcLoad = useExport('forecast', parseForecast)
  const fc = fcLoad.status === 'ok' ? fcLoad.data : null
  const ev = comp.evidence.forecast
  const vq = fc?.splits.validation?.queries
  const em = fc?.methods ?? []
  const sel = em.length ? pick(em, null) : undefined
  const cand = fc ? em.find(m => m.id === fc.decision?.candidate) ?? em.find(m => m.experimental) : undefined
  const shown = fc && vq?.length ? [sel, cand].filter((m): m is NonNullable<typeof m> => !!m) : []
  return (
    <div className="rx-grid">
      {(vq?.length ? vq.map(q => ({ id: q.id, history: q.series, truth: fc!.horizons.map(h => q.truth[h]), preds: shown.map(m => ({ id: m.id, name: m.name, selected: m.selected, values: fc!.horizons.map(h => q.pred[m.id]?.[h] ?? NaN) })), kind: 'exp' as const }))
        : ev.queries.map(q => ({ id: q.id, history: q.history, truth: q.actual, preds: ev.methods.map(m => ({ id: m.id, name: m.name, selected: m.selected, values: q.predictions[m.id] ?? [] })), kind: 'comp' as const }))
      ).map(q => (
        <Panel key={q.id} title={t('fc.p.query', { id: q.id })} kind={q.kind} caption={t('fc.p.queryCap', { a: num(q.truth[0] ?? NaN), b: num(q.truth[1] ?? NaN), m: num(Math.max(...q.history), 3), h1: (fc?.horizons ?? HZ_KEYS.map(Number))[0], h2: (fc?.horizons ?? HZ_KEYS.map(Number))[1] })}
          table={<DataTable head={[t('col.method'), ...(fc?.horizons ?? [5, 10]).map(h => '+' + h + ' ' + t('unit.s')), ...(fc?.horizons ?? [5, 10]).map(h => t('col.error') + ' +' + h)]} num={[false, true, true, true, true]}
            rows={[[t('fc.truth'), ...q.truth.map(v => num(v, 3)), '', ''], ...q.preds.map(p => [p.name, ...p.values.map(v => num(v, 3)), ...p.values.map((v, k) => num(Math.abs(v - q.truth[k]), 3))])]} />}>
          <QueryChart history={q.history} truth={q.truth} preds={q.preds} fc={fc} horizon={null} title={t('fc.p.query', { id: q.id })} />
          <MarkLegend preds={q.preds} />
        </Panel>
      ))}
      <JumpCard load={fcLoad} />
    </div>
  )
}

/** Explanation of the largest validation error, with the cause marked as a hypothesis. */
function JumpCard({ load }: { load: Load<ForecastExport> }) {
  const t = useRT(), num = useNum()
  if (load.status !== 'ok') return <Panel title={t('fc.p.jumpTitle')} kind="exp"><Fallback load={load} name="forecast" /></Panel>
  const j = load.data.jump
  if (!j) return <Panel title={t('fc.p.jumpTitle')} kind="exp"><p className="rx-fallback">{t('notInExport')}</p></Panel>
  const sel = pick(load.data.methods, null)
  return (
    <Panel title={t('fc.p.jump', { id: j.id })} kind="exp" wide caption={t('fc.p.jumpCap')}
      table={<DataTable head={[t('col.method'), 'MAE', 'MAE +5', 'MAE +10']} num={[false, true, true, true]}
        rows={Object.entries(j.without).map(([k, s]) => [load.data.methods.find(m => m.id === k)?.name ?? k, num(s.mae, 4), num(s.mae5, 4), num(s.mae10, 4)])} />}>
      <div className="rx-kpis">
        <div className="rx-kpi"><small>{t('fc.truth')} +5 {t('unit.s')}</small><b className="accent">{num(j.truth, 3)}</b></div>
        <div className="rx-kpi"><small>{t('fc.visibleMax')}</small><b>{num(j.visibleMax, 3)}</b></div>
        <div className="rx-kpi"><small>{t('col.pred')} ({sel?.name})</small><b className="good">{num(j.pred, 3)}</b></div>
        <div className="rx-kpi"><small>{t('fc.share')}</small><b>{num(100 * j.share, 0)} %</b></div>
      </div>
      <BarsH title={t('fc.p.jumpBars')} desc={t('fc.p.jumpBarsDesc')} unit="MAE +5" fmt={v => num(v, 3)}
        rows={[{ id: 'all', label: t('fc.withQuery'), values: [j.maeAll] }, { id: 'without', label: t('fc.withoutQuery'), values: [j.maeWithout] }]}
        series={[{ label: 'MAE +5 ' + t('unit.s'), tone: 'coral' }]} />
      <p className="rx-cap">{t('fc.trainAbove', { v: j.trainAbove })}</p>
      <Hypothesis>{t('fc.jumpHyp', { id: j.id, v: num(j.truth, 3), m: num(j.visibleMax, 3), b: load.data.boundary == null ? '-' : num(load.data.boundary, 0) })}</Hypothesis>
    </Panel>
  )
}
