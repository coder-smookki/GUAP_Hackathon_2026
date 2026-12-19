'use client'
/**
 * «Состояния» (task 2.1): comparison of the state classifiers on the algorithms page and the
 * error analysis on the second page. The competition comparison comes from evidence.json; the
 * post-final experiment (more splits, per-person scores, every model's window predictions,
 * channel ablation) comes from states.json and is labelled as such.
 */
import { useShallow } from 'zustand/react/shallow'
import { Ic, Sep, Dots } from '@/lib/icons'
import { BarsH, BarsV, Lines, Scatter, Strip, Traces, type BarRow, type StripGroup } from '@/lib/charts'
import { useExport, type Load } from '@/lib/research-data'
import { parseStates, type ExpModel, type StatesExport } from '@/lib/research-parse'
import { pick, setResearch, useResearch, type StateSplit } from '@/lib/research-store'
import type { Case, Competition, Evidence, EvWindow, StateModel } from '@/lib/research-types'
import { Act, Call, className, correct, DataTable, Fallback, Hypothesis, List, Matrix, maybe, Note, OkMark, Panel, Switches, useNum, useRT, type T } from './common'

/** Precision and recall per class from a confusion matrix (rows = truth, columns = prediction). */
export function precisionRecall(matrix: number[][]) {
  return matrix.map((row, i) => {
    const tp = row[i] ?? 0, rowSum = row.reduce((a, b) => a + b, 0), colSum = matrix.reduce((a, r) => a + (r[i] ?? 0), 0)
    return { precision: colSum ? tp / colSum : NaN, recall: rowSum ? tp / rowSum : NaN, f1: rowSum + colSum ? 2 * tp / (rowSum + colSum) : NaN, support: rowSum }
  })
}

/** Off-diagonal cell with the most windows, the default cell of the error view. */
export function worstCell(matrix: number[][]): [number, number] {
  let best: [number, number] = [0, matrix.length > 1 ? 1 : 0], n = -1
  matrix.forEach((row, i) => row.forEach((v, j) => { if (i !== j && v > n) { n = v; best = [i, j] } }))
  return best
}

/** Index of a class id, or -1. */
const idx = (classes: string[], id: string) => classes.indexOf(id)

/** Competition split name of the protocol switch. */
const compSplit = (s: StateSplit): 'loso' | 'validation' => (s === 'validation' ? 'validation' : 'loso')

/** Text of the team-choice note, computed from the model list. */
function choiceNote(t: T, num: (n: number, d?: number) => string, ms: StateModel[]) {
  const sel = pick(ms, null)!
  const byLoso = [...ms].sort((a, b) => b.loso.f1 - a.loso.f1)
  const byVal = [...ms].sort((a, b) => b.validation.f1 - a.validation.f1)
  const weakest = byLoso[byLoso.length - 1]
  const rank = byLoso.findIndex(m => m.id === sel.id) + 1
  const parts = [t('states.choice', { name: sel.name, f1: num(sel.loso.f1), rank, n: ms.length, base: weakest.name, bf1: num(weakest.loso.f1) })]
  if (byVal[0].id !== sel.id) parts.push(t('states.valLeader', { name: byVal[0].name, f1: num(byVal[0].validation.f1), lf1: num(byVal[0].loso.f1), sf1: num(sel.validation.f1) }))
  else parts.push(t('states.valSame'))
  return parts.join(' ')
}

/** «Состояния» on the algorithms page: model list, protocol switch and the chosen model's matrix. */
export function StatesCompare({ comp, act }: { comp: Competition; act: Act }) {
  const t = useRT(), num = useNum()
  const { stateSplit, stateModel } = useResearch(useShallow(s => ({ stateSplit: s.stateSplit, stateModel: s.stateModel })))
  const ev = comp.evidence.states
  const ms = ev.models
  const split = compSplit(stateSplit)
  const active = pick(ms, stateModel)!
  const m = active[split]
  const protocol = split === 'validation' ? 1 : 0
  return (
    <>
      <div>
        <div className="opt"><h2>F1-macro<Ic name="arrowUp" /></h2><Switches items={[t('split.loso'), t('split.validation')]} k={protocol} fn="protocol" act={act} label={t('split.label')} /></div>
        <p className="muted">{split === 'validation' ? <>{t('split.validation')}<Sep />{t('states.valDesc', { n: m.n })}</> : <>{t('split.loso')}<Sep />{t('states.losoDesc', { n: m.n })}</>}</p>
        <List items={ms} activeId={active.id} fn="algo" values={ms.map((z) => z[split].f1)} act={act} />
        <Note><strong>{t('states.whyTitle')}</strong> {choiceNote(t, num, ms)}</Note>
      </div>
      <div className="sheet">
        <h2><Dots text={active.name} /></h2>
        <p>{maybe(t, 'model.' + active.id, t('model.generic'))}</p>
        <Matrix model={m} classes={ev.classes} selectable={false} actual={0} guess={1} act={act} />
        <div className="row"><span className="good">{t('correctOf', { k: correct(m), n: m.n })}</span><span className="accent">{t('errorsN', { n: m.n - correct(m) })}</span></div>
        <p className="muted">{t('states.f1Note')}</p>
        <Call txt={t('states.toErrors')} fn="err" i={0} act={act} />
      </div>
    </>
  )
}

/** Detailed charts of the algorithms page for task 2.1. */
export function StatesDetails({ comp }: { comp: Competition }) {
  const t = useRT(), num = useNum()
  const exp = useExport('states', parseStates)
  const { stateSplit, stateModel } = useResearch(useShallow(s => ({ stateSplit: s.stateSplit, stateModel: s.stateModel })))
  const ev = comp.evidence.states
  const ms = ev.models
  const split = compSplit(stateSplit)
  const active = pick(ms, stateModel)!
  const pr = precisionRecall(active[split].matrix)
  const classes = ev.classes
  const weakIdx = pr.reduce((b, r, i) => (r.recall < pr[b].recall ? i : b), 0)
  const scatter = ms.map(m => ({ id: m.id, x: m.loso.f1, y: m.validation.f1, tone: m.selected ? 'a' as const : 'soft' as const, shape: m.selected ? 'diamond' as const : 'circle' as const, label: m.name }))
  return (
    <div className="rx-grid">
      <Panel title={t('states.p.compare')} kind="comp" wide caption={<>{t('states.p.compareCap', { n: ms.length })} {t('starPick')}</>}
        table={<DataTable head={[t('col.model'), 'F1-macro', 'Accuracy', t('col.correct'), ...classes.map(c => 'F1 ' + className(t, c))]} num={[false, true, true, true, ...classes.map(() => true)]}
          rows={ms.map(m => { const s = m[split]; return [m.name + (m.selected ? ' *' : ''), num(s.f1), num(s.accuracy), correct(s) + ' / ' + s.n, ...classes.map(c => num(s.perClass[c] ?? NaN))] })} />}>
        <div className="rx-tools">
          <div className="switch rx-switch" role="group" aria-label={t('split.label')}>
            {(['loso', 'validation'] as const).map(s => <button key={s} className={s === split ? 'on' : ''} aria-pressed={s === split} data-rx="split" data-split={s} onClick={() => setResearch({ stateSplit: s })}>{t('split.' + s)}</button>)}
          </div>
        </div>
        <BarsH title={t('states.p.compare')} desc={t('states.p.compareDesc', { split: t('split.' + split) })}
          rows={ms.map(m => ({ id: m.id, label: m.name.replace(/ · /g, ', ') + (m.selected ? ' *' : ''), values: [m[split].f1, m[split].accuracy] }))}
          series={[{ label: 'F1-macro', tone: 'a' }, { label: 'Accuracy', tone: 'b', fill: 'hatch' }]} fmt={v => num(v)} unit={t('unit.share')}
          domain={[0, 1]} selected={active.id} onSelect={id => setResearch({ stateModel: id })} />
      </Panel>
      <ExpCompare exp={exp} />
      <Panel title={t('states.p.pr', { name: active.name })} kind="comp"
        caption={<>{t('states.p.prCap', { split: t('split.' + split) })} {t('states.weak', { c: className(t, classes[weakIdx]), r: num(pr[weakIdx].recall) })}</>}
        table={<DataTable head={[t('col.class'), t('col.precision'), t('col.recall'), 'F1', t('col.support')]} num={[false, true, true, true, true]}
          rows={classes.map((c, i) => [className(t, c), num(pr[i].precision), num(pr[i].recall), num(pr[i].f1), pr[i].support])} />}>
        <BarsH title={t('states.p.pr', { name: active.name })} desc={t('states.p.prDesc')}
          rows={classes.map((c, i) => ({ id: c, label: className(t, c) + (c === 'rest' || c === 'movie' ? ' !' : ''), values: [pr[i].precision, pr[i].recall] }))}
          series={[{ label: t('col.precision'), tone: 'a' }, { label: t('col.recall'), tone: 'coral', fill: 'dots' }]} fmt={v => num(v, 2)} unit={t('unit.share')} domain={[0, 1]}
          refs={[{ value: 1 / Math.max(1, classes.length), label: t('chance'), tone: 'soft' }]} />
        <p className="rx-cap">{t('states.emph')}</p>
      </Panel>
      <Panel title={t('states.p.gap')} kind="comp" caption={t('states.p.gapCap')}>
        <Scatter title={t('states.p.gap')} desc={t('states.p.gapDesc')} points={scatter} fmt={v => num(v, 2)} unitX={'LOSO F1'} unitY={'Validation F1'}
          selected={active.id} onSelect={id => setResearch({ stateModel: id })} />
      </Panel>
      <StatesDistribution exp={exp} />
      <PerPerson exp={exp} />
      <DecisionView exp={exp} />
    </div>
  )
}

/** Splits of the experiment comparison. */
const EXP_SPLITS = ['loso', 'validation', 'triples', 'quads'] as const

/** F1 and accuracy of one experiment model on one split (mean for triples and quads). */
function expScore(m: ExpModel, s: typeof EXP_SPLITS[number]): { f1: number; acc: number } | null {
  if (s === 'triples' || s === 'quads') { const d = m.dists[s]; return d ? { f1: d.mean, acc: d.accMean } : null }
  const x = m.splits[s]
  return x ? { f1: x.f1, acc: x.accuracy } : null
}

/** Experiment comparison of all models on four person-disjoint splits. */
function ExpCompare({ exp }: { exp: Load<StatesExport> }) {
  const t = useRT(), num = useNum()
  const st = useResearch(useShallow(s => ({ m: s.expModel, s: s.expSplit })))
  if (exp.status !== 'ok') return <Panel title={t('states.p.exp')} kind="exp" wide><Fallback load={exp} name="states" /></Panel>
  const e = exp.data
  const ms = e.models
  const active = pick(ms, st.m)!
  const split = st.s
  const sc = active.splits[split === 'validation' ? 'validation' : 'loso']
  const cls = e.classes
  const name = (m: ExpModel) => m.name + (m.selected ? ' *' : '') + (m.batchOnly ? ' (' + t('states.batch') + ')' : '')
  return (
    <Panel title={t('states.p.exp')} kind="exp" wide caption={<>{t('states.p.expCap', { n: ms.length })} {t('starPick')} {t('states.batchNote')}</>}
      table={<DataTable head={[t('col.model'), 'LOSO F1', 'Validation F1', t('split.triples') + ' M', t('split.triples') + ' Me', 'F1 >= ' + num(e.thresholds.f1 ?? NaN, 2), t('states.winsLosses'), t('split.quads') + ' M']}
        num={[false, true, true, true, true, true, true, true]}
        rows={ms.map(m => [name(m), num(m.splits.loso?.f1 ?? NaN), num(m.splits.validation?.f1 ?? NaN), num(m.dists.triples?.mean ?? NaN), num(m.dists.triples?.median ?? NaN),
          m.dists.triples ? num(100 * m.dists.triples.shareGe, 1) + ' %' : '-', m.dists.triples ? m.dists.triples.wins + ' / ' + m.dists.triples.losses : '-', num(m.dists.quads?.mean ?? NaN)])} />}>
      <div className="rx-tools">
        <div className="switch rx-switch" role="group" aria-label={t('split.label')}>
          {EXP_SPLITS.map(s => <button key={s} className={s === split ? 'on' : ''} aria-pressed={s === split} data-rx="expSplit" data-split={s} onClick={() => setResearch({ expSplit: s })}>{t('split.' + s)}</button>)}
        </div>
      </div>
      <div className="rx-pair">
        <BarsH title={t('states.p.exp')} desc={t('states.p.compareDesc', { split: t('split.' + split) })}
          rows={ms.map(m => { const v = expScore(m, split); return { id: m.id, label: name(m), values: [v?.f1 ?? null, v?.acc ?? null] } })}
          series={[{ label: 'F1-macro', tone: 'a' }, { label: 'Accuracy', tone: 'b', fill: 'hatch' }]} fmt={v => num(v)} unit={t('unit.share')} domain={[0, 1]}
          refs={e.thresholds.f1 != null ? [{ value: e.thresholds.f1, label: 'F1 ' + num(e.thresholds.f1, 2), tone: 'coral' }] : []}
          selected={active.id} onSelect={id => setResearch({ expModel: id })} />
        {sc && <div>
          <h4>{t('states.p.pr', { name: active.name })}</h4>
          <BarsH title={t('states.p.pr', { name: active.name })} desc={t('states.p.prDesc')}
            rows={sc.perClass.map(c => ({ id: c.cls, label: className(t, c.cls), values: [c.precision, c.recall] }))}
            series={[{ label: t('col.precision'), tone: 'a' }, { label: t('col.recall'), tone: 'coral', fill: 'dots' }]} fmt={v => num(v, 2)} unit={t('unit.share')} domain={[0, 1]}
            refs={[{ value: 1 / Math.max(1, cls.length), label: t('chance'), tone: 'soft' }]} />
          <p className="rx-cap">{active.desc}</p>
          {active.scoreKind && <p className="rx-cap">{t('states.scoreKind', { k: active.scoreKind })}</p>}
        </div>}
      </div>
      {e.thresholds.note && <p className="rx-cap">{e.thresholds.note}</p>}
    </Panel>
  )
}

/** F1 distribution over the triples and quads of held-out people (experiment). */
function StatesDistribution({ exp }: { exp: Load<StatesExport> }) {
  const t = useRT(), num = useNum()
  if (exp.status !== 'ok') return <Panel title={t('states.p.dist')} kind="exp"><Fallback load={exp} name="states" /></Panel>
  const e = exp.data
  const tones = ['a', 'b', 'coral', 'sky', 'soft', 'fg'] as const
  const refs = [e.thresholds.f1, e.thresholds.f1Second].filter((v): v is number => v != null).map((v, k) => ({ value: v, label: 'F1 ' + num(v, 2), tone: (k ? 'soft' : 'coral') as 'soft' | 'coral' }))
  return (
    <>
      {(['triples', 'quads'] as const).map(split => {
        const groups: StripGroup[] = e.models.filter(m => m.dists[split]?.f1.length).map((m, k) => ({ id: m.id + split, label: m.name, values: m.dists[split]!.f1, tone: m.selected ? 'a' : tones[(k % 5) + 1] }))
        if (!groups.length) return null
        return (
          <Panel key={split} title={t('states.p.distOf', { s: t('split.' + split), n: Math.max(...groups.map(g => g.values.length)) })} kind="exp" wide caption={t('states.p.distCap')}
            table={<DataTable head={[t('col.model'), 'n', 'M', 'Me', 'F1 >= ' + num(e.thresholds.f1 ?? NaN, 2), t('states.winsLosses')]} num={[false, true, true, true, true, true]}
              rows={e.models.filter(m => m.dists[split]).map(m => { const d = m.dists[split]!; return [m.name, d.n, num(d.mean), num(d.median), num(100 * d.shareGe, 1) + ' %', d.wins + ' / ' + d.losses + ' / ' + d.ties] })} />}>
            <Strip title={t('states.p.distOf', { s: t('split.' + split), n: groups[0].values.length })} desc={t('states.p.distDesc')} groups={groups} fmt={v => num(v, 2)} unit="F1-macro" refs={refs} />
          </Panel>
        )
      })}
    </>
  )
}

/** LOSO F1 of every train person and validation F1 of every validation person (experiment). */
function PerPerson({ exp }: { exp: Load<StatesExport> }) {
  const t = useRT(), num = useNum()
  const st = useResearch(s => s.expModel)
  if (exp.status !== 'ok') return <Panel title={t('states.p.person')} kind="exp"><Fallback load={exp} name="states" /></Panel>
  const ms = exp.data.models
  const sel = pick(ms, null)!
  const other = ms.find(m => m.id === st && !m.selected) ?? ms.find(m => !m.selected)
  const shown = other ? [sel, other] : [sel]
  return (
    <Panel title={t('states.p.person')} kind="exp" wide caption={t('states.p.personCap', { a: sel.name, b: other?.name ?? '-' })}
      table={<DataTable head={[t('split.label'), t('col.person'), ...shown.map(m => m.name)]} num={[false, false, ...shown.map(() => true)]}
        rows={(['loso', 'validation'] as const).flatMap(sp => (sel.splits[sp]?.perPerson ?? []).map(p => [t('split.' + sp), p.person, ...shown.map(m => num(m.splits[sp]?.perPerson.find(x => x.person === p.person)?.f1 ?? NaN))]))} />}>
      {(['loso', 'validation'] as const).map(sp => {
        const people = sel.splits[sp]?.perPerson.map(p => p.person) ?? []
        if (!people.length) return null
        return (
          <div key={sp}>
            <h4>{t('split.' + sp)}</h4>
            <BarsV title={t('states.p.person') + ' - ' + t('split.' + sp)} desc={t('states.p.personDesc')} unit="F1-macro" fmt={v => num(v, 2)} domain={[0, 1]} showValues={people.length <= 4}
              cols={people.map(p => ({ id: sp + p, label: p, values: shown.map(m => m.splits[sp]?.perPerson.find(x => x.person === p)?.f1 ?? null) }))}
              series={shown.map((m, k) => ({ label: m.name, tone: k ? 'b' : 'a', fill: k ? 'hatch' : 'solid' }))} />
          </div>
        )
      })}
    </Panel>
  )
}

/** Pre-registered decision on the candidate models (experiment). */
function DecisionView({ exp }: { exp: Load<StatesExport> }) {
  const t = useRT(), num = useNum()
  if (exp.status !== 'ok' || !exp.data.decision) return null
  const e = exp.data, d = e.decision!
  const name = (id: string) => e.models.find(m => m.id === id)?.name ?? id
  const checks = [...new Set(d.candidates.flatMap(c => Object.keys(c.checks)))]
  return (
    <Panel title={t('states.p.decision')} kind="exp" wide caption={<>{d.note} {e.criterion && <details className="rx-crit"><summary>{t('criterion')}</summary><p>{e.criterion}</p></details>}</>}>
      <p className="rx-verdict"><OkMark ok={d.candidates.some(c => c.recommended)} />{d.candidates.some(c => c.recommended) ? t('states.someRec') : t('states.noneRec', { d: name(d.def) })}</p>
      <div className="rx-scroll"><table className="rx-table rx-conds">
        <thead><tr><th>{t('col.model')}</th>{checks.map(c => <th key={c} className="n">{maybe(t, 'states.chk.' + c, c)}</th>)}<th>{t('syn.verdict')}</th></tr></thead>
        <tbody>{d.candidates.map(c => (
          <tr key={c.id}><td>{name(c.id)}</td>
            {checks.map(k => { const v = c.checks[k]; return <td key={k} className={'n ' + (v ? 'good' : 'accent')}>{v == null ? '-' : <><OkMark ok={v} />{v ? t('yes') : t('no')}</>}</td> })}
            <td>{c.recommended ? t('states.rec') : t('states.notRec')}</td></tr>
        ))}</tbody>
      </table></div>
      {e.nested && <p className="rx-cap">{t('states.nested', { m: name(e.nested.model), r: e.nested.rule, l: num(e.nested.losoF1), v: num(e.nested.valF1) })}</p>}
    </Panel>
  )
}

/** Window predictions of the competition model and of every experiment model, by model id. */
function windowSets(ev: Evidence, exp: StatesExport | null): Record<string, EvWindow[]> {
  const sel = pick(ev.states.models, null)!
  const out: Record<string, EvWindow[]> = { [sel.id]: ev.states.windows }
  const artifact = Object.fromEntries(ev.states.windows.map(w => [w.id, w.artifact]))
  for (const m of exp?.models ?? []) {
    const ids = Object.keys(m.windows)
    if (!ids.length || out[m.id]) continue
    out[m.id] = ids.map(id => ({ id, truth: exp!.truth[id] ?? '', predicted: m.windows[id], artifact: !!artifact[id] })).filter(w => w.truth)
  }
  return out
}

/** Confusion matrix of window predictions. */
function matrixOf(windows: EvWindow[], classes: string[]) {
  return classes.map(a => classes.map(b => windows.filter(w => w.truth === a && w.predicted === b).length))
}

/** Windows of one confusion cell. */
function cellWindows(windows: EvWindow[], truth: string, pred: string) {
  return windows.filter(r => r.truth === truth && r.predicted === pred)
}

/** Shared selection of the error page: model, matrix, cell and the current window. */
function useErrorSelection(comp: Competition, e: StatesExport | null) {
  const st = useResearch(useShallow(s => ({ errModel: s.errModel, cell: s.cell, caseIndex: s.caseIndex })))
  const ev = comp.evidence
  const classes = ev.states.classes
  const sets = windowSets(ev, e)
  const selModel = pick(ev.states.models, null)!
  const modelId = st.errModel && sets[st.errModel] ? st.errModel : selModel.id
  const windows = sets[modelId]
  const matrix = matrixOf(windows, classes)
  const [da, dg] = worstCell(matrix)
  const actual = st.cell ? Math.max(0, idx(classes, st.cell[0])) : da
  const guess = st.cell ? Math.max(0, idx(classes, st.cell[1])) : dg
  const list = cellWindows(windows, classes[actual], classes[guess])
  const k = list.length ? ((st.caseIndex % list.length) + list.length) % list.length : 0
  const modelName = (id: string) => ev.states.models.find(m => m.id === id)?.name ?? (e?.models.find(m => m.id === id)?.name ?? id)
  return { classes, sets, selModel, modelId, windows, matrix, actual, guess, list, k, ex: list[k] as EvWindow | undefined, modelName }
}

/** «Состояния» on the error page: matrix of any model, the windows of one cell and the chosen window. */
export function StatesErrors({ comp, act }: { comp: Competition; act: Act }) {
  const t = useRT()
  const exp = useExport('states', parseStates)
  const e = exp.status === 'ok' ? exp.data : null
  const s = useErrorSelection(comp, e)
  const { classes, sets, selModel, modelId, matrix, actual, guess, list, k, ex, modelName } = s
  const c = ex ? comp.cases[ex.id] : undefined
  const n = s.windows.length, ok = correct({ matrix })
  const pr = precisionRecall(matrix)
  const hard = pr.reduce((b, r, i) => (r.recall < pr[b].recall ? i : b), 0)
  const hardRow = matrix[hard]
  const modelIds = Object.keys(sets)
  const isExp = (id: string) => id !== selModel.id
  return (
    <>
      <div>
        <h2>{t('err.title')}</h2>
        {modelIds.length > 1 && (
          <div className="opt"><small>{t('err.model')}</small>
            <select aria-label={t('err.model')} data-rx="errModel" value={modelId} onChange={e2 => setResearch({ errModel: e2.target.value, caseIndex: 0 })}>
              {modelIds.map(id => <option key={id} value={id}>{modelName(id)}{id === selModel.id ? ' *' : ''}{isExp(id) ? ' - ' + t('arc.experimental') : ''}</option>)}
            </select>
          </div>
        )}
        <p>{t('err.lead', { name: modelName(modelId), k: ok, n })}</p>
        <Matrix model={{ matrix }} classes={classes} selectable actual={actual} guess={guess} act={act} />
        <Note><strong>{t('err.hard', { c: className(t, classes[hard]) })}</strong> {t('err.hardRow', {
          n: hardRow.reduce((a, b) => a + b, 0), c: className(t, classes[hard]), k: hardRow[hard],
          rest: hardRow.map((v, j) => (j === hard ? '' : t('err.toClass', { v, c: className(t, classes[j]) }))).filter(Boolean).join(', '),
        })}</Note>
        <Call txt={t('err.toModels')} fn="alg" i={0} act={act} />
      </div>
      <div className="sheet">
        <div className="row"><h2>{actual === guess ? t('err.right') : t('err.wrong')}</h2><small>{t('split.validation')}<Sep />{t('err.twoSec')}</small></div>
        <div className="answer"><b>{className(t, classes[actual])}</b><Ic name="arrowRight" /><b className={actual === guess ? 'good' : 'accent'}>{className(t, classes[guess])}</b></div>
        <div className="muted">{t('err.factToPred')}</div>
        <div className="counter">
          <button data-cmd="prev" aria-label={t('err.prev')} onClick={() => act('prev', 0)} disabled={!list.length}><Ic name="chevronLeft" /></button>
          <span>{list.length ? t('err.windowOf', { k: k + 1, n: list.length }) : t('err.noWindows')}</span>
          <button data-cmd="next" aria-label={t('err.next')} onClick={() => act('next', 0)} disabled={!list.length}><Ic name="chevronRight" /></button>
        </div>
        {ex && c ? <CaseScope id={ex.id} c={c} artifact={ex.artifact} /> : <p className="muted">{t('err.emptyCell')}</p>}
      </div>
    </>
  )
}

/** Trace of one validation window (one channel, ±100 µV) with its mean alpha and beta powers. */
function CaseScope({ id, c, artifact }: { id: string; c: Case; artifact: boolean }) {
  const t = useRT(), num = useNum()
  const scale = 100, half = 69.5
  const points = c.trace.map((v, i) => (6 + i * 502 / Math.max(1, c.trace.length - 1)) + ',' + (72 - v * half / scale)).join(' ')
  return (
    <>
      <small data-window={id}>{id}<Sep />{c.channel}<Sep />±{scale} {t('unit.uv')}</small>
      <svg className="scope rx-scope" viewBox="0 0 514 145" role="img" aria-label={t('err.traceAria', { id, ch: c.channel })}>
        <path d="M6 72H508M257 0V144" className="rx-scope-axis" />
        <polyline points={points} className="rx-scope-line" />
      </svg>
      <div className="row"><span className="good"><Ic name="alpha" />{num(c.alpha, 2)} {t('unit.uv2')}</span><span className="lav"><Ic name="beta" />{num(c.beta, 2)} {t('unit.uv2')}</span></div>
      <p className="muted">{t('err.caseNote')} {artifact ? t('err.flag') : t('err.noFlag')}</p>
    </>
  )
}

/** Detailed charts of the error page for task 2.1. */
export function StatesErrorDetails({ comp }: { comp: Competition }) {
  const t = useRT(), num = useNum()
  const exp = useExport('states', parseStates)
  const e = exp.status === 'ok' ? exp.data : null
  const { classes, sets, selModel, modelId, windows, actual, guess, list, k, ex } = useErrorSelection(comp, e)
  const tones = ['a', 'b', 'coral', 'sky', 'soft'] as const
  const open = (id: string) => {
    const w = windows.find(x => x.id === id)
    if (!w) return
    const l = cellWindows(windows, w.truth, w.predicted)
    setResearch({ cell: [w.truth, w.predicted], caseIndex: l.findIndex(x => x.id === id) })
  }
  const points = windows.filter(w => comp.cases[w.id]).map(w => ({
    id: w.id, x: comp.cases[w.id].alpha, y: comp.cases[w.id].beta,
    tone: tones[Math.max(0, idx(classes, w.truth)) % tones.length], shape: w.truth === w.predicted ? 'circle' as const : 'diamond' as const,
    label: `${w.id}: ${className(t, w.truth)} - ${className(t, w.predicted)}`,
  }))
  return (
    <div className="rx-grid">
      {ex && comp.cases[ex.id] && <Chain comp={comp} w={ex} windows={windows} exp={e} modelId={modelId} />}
      <Panel title={t('states.p.cellList', { a: className(t, classes[actual]), b: className(t, classes[guess]) })} kind={modelId === selModel.id ? 'comp' : 'exp'}
        caption={t('states.p.cellListCap', { n: list.length })}>
        {list.length ? (
          <div className="rx-scroll"><table className="rx-table rx-windows">
            <thead><tr><th>#</th><th>ID</th>{e && <th>{t('col.person')}</th>}<th>{t('col.truth')}</th><th>{t('col.pred')}</th><th className="n">α, {t('unit.uv2')}</th><th className="n">β, {t('unit.uv2')}</th><th>{t('col.artifact')}</th></tr></thead>
            <tbody>{list.map((w, i) => (
              <tr key={w.id} className={i === k ? 'on' : ''}>
                <td>{i + 1}</td>
                <td><button className="rx-link" data-rx="window" data-id={w.id} aria-pressed={i === k} onClick={() => setResearch({ caseIndex: i })}>{w.id}</button></td>
                {e && <td><code>{e.subjects[w.id] ?? '-'}</code></td>}
                <td>{className(t, w.truth)}</td><td>{className(t, w.predicted)}</td>
                <td className="n">{comp.cases[w.id] ? num(comp.cases[w.id].alpha, 2) : '-'}</td><td className="n">{comp.cases[w.id] ? num(comp.cases[w.id].beta, 2) : '-'}</td>
                <td>{w.artifact ? t('yes') : t('no')}</td>
              </tr>
            ))}</tbody>
          </table></div>
        ) : <p className="rx-fallback">{t('err.emptyCell')}</p>}
      </Panel>
      <DiffView comp={comp} sets={sets} modelId={modelId} exp={exp} open={open} />
      <Panel title={t('states.p.features', { n: windows.length })} kind="comp" wide caption={t('states.p.featuresCap')}>
        <ul className="rx-legend">
          {classes.map((c, i) => <li key={c} className={'rx-t-' + tones[i % tones.length]}><i className="rx-sw" aria-hidden="true" />{className(t, c)}</li>)}
          <li className="rx-t-soft"><svg width="14" height="14" aria-hidden="true"><circle cx="7" cy="7" r="5" className="rx-mk" /></svg>{t('mark.correct')}</li>
          <li className="rx-t-soft"><svg width="14" height="14" aria-hidden="true"><path d="M7 1l6 6-6 6-6-6z" className="rx-mk" /></svg>{t('mark.wrong')}</li>
        </ul>
        <Scatter title={t('states.p.features', { n: windows.length })} desc={t('states.p.featuresDesc')} points={points} fmt={v => num(v, 0)} unitX={'α, ' + t('unit.uv2')} unitY={'β, ' + t('unit.uv2')}
          diagonal={false} selected={ex?.id} onSelect={open} height={320} />
      </Panel>
      <AblationView exp={exp} />
      <HypothesisView exp={exp} />
    </div>
  )
}

/** Signal, feature, decision and error of one window, with the cause marked as a hypothesis. */
function Chain({ comp, w, windows, exp, modelId }: { comp: Competition; w: EvWindow; windows: EvWindow[]; exp: StatesExport | null; modelId: string }) {
  const t = useRT(), num = useNum()
  const classes = comp.evidence.states.classes
  const c = comp.cases[w.id]
  const med = (cls: string, key: 'alpha' | 'beta') => {
    const v = windows.filter(x => x.truth === cls && comp.cases[x.id]).map(x => comp.cases[x.id][key]).sort((a, b) => a - b)
    return v.length ? (v[(v.length - 1) >> 1] + v[v.length >> 1]) / 2 : NaN
  }
  const rows: BarRow[] = [{ id: 'w', label: t('chain.this'), values: [c.alpha, c.beta] },
    ...classes.map(cl => ({ id: cl, label: t('chain.median', { c: className(t, cl) }), values: [med(cl, 'alpha'), med(cl, 'beta')] }))]
  const dist = classes.map(cl => Math.hypot(Math.log(c.alpha / med(cl, 'alpha')), Math.log(c.beta / med(cl, 'beta'))))
  const nearestCls = classes[dist.reduce((b, d, i) => (d < dist[b] ? i : b), 0)]
  const wrong = w.truth !== w.predicted
  const sig = exp?.signals?.data[w.id]
  const spec = exp?.spectra
  const models = (exp?.models ?? []).filter(m => m.proba[w.id])
  const expProba = exp?.models.find(m => m.id === modelId)?.proba[w.id]
  const tones = ['a', 'b', 'coral', 'sky'] as const, fills = ['solid', 'hatch', 'dots', 'outline'] as const
  return (
    <Panel title={t('chain.title')} kind={exp ? 'exp' : 'comp'} wide caption={t('chain.cap')}>
      <ol className="rx-chain">
        <li><b>{t('chain.signal')}</b><span>{sig && exp?.signals ? t('chain.signalAll', { n: sig.length, s: sig[0]?.length ?? 0, f: num(exp.signals.fs, 0) }) : t('chain.signalText', { ch: c.channel, n: c.trace.length })}</span></li>
        <li><b>{t('chain.feature')}</b><span>{t('chain.featureText', { a: num(c.alpha, 2), b: num(c.beta, 2) })}</span></li>
        <li><b>{t('chain.decision')}</b><span>{t('chain.decisionText', { c: className(t, w.predicted) })}{expProba ? ' ' + classes.map((cl, i) => className(t, cl) + ' ' + num(expProba[i] ?? NaN, 2)).join(', ') : ''}</span></li>
        <li className={wrong ? 'bad' : 'good'}><b>{t('chain.error')}</b><span>{wrong ? t('chain.wrongText', { a: className(t, w.truth), b: className(t, w.predicted) }) : t('chain.rightText', { a: className(t, w.truth) })}</span></li>
      </ol>
      <div className="rx-pair">
        {sig && exp?.signals && Number.isFinite(exp.signals.fs) && <div>
          <h4>{t('chain.signal')}: {w.id}</h4>
          <Traces title={t('chain.signal') + ' ' + w.id} desc={t('chain.tracesDesc')} channels={exp.signals.channels} data={sig} fs={exp.signals.fs} unit={exp.signals.unit} unitX={t('unit.s')} fmt={v => num(v, 1)} />
        </div>}
        {spec?.windows[w.id] && <div>
          <h4>{t('chain.spectrum')}</h4>
          <Lines title={t('chain.spectrum')} desc={t('chain.spectrumDesc')} unitX={t('unit.hz')} unitY={spec.unit} fmtX={v => num(v, 0)} fmtY={v => num(v, 1)} height={260}
            series={[{ label: t('chain.this'), tone: 'fg', points: spec.windows[w.id].map((v, i) => [spec.freq[i], v] as [number, number]) },
              ...classes.filter(cl => spec.classMean[cl]).map((cl, k) => ({ label: t('chain.trainMean', { c: className(t, cl) }), tone: tones[k % 4], dash: (['dash', 'dot', 'dash'] as const)[k % 3], points: spec.classMean[cl].map((v, i) => [spec.freq[i], v] as [number, number]) }))]} />
        </div>}
        <div>
          <h4>{t('chain.feature')}</h4>
          <BarsH title={t('chain.title')} desc={t('chain.barsDesc')} rows={rows} series={[{ label: 'α', tone: 'a' }, { label: 'β', tone: 'b', fill: 'hatch' }]}
            fmt={v => num(v, 1)} unit={t('unit.uv2')} selected="w" />
        </div>
        {models.length > 0 && <div>
          <h4>{t('chain.decision')}</h4>
          <BarsH title={t('chain.scores')} desc={t('chain.scoresDesc')} unit={t('chain.scoreUnit')} fmt={v => num(v, 2)} domain={[0, 1]}
            rows={models.map(m => ({ id: m.id, label: m.name, values: classes.map((_, i) => m.proba[w.id][i] ?? null) }))}
            series={classes.map((cl, k) => ({ label: className(t, cl), tone: tones[k % 4], fill: fills[k % 4] }))} />
          <p className="rx-cap">{t('chain.scoresNote')}</p>
        </div>}
      </div>
      <Hypothesis>{nearestCls === w.predicted && wrong
        ? t('chain.hypNear', { c: className(t, nearestCls) })
        : nearestCls === w.truth ? t('chain.hypTruth', { c: className(t, nearestCls) }) : t('chain.hypOther', { c: className(t, nearestCls) })}</Hypothesis>
    </Panel>
  )
}

/** Windows that a model answers differently from the team's choice: worsened and improved cases. */
function DiffView({ comp, sets, modelId, exp, open }: { comp: Competition; sets: Record<string, EvWindow[]>; modelId: string; exp: Load<StatesExport>; open: (id: string) => void }) {
  const t = useRT()
  const sel = pick(comp.evidence.states.models, null)!
  if (exp.status !== 'ok') return <Panel title={t('diff.title')} kind="exp"><Fallback load={exp} name="states" /></Panel>
  const e = exp.data
  const ids = Object.keys(sets).filter(id => id !== sel.id && !e.models.find(m => m.id === id)?.selected)
  if (!ids.length) return <Panel title={t('diff.title')} kind="exp"><p className="rx-fallback">{t('notInExport')}</p></Panel>
  const other = ids.includes(modelId) ? modelId : ids[0]
  const base = Object.fromEntries(sets[sel.id].map(w => [w.id, w]))
  const cmp = sets[other].filter(w => base[w.id])
  const worse = cmp.filter(w => base[w.id].predicted === w.truth && w.predicted !== w.truth)
  const better = cmp.filter(w => base[w.id].predicted !== w.truth && w.predicted === w.truth)
  const m = e.models.find(x => x.id === other)
  const name = (id: string) => m?.id === id ? m.name : id
  const vl = m?.vs.loso
  const row = (w: EvWindow) => (
    <li key={w.id}><button className="rx-link" data-rx="diffWindow" data-id={w.id} onClick={() => { setResearch({ errModel: other }); open(w.id) }}>{w.id}</button>
      <span>{className(t, w.truth)}: {className(t, base[w.id].predicted)} <Ic name="arrowRight" /> {className(t, w.predicted)}</span></li>
  )
  return (
    <Panel title={t('diff.title')} kind="exp" caption={t('diff.cap', { a: name(other), b: sel.name })}>
      <div className="rx-tools">
        <select aria-label={t('diff.model')} data-rx="diffModel" value={other} onChange={e2 => setResearch({ errModel: e2.target.value, caseIndex: 0, cell: null })}>
          {ids.map(id => <option key={id} value={id}>{e.models.find(x => x.id === id)?.name ?? id}</option>)}
        </select>
      </div>
      <BarsH title={t('diff.title')} desc={t('diff.desc')} unit={t('unit.windows')} fmt={v => String(Math.round(v))}
        rows={[{ id: 'val', label: t('split.validation'), values: [worse.length, better.length] }, ...(vl ? [{ id: 'loso', label: t('split.loso'), values: [vl.broken, vl.fixed] }] : [])]}
        series={[{ label: t('diff.worse'), tone: 'coral', fill: 'hatch' }, { label: t('diff.better'), tone: 'a' }]} />
      {vl?.largest && <p className="rx-cap">{t('diff.largest', { a: className(t, vl.largest.truth), b: className(t, vl.largest.pred), n: vl.largest.added })}</p>}
      {vl && vl.peopleWorse.length > 0 && <p className="rx-cap">{t('diff.peopleWorse', { n: vl.peopleWorse.length })}</p>}
      <div className="rx-cols">
        <div><h4 className="accent">{t('diff.worse')} - {worse.length}</h4><ul className="rx-wlist">{worse.map(row)}</ul></div>
        <div><h4 className="good">{t('diff.better')} - {better.length}</h4><ul className="rx-wlist">{better.map(row)}</ul></div>
      </div>
    </Panel>
  )
}

/** Channel and feature-group ablation: change of F1 when a part is removed (model sensitivity). */
function AblationView({ exp }: { exp: Load<StatesExport> }) {
  const t = useRT(), num = useNum()
  if (exp.status !== 'ok') return <Panel title={t('abl.title')} kind="exp"><Fallback load={exp} name="states" /></Panel>
  const a = exp.data.ablation
  if (!a || !a.channels.length) return <Panel title={t('abl.title')} kind="exp"><p className="rx-fallback">{t('notInExport')}</p></Panel>
  const model = exp.data.models.find(m => m.id === a.model)?.name ?? a.model
  const series = [{ label: t('split.loso'), tone: 'b' as const }, { label: t('split.validation'), tone: 'coral' as const, fill: 'hatch' as const }]
  return (
    <Panel title={t('abl.title')} kind="exp" wide caption={<><b>{t('abl.sens')}</b> {t('abl.cap', { m: model, metric: 'F1-macro', b: num(a.base), v: num(a.baseVal) })} {a.desc}</>}
      table={<DataTable head={[t('col.channel'), 'F1 LOSO', 'Δ LOSO', 'Δ validation', ...exp.data.classes.map(c => t('col.recall') + ' ' + className(t, c))]} num={[false, true, true, true, ...exp.data.classes.map(() => true)]}
        rows={[...a.channels, ...a.groups].map(r => [r.name, num(r.f1), num(r.delta, 4), num(r.deltaVal, 4), ...r.recall.map(v => num(v, 3))])} />}>
      <div className="rx-pair">
        <div><h4>{t('abl.channels')}</h4>
          <BarsH title={t('abl.channels')} desc={t('abl.desc')} rows={[...a.channels].sort((x, y) => x.delta - y.delta).map(r => ({ id: r.id, label: r.name, values: [r.delta, r.deltaVal] }))}
            series={series} fmt={v => num(v, 3)} unit="Δ F1" /></div>
        {a.groups.length > 0 && <div><h4>{t('abl.groups')}</h4>
          <BarsH title={t('abl.groups')} desc={t('abl.desc')} rows={a.groups.map(r => ({ id: r.id, label: r.name, values: [r.delta, r.deltaVal] }))}
            series={series} fmt={v => num(v, 3)} unit="Δ F1" /></div>}
      </div>
    </Panel>
  )
}

/** Pre-registered hypotheses about the errors with their tested outcome. */
function HypothesisView({ exp }: { exp: Load<StatesExport> }) {
  const t = useRT(), num = useNum()
  if (exp.status !== 'ok' || !exp.data.hypotheses.length) return null
  return (
    <Panel title={t('states.p.hyp')} kind="exp" wide caption={t('states.p.hypCap')}>
      {exp.data.hypotheses.map(h => (
        <div key={h.id}>
          <Hypothesis>{maybe(t, 'states.hyp.' + h.id, h.statement)}</Hypothesis>
          <ul className="rx-checks">
            <li><OkMark ok={h.supported === true} />{h.supported ? t('states.hypYes') : t('states.hypNo')}</li>
            {Number.isFinite(h.n) && <li>{t('states.hypNums', { a: h.base, b: h.without, n: h.n, d: num(h.deltaF1, 4) })}</li>}
          </ul>
          <details className="rx-crit"><summary>{t('arc.hypSource')}</summary><p>{h.statement}</p></details>
        </div>
      ))}
    </Panel>
  )
}
