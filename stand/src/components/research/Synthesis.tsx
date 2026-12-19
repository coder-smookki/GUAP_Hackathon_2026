'use client'
/**
 * «Синтез» (task 3.2): the competition comparison of the two generators and the post-final
 * experiment - spectra and channel couplings of real and synthetic windows, the fixed seed
 * against the spread over seeds with the acceptance thresholds, and the verdict per generator.
 */
import { useShallow } from 'zustand/react/shallow'
import { Ic } from '@/lib/icons'
import { BarsH, BarsV, Heatmap, Lines, Strip, type StripGroup } from '@/lib/charts'
import { useExport } from '@/lib/research-data'
import { parseSynth, type SynthExport } from '@/lib/research-parse'
import { pick, setResearch, useResearch } from '@/lib/research-store'
import type { Competition } from '@/lib/research-types'
import { Act, Call, className, DataTable, Fallback, maybe, Metric, Note, OkMark, Panel, Source, Switches, useNum, useRT } from './common'

/** «Синтез» on the algorithms page: generator table, the chosen generator and the jump to the synthetic EEG. */
export function SynthMain({ comp, act }: { comp: Competition; act: Act }) {
  const t = useRT(), num = useNum()
  const exp = useExport('synth', parseSynth)
  const genId = useResearch(s => s.synthGen)
  const ms = comp.evidence.synthesis.methods
  const seeds = comp.evidence.synthesis.seeds
  const m = pick(ms, genId)!
  const sel = pick(ms, null)!
  const others = ms.filter(x => x.id !== sel.id)
  const fixed = exp.status === 'ok' ? (exp.data.generators.find(g => g.generator === sel.id) ?? exp.data.generators.find(g => g.selected))?.fixed : null
  const sign = (v: number) => (v >= 0 ? '+' : '') + num(v, 4)
  return (
    <>
      <div>
        <h2>{t('syn.title')}</h2>
        <p>{t('syn.lead', { g: ms.length, n: seeds.length, a: seeds[0], b: seeds[seeds.length - 1] })}</p>
        <table><tbody>
          <tr><th>{t('syn.gen')}</th><th>JSD<Ic name="arrowDown" /></th><th>Acc<Ic name="arrowDown" /></th><th>ΔF1<Ic name="arrowUp" /></th></tr>
          {ms.map((z) => <tr key={z.id}><td>{z.name}{z.selected ? ' *' : ''}</td><td>{num(z.jsd, 4)}</td><td>{num(z.acc)}</td><td>{sign(z.delta)}</td></tr>)}
        </tbody></table>
        <Note><strong>{t('syn.chosen', { name: sel.name })}</strong> {t('syn.accText', { p: num(100 * sel.acc, 1) })} {others.map(o => t('syn.other', { name: o.name, j: num(o.jsd, 4), p: num(100 * o.acc, 1) })).join(' ')}</Note>
        <p className="muted">{t('syn.metrics')}</p>
        {fixed ? <p className="muted">{t('syn.fixed', { s: exp.status === 'ok' ? exp.data.fixedSeed ?? fixed.seed : fixed.seed, j: num(fixed.jsd, 4), a: num(fixed.acc), d: sign(fixed.df1) })}</p> : <p className="muted">{t('syn.fixedMissing')}</p>}
      </div>
      <div className="sheet">
        <Switches items={ms.map(z => z.name)} k={Math.max(0, ms.findIndex(z => z.id === m.id))} fn="gen" act={act} label={t('syn.gen')} />
        <h3>{maybe(t, 'gen.' + m.id + '.title', m.name)}</h3>
        <p>{maybe(t, 'gen.' + m.id + '.text', t('gen.generic'))}</p>
        <Metric name={t('syn.dF1')} value={sign(m.delta) + ' ± ' + num(m.deltaStd, 4)} />
        <Metric name={t('syn.nn')} value={num(m.nn, 2)} />
        <Metric name={t('syn.copies')} value={String(m.copies)} />
        <p className="muted">{t('syn.nnNote')}{Math.abs(m.delta) < m.deltaStd ? ' ' + t('syn.spread') : ''}</p>
        <Call txt={t('syn.dream')} fn="dream" act={act} />
      </div>
    </>
  )
}

/** Labels of the pre-registered conditions, by condition key of synth.json. */
const condKey = (t: ReturnType<typeof useRT>, k: string) => { const s = t('syn.cond.' + k); return s === 'syn.cond.' + k ? k : s }

/** Detailed synthesis charts. */
export function SynthDetails({ comp }: { comp: Competition }) {
  const t = useRT(), num = useNum()
  const exp = useExport('synth', parseSynth)
  const st = useResearch(useShallow(s => ({ gen: s.synthGen, state: s.synthState })))
  const ms = comp.evidence.synthesis.methods
  const tones = ['a', 'b', 'coral', 'sky'] as const, fills = ['solid', 'hatch', 'dots', 'outline'] as const
  const compPanel = (
    <Panel id="rx-syn-comp" title={t('syn.p.comp', { n: comp.evidence.synthesis.seeds.length })} kind="comp" wide caption={t('syn.p.compCap')}
      table={<DataTable head={[t('syn.gen'), 'JSD', 'Acc', 'ΔF1', 'SD ΔF1', t('syn.nn'), t('syn.copies')]} num={[false, true, true, true, true, true, true]}
        rows={ms.map(m => [m.name + (m.selected ? ' *' : ''), num(m.jsd, 4), num(m.acc), num(m.delta, 4), num(m.deltaStd, 4), num(m.nn, 3), m.copies])} />}>
      <div className="rx-pair three">
        <BarsH title="JSD" desc={t('syn.p.jsdDesc')} unit={'JSD, ' + t('syn.lower')} fmt={v => num(v, 4)} rows={ms.map(m => ({ id: m.id, label: m.name, values: [m.jsd] }))} series={[{ label: 'JSD', tone: 'a' }]} />
        <BarsH title="Acc" desc={t('syn.p.accDesc')} unit={'Acc, ' + t('syn.lower')} fmt={v => num(v, 3)} domain={[0, 1]} rows={ms.map(m => ({ id: m.id, label: m.name, values: [m.acc] }))} series={[{ label: 'Acc', tone: 'b', fill: 'hatch' }]}
          refs={[{ value: 1 / 2, label: t('chance'), tone: 'soft' }]} />
        <BarsH title="ΔF1" desc={t('syn.p.dfDesc')} unit={'ΔF1, ' + t('syn.higher')} fmt={v => num(v, 4)} rows={ms.map(m => ({ id: m.id, label: m.name, values: [m.delta] }))} series={[{ label: 'ΔF1', tone: 'coral', fill: 'dots' }]} />
      </div>
    </Panel>
  )
  if (exp.status !== 'ok') return <div className="rx-grid">{compPanel}<Panel title={t('syn.p.seeds')} kind="exp"><Fallback load={exp} name="synth" /></Panel></div>
  const e = exp.data
  const gens = e.generators
  const g = pick(gens.filter(x => !x.selected), st.gen) ?? gens.find(x => !x.selected) ?? gens[0]
  const base = pick(gens, null)!
  const states = e.states.length ? e.states : Object.keys(e.realSpectra)
  const state = st.state && states.includes(st.state) ? st.state : states[0]
  const thr = e.thresholds
  const conds = [...new Set(gens.flatMap(x => Object.keys(x.summary?.conditions ?? {})))]
  const strips = (key: 'jsd' | 'acc' | 'df1' | 'df1Loso'): StripGroup[] => gens.filter(x => x.seeds.length).map((x, k) => ({
    id: x.id + key, label: x.name, values: x.seeds.map(s => s[key]).filter(Number.isFinite), tone: tones[k % 4],
    marker: key !== 'df1Loso' && x.fixed && Number.isFinite(x.fixed[key]) ? { value: x.fixed[key], label: t('syn.seedMark', { s: x.fixed.seed }) } : undefined,
  }))
  const pts = (v: number[] | undefined) => (v ?? []).map((y, i) => [e.freqs[i], y] as [number, number]).filter(p => Number.isFinite(p[0]) && Number.isFinite(p[1]))
  const stateSwitch = states.length > 1 && (
    <div className="switch rx-switch" role="group" aria-label={t('syn.state')}>
      {states.map(s => <button key={s} className={s === state ? 'on' : ''} aria-pressed={s === state} data-rx="synthState" data-id={s} onClick={() => setResearch({ synthState: s })}>{className(t, s)}</button>)}
    </div>
  )
  const genSwitch = gens.length > 1 && (
    <div className="switch rx-switch" role="group" aria-label={t('syn.gen')}>
      {gens.filter(x => !x.selected).map(x => <button key={x.id} className={x.id === g.id ? 'on' : ''} aria-pressed={x.id === g.id} data-rx="synthGen" data-id={x.id} onClick={() => setResearch({ synthGen: x.id })}>{x.name}</button>)}
    </div>
  )
  const sband = state ? g.spread[state] : undefined, bband = state ? base.spread[state] : undefined
  const realC = state ? e.realCoupling[state] : undefined
  const genC = state ? g.coupling[state] : undefined, baseC = state ? base.coupling[state] : undefined
  const realW = state ? e.realWaveforms[state] : undefined, genW = state ? g.waveforms[state] : undefined
  const fs = Number.isFinite(e.fs) && e.fs > 0 ? e.fs : NaN
  const persons = [...new Set(gens.flatMap(x => x.persons.validation.concat(x.persons.loso).map(p => p.person)))]
  const pd = (x: typeof gens[number], p: string) => x.persons.validation.concat(x.persons.loso).find(r => r.person === p)?.mean ?? null
  const closeKeys = ['nn_distance_ratio', 'share_closer_than_any_real', 'max_circ_corr_median', 'max_circ_corr_max', 'exact_copies_of_train', 'duplicates', 'max_abs_uV']
  const seedKeys = [['jsd', 'JSD', thr.jsd], ['acc', 'Acc 30 + 30', thr.acc], ['df1', 'ΔF1 validation', 0], ['df1Loso', 'ΔF1 LOSO', 0]] as const
  return (
    <div className="rx-grid">
      <Panel title={t('syn.p.verdict')} kind="exp" wide caption={e.criterion ? <details className="rx-crit"><summary>{t('criterion')}</summary><p>{e.criterion}</p></details> : undefined}
        table={<DataTable head={[t('syn.gen'), 'JSD M', 'Acc M', 'Me ΔF1', 'Me ΔF1 LOSO', 'ΔF1 > 0', t('syn.verdict')]} num={[false, true, true, true, true, true, false]}
          rows={gens.map(x => [x.name, num(x.summary?.jsdMean ?? NaN, 4), num(x.summary?.accMean ?? NaN, 3), num(x.summary?.df1Median ?? NaN, 4), num(x.summary?.df1MedianLoso ?? NaN, 4), x.summary ? x.summary.pos + ' / ' + x.summary.of : '-', x.verdict])} />}>
        <p className="rx-verdict"><OkMark ok={gens.some(x => !x.selected && x.accepted === true)} />{gens.some(x => !x.selected && x.accepted === true) ? t('syn.someAccepted') : t('syn.noneAccepted', { n: gens.filter(x => !x.selected).length, d: base.name })}</p>
        <div className="rx-scroll"><table className="rx-table rx-conds">
          <thead><tr><th>{t('syn.gen')}</th>{conds.map(c => <th key={c} className="n">{condKey(t, c)}</th>)}<th>{t('syn.verdict')}</th></tr></thead>
          <tbody>{gens.map(x => (
            <tr key={x.id}><td>{x.name}{x.selected ? ' *' : ''}</td>
              {conds.map(c => { const v = x.summary?.conditions[c]; return <td key={c} className={'n ' + (v ? 'good' : 'accent')}>{v == null ? '-' : <><OkMark ok={v} />{v ? t('yes') : t('no')}</>}</td> })}
              <td>{x.selected ? t('syn.baseline') : x.accepted ? t('syn.acc') : t('syn.rej')}</td></tr>
          ))}</tbody>
        </table></div>
        <p className="rx-cap">{t('syn.condNote', { j: thr.jsd == null ? '-' : num(thr.jsd, 2), a: thr.acc == null ? '-' : num(thr.acc, 2), p: e.juryProtocol || '-' })}</p>
      </Panel>
      {seedKeys.map(([key, label, ref], i) => {
        const groups = strips(key)
        if (!groups.length) return null
        return (
          <Panel key={key} id={'rx-syn-' + key} title={t('syn.p.seedOf', { m: label, n: Math.max(...groups.map(x => x.values.length)) })} kind="exp" caption={t('syn.p.seedCap', { s: e.fixedSeed ?? '-' })}>
            <Strip title={t('syn.p.seedOf', { m: label, n: groups[0].values.length })} desc={t('syn.p.seedDesc')} groups={groups} fmt={v => num(v, key === 'jsd' ? 3 : 2)} unit={label}
              refs={ref == null ? [] : [{ value: ref, label: i < 2 ? t('syn.thr', { v: num(ref, 2) }) : label.split(' ')[0] + ' = 0', tone: i < 2 ? 'coral' : 'soft' }]} />
          </Panel>
        )
      })}
      {state && (e.realSpectra[state] || g.spectra[state]) && <Panel title={t('syn.p.spec', { s: className(t, state) })} kind="exp" wide caption={<>{t('syn.p.specCap')} {e.notes.spectra}</>}>
        <div className="rx-tools">{stateSwitch}{genSwitch}</div>
        <Lines title={t('syn.p.spec', { s: className(t, state) })} desc={t('syn.p.specDesc')} unitX={t('unit.hz')} unitY={t('unit.db')} fmtX={v => num(v, 0)} fmtY={v => num(v, 0)} height={280}
          series={[
            { label: t('syn.real'), tone: 'a', points: pts(e.realSpectra[state]) },
            { label: base.name, tone: 'soft', dash: 'dot', points: pts(base.spectra[state]) },
            { label: g.name, tone: 'b', dash: 'dash', points: pts(g.spectra[state]) },
            ...(sband ? [{ label: g.name + ' p10', tone: 'b' as const, dash: 'dot' as const, points: pts(sband.p10) }, { label: g.name + ' p90', tone: 'b' as const, dash: 'dot' as const, points: pts(sband.p90) }] : []),
          ]} />
        {bband && <p className="rx-cap">{t('syn.bandNote')}</p>}
      </Panel>}
      {state && (realC || genC) && <Panel title={t('syn.p.coup', { s: className(t, state) })} kind="exp" wide caption={<>{t('syn.p.coupCap')} {e.notes.coupling}</>}
        table={<DataTable head={[t('syn.gen'), ...states.map(s => 'MAE ' + className(t, s))]} num={[false, ...states.map(() => true)]} rows={gens.map(x => [x.name, ...states.map(s => num(x.couplingMae[s] ?? NaN, 4))])} />}>
        <div className="rx-tools">{stateSwitch}{genSwitch}</div>
        <div className="rx-pair">
          {realC && <div><h4>{t('syn.real')}</h4><Heatmap title={t('syn.real')} desc={t('syn.p.coupDesc')} values={realC} rows={e.channels} cols={e.channels} fmt={v => num(v, 1)} diverging domain={[-1, 1]} maxCell={36} /></div>}
          {genC && <div><h4>{g.name}</h4><Heatmap title={g.name} desc={t('syn.p.coupDesc')} values={genC} rows={e.channels} cols={e.channels} fmt={v => num(v, 1)} diverging domain={[-1, 1]} tone="b" maxCell={36} /></div>}
          {realC && genC && <div><h4>{t('syn.diff')}</h4><Heatmap title={t('syn.diff')} desc={t('syn.p.coupDesc')} values={genC.map((r, i) => r.map((v, j) => v - (realC[i]?.[j] ?? NaN)))} rows={e.channels} cols={e.channels} fmt={v => num(v, 2)} diverging maxCell={36} /></div>}
          {realC && baseC && <div><h4>{t('syn.diffBase', { n: base.name })}</h4><Heatmap title={t('syn.diffBase', { n: base.name })} desc={t('syn.p.coupDesc')} values={baseC.map((r, i) => r.map((v, j) => v - (realC[i]?.[j] ?? NaN)))} rows={e.channels} cols={e.channels} fmt={v => num(v, 2)} diverging maxCell={36} /></div>}
        </div>
        <BarsH title={t('syn.p.coupMae')} desc={t('syn.p.coupMaeDesc')} unit="MAE" fmt={v => num(v, 3)}
          rows={gens.map(x => ({ id: x.id, label: x.name, values: states.map(s => x.couplingMae[s] ?? null) }))}
          series={states.map((s, k) => ({ label: className(t, s), tone: tones[k % 4], fill: fills[k % 4] }))} />
      </Panel>}
      {persons.length > 0 && <Panel title={t('syn.p.persons')} kind="exp" wide caption={e.notes.persons || t('syn.p.personsCap')}
        table={<DataTable head={[t('col.person'), ...gens.map(x => x.name)]} num={[false, ...gens.map(() => true)]} rows={persons.map(p => [p, ...gens.map(x => { const v = pd(x, p); return v == null ? '-' : num(v, 4) })])} />}>
        <BarsV title={t('syn.p.persons')} desc={t('syn.p.personsDesc')} unit="ΔF1" fmt={v => num(v, 2)} showValues={false}
          cols={persons.map(p => ({ id: p, label: p, values: gens.map(x => pd(x, p)) }))}
          series={gens.map((x, k) => ({ label: x.name, tone: tones[k % 4], fill: fills[k % 4] }))} />
      </Panel>}
      <Panel title={t('syn.p.close')} kind="exp" wide caption={t('syn.p.closeCap')}>
        <div className="rx-scroll"><DataTable head={[t('syn.gen'), ...closeKeys.map(k => condKey(t, k)), t('syn.movie')]} num={[false, ...closeKeys.map(() => true), true]}
          rows={gens.map(x => [x.name, ...closeKeys.map(k => { const v = x.closeness[k]; return typeof v === 'number' ? num(v, Number.isInteger(v) ? 0 : 3) : v == null ? '-' : String(v) }),
            x.fixed ? `${x.fixed.movieBase} - ${x.fixed.movieAug} / ${x.fixed.movieOf}` : '-'])} /></div>
      </Panel>
      {state && realW && genW && Number.isFinite(fs) && <Panel title={t('syn.p.wave', { s: className(t, state) })} kind="exp" wide caption={t('syn.p.waveCap', { ch: e.channels[0] ?? '' })}>
        <div className="rx-tools">{stateSwitch}{genSwitch}</div>
        <Lines title={t('syn.p.wave', { s: className(t, state) })} desc={t('syn.p.waveDesc')} unitX={t('unit.s')} unitY={t('unit.uv')} fmtX={v => num(v, 1)} fmtY={v => num(v, 0)} height={220}
          series={[{ label: t('syn.real'), tone: 'a', points: realW[0].map((v, i) => [i / fs, v] as [number, number]) }, { label: g.name, tone: 'b', dash: 'dash', points: genW[0].map((v, i) => [i / fs, v] as [number, number]) }]} />
      </Panel>}
      {compPanel}
      <Source name="synth" code={e.code} />
    </div>
  )
}
