'use client'
/**
 * «Архив» (task 3.1): the competition summary and the built-in archive explorer.
 *
 * The explorer replaces the external NeuroArt_Archive.html: six validation queries, two
 * versions, ten clickable neighbours each, query and neighbour spectra on one 1-40 Hz axis,
 * truth apart from the prediction and Top-1 apart from P@10. Every value comes from
 * archive.json (experiment layer) or evidence.json (competition layer).
 */
import { useState } from 'react'
import { useShallow } from 'zustand/react/shallow'
import { Ic } from '@/lib/icons'
import { BarsH, BarsV, Lines, Strip, type StripGroup } from '@/lib/charts'
import { useExport } from '@/lib/research-data'
import { parseArchive, type ArchiveExport, type ArchiveQuery, type ArchiveRun } from '@/lib/research-parse'
import { pick, setResearch, useResearch } from '@/lib/research-store'
import type { Competition } from '@/lib/research-types'
import { Act, Badge, DataTable, Fallback, Hypothesis, Note, OkMark, Options, Panel, Source, useNum, useRT, type T } from './common'

/** α and β band limits in Hz used by the whole stand (alpha [8, 13), beta [13, 30]). */
const BANDS = { alpha: [8, 13] as [number, number], beta: [13, 30] as [number, number] }

/** Competition summary of the archive: Top-1 and P@10 of both rankings and per-query hits. */
export function ArchiveSummary({ comp, act }: { comp: Competition; act: Act }) {
  const t = useRT(), num = useNum()
  const { archiveQuery } = useResearch(useShallow(s => ({ archiveQuery: s.archiveQuery })))
  const { queries, methods: ms } = comp.evidence.archive
  const nq = queries.length
  const qi = Math.max(0, archiveQuery ? queries.indexOf(archiveQuery) : 0)
  const sel = pick(ms, null)!
  const others = ms.filter(m => m.id !== sel.id)
  const hits = (m: { p10: number }) => Math.round(m.p10 * 10 * nq)
  const worst = queries.reduce((b, _, i) => (sel.perQuery[i] < sel.perQuery[b] ? i : b), 0)
  return (
    <>
      <div>
        <h2>{t('arc.title')}</h2>
        <p>{t('arc.lead')}</p>
        <table><tbody>
          <tr><th>{t('arc.method')}</th><th>Top-1<Ic name="arrowUp" /></th><th>P@10<Ic name="arrowUp" /></th></tr>
          {ms.map((m) => <tr key={m.id}><td>{m.name}{m.selected ? ' *' : ''}</td><td>{Math.round(m.top1 * nq)} / {nq}</td><td>{num(m.p10)}</td></tr>)}
        </tbody></table>
        <Note><strong>{t('arc.hitsOf', { k: hits(sel), n: 10 * nq })}</strong> {others.map(o => t('arc.insteadOf', { name: o.name, k: hits(o) })).join(' ')} {t('arc.selRule')}</Note>
        <p className="muted">{t('arc.small', { n: nq })}</p>
      </div>
      <div className="sheet">
        <h2>{t('arc.neigh')}</h2>
        <div className="opt"><small>{t('arc.query')}</small><Options items={queries} k={qi} fn="archive" title={t('arc.query')} act={act} /></div>
        <div className="answer"><b className="good">{t('arc.codeOk')}</b></div>
        {ms.map((m) => {
          const count = Math.round(m.perQuery[qi] * 10)
          return [
            <div key={m.id + 'r'} className="row"><span>{m.name}</span><b>{count} / 10</b></div>,
            <div key={m.id + 'd'} className="dots rx-dots" role="img" aria-label={t('arc.dotsAria', { k: count })}>{Array.from({ length: 10 }, (_, k) => <span key={k} className={k < count ? 'hit' : 'miss'} />)}</div>,
          ]
        })}
        <p className="muted">{t('arc.dotsNote')}</p>
        <p>{qi === worst ? t('arc.worstHere', { k: Math.round(sel.perQuery[qi] * 10) }) : t('arc.tryWorst', { id: queries[worst] })}</p>
      </div>
    </>
  )
}

/** Version id for the tour words "current" and "prototype". */
export function versionFor(e: ArchiveExport, variant: string | undefined): string | null {
  if (!variant) return null
  if (variant === 'current') return pick(e.methods, null)?.id ?? null
  if (variant === 'prototype') return e.methods.find(m => m.experimental)?.id ?? null
  return e.methods.some(m => m.id === variant) ? variant : null
}

/** Localised eye state. */
const eyes = (t: T, s: string) => (s === 'open' || s === 'closed' ? t('eyes.' + s) : s || '-')

/** Number of distinct people (codes) among the gallery windows. */
function galleryStats(e: ArchiveExport) {
  const ws = Object.values(e.windows)
  const gallery = ws.filter(w => w.role === 'gallery')
  return { people: new Set(gallery.map(w => w.code)).size, gallery: gallery.length, queries: e.queries.length }
}

/** Explanation of one query under one version, built from the run fields. */
function explain(t: T, num: (n: number, d?: number) => string, e: ArchiveExport, q: ArchiveQuery, vid: string): string {
  const r = q.runs[vid]
  if (!r) return ''
  const m = e.methods.find(x => x.id === vid)
  const parts = [r.codeOk ? t('arc.x.codeOk', { c: q.code }) : t('arc.x.codeBad', { c: r.predCode, t: q.code })]
  if (r.assignment === 'joint') {
    const partner = e.queries.find(o => o.id !== q.id && o.runs[vid]?.predCode === r.predCode)
    parts.push(partner
      ? t('arc.x.pair', { a: num(r.eyesRaw, 2), b: num(partner.runs[vid].eyesRaw, 2), s: num(r.eyesScore, 2), p: eyes(t, r.eyesPred) })
      : t('arc.x.centred', { s: num(r.eyesScore, 2), p: eyes(t, r.eyesPred) }))
  } else {
    parts.push(t('arc.x.prob', { s: num(r.eyesScore, 2), p: eyes(t, r.eyesPred) }))
  }
  parts.push(r.eyesOk ? t('arc.x.eyesOk') : t('arc.x.eyesBad', { t: eyes(t, q.eyes) }))
  const wrongMode = r.neighbours.filter(n => !n.hit).length
  parts.push(t('arc.x.hits', { k: r.hits, m: m?.name ?? vid }) + (wrongMode && r.eyesOk ? ' ' + t('arc.x.galleryErr', { k: wrongMode }) : ''))
  return parts.join(' ')
}

/** Hit marks of the ten neighbours as a strip. */
function Ticks({ run }: { run: ArchiveRun | undefined }) {
  return <span className="rx-ticks" aria-hidden="true">{(run?.neighbours ?? []).map((n, k) => <i key={k} className={n.hit ? 'hit' : 'miss'} />)}</span>
}

/** Built-in archive explorer with version cards, query chips, spectra and the neighbour table. */
export function ArchiveExplorer() {
  const t = useRT(), num = useNum()
  const exp = useExport('archive', parseArchive)
  const st = useResearch(useShallow(s => ({ v: s.archiveVersion, q: s.archiveQuery, n: s.neighbour })))
  const [hover, setHover] = useState<number | null>(null)
  if (exp.status !== 'ok') return <section className="rx-explorer" id="rx-archive"><div className="rx-head"><h3>{t('arc.explorer')}</h3><Badge kind="exp" /></div><Fallback load={exp} name="archive" /></section>
  const e = exp.data
  if (!e.queries.length || !e.methods.length) return <section className="rx-explorer" id="rx-archive"><p className="rx-fallback">{t('notInExport')}</p></section>
  const version = pick(e.methods, versionFor(e, st.v ?? undefined) ?? st.v)!
  const q = e.queries.find(x => x.id === st.q) ?? e.queries[0]
  const qi = e.queries.indexOf(q)
  const run = q.runs[version.id]
  const neigh = run?.neighbours ?? []
  const ni = Math.min(Math.max(0, st.n), Math.max(0, neigh.length - 1))
  const nb = neigh[ni]
  const qw = e.windows[q.id], nw = nb ? e.windows[nb.id] : undefined
  const stats = galleryStats(e)
  const pts = (psd: number[] | undefined) => (psd ?? []).map((v, i) => [e.freq[i], v] as [number, number]).filter(p => Number.isFinite(p[0]) && Number.isFinite(p[1]))
  const at = (psd: number[] | undefined, f: number | null) => { if (!psd || f == null) return NaN; let b = 0; e.freq.forEach((x, i) => { if (Math.abs(x - f) < Math.abs(e.freq[b] - f)) b = i }); return psd[b] }
  const totals = (id: string) => e.totals[id] ?? { top1: NaN, n: NaN, hits: NaN, of: NaN }
  const no = (i: number) => String(i + 1).padStart(2, '0')
  return (
    <section className="rx-explorer" id="rx-archive" aria-label={t('arc.explorer')}>
      <div className="rx-xhead">
        <div>
          <h3>{t('arc.explorer')} <Badge kind="exp" /></h3>
          <p className="muted">{t('arc.stats', { p: stats.people, g: stats.gallery, q: stats.queries, s: e.split })}</p>
        </div>
        <div className="rx-versions" role="radiogroup" aria-label={t('arc.version')}>
          {e.methods.map(m => {
            const tt = totals(m.id)
            return (
              <button key={m.id} role="radio" aria-checked={m.id === version.id} className={'rx-version' + (m.id === version.id ? ' on' : '')} data-rx="version" data-id={m.id} onClick={() => setResearch({ archiveVersion: m.id, neighbour: 0 })}>
                <span className="rx-vname"><i className="rx-radio" aria-hidden="true" />{m.name}{m.experimental && <small className="rx-exp">{t('arc.experimental')}</small>}</span>
                <span className="rx-vstats">
                  <span>P@10 <b>{num(100 * tt.hits / tt.of, 1)} %</b></span><span className="muted">{tt.hits}/{tt.of}</span>
                  <span>Top-1 <b>{tt.top1}/{tt.n}</b></span>
                </span>
              </button>
            )
          })}
        </div>
      </div>

      <div className="rx-qhead"><b>{t('arc.pickQuery')}</b><small>{t('arc.tickLegend')}</small></div>
      <div className="rx-queries" role="group" aria-label={t('arc.pickQuery')}>
        {e.queries.map((x, i) => {
          const r = x.runs[version.id]
          return (
            <button key={x.id} className={'rx-query' + (x.id === q.id ? ' on' : '')} aria-pressed={x.id === q.id} data-rx="query" data-id={x.id} onClick={() => setResearch({ archiveQuery: x.id, neighbour: 0 })}>
              <span className="rx-qrow"><b>№ {no(i)}</b><b className={r && r.hits === 10 ? 'good' : 'accent'}>{r ? r.hits : '-'}/10</b></span>
              <code>{x.id}</code>
              <Ticks run={r} />
            </button>
          )
        })}
      </div>

      <div className="rx-xcols">
        <div className="rx-card">
          <div className="rx-qrow"><h4>{t('arc.queryN', { n: no(qi) })}</h4><code>{q.id}</code></div>
          <div className="rx-truth">
            <div><small>{t('arc.truth')}</small><code>{q.code}</code><span>{eyes(t, q.eyes)}</span></div>
            {run && <div><small>{t('arc.pred', { m: version.name })}</small>
              <code className={run.codeOk ? 'good' : 'accent'}><OkMark ok={run.codeOk} />{run.predCode}</code>
              <span className={run.eyesOk ? 'good' : 'accent'}><OkMark ok={run.eyesOk} />{eyes(t, run.eyesPred)}</span></div>}
          </div>
          <Lines title={t('arc.spec', { q: q.id })} desc={t('arc.specDesc')} unitX={t('unit.hz')} unitY={t('unit.db')}
            fmtX={v => num(v, 0)} fmtY={v => num(v, 0)} domainX={[e.freq[0] ?? 1, e.freq[e.freq.length - 1] ?? 40]} height={270}
            bands={[{ x0: BANDS.alpha[0], x1: BANDS.alpha[1], label: 'α', tone: 'a' }, { x0: BANDS.beta[0], x1: BANDS.beta[1], label: 'β', tone: 'b' }]}
            series={[{ label: t('arc.qLine', { id: q.id }), tone: 'a', points: pts(qw?.psd) }, ...(nb ? [{ label: t('arc.nLine', { r: nb.rank, id: nb.id }), tone: 'sky' as const, dash: 'dash' as const, points: pts(nw?.psd) }] : [])]}
            hover={hover} onHover={setHover} />
          <p className="rx-read" aria-live="polite">{hover != null ? <>{num(hover, 1)} {t('unit.hz')}<span className="good">{num(at(qw?.psd, hover), 1)} {t('unit.db')}</span>{nb && <span className="lav">{num(at(nw?.psd, hover), 1)} {t('unit.db')}</span>}</> : t('arc.hoverHint')}</p>
          <p className="rx-cap">{t('arc.psdDef')}</p>
          <div className={'rx-explain ' + (run?.hits === 10 ? 'good' : 'bad')}>{explain(t, num, e, q, version.id)}</div>
        </div>
        <div className="rx-card">
          <div className="rx-qrow"><h4>{t('arc.top10')}</h4><span>P@10 <b className={run?.hits === 10 ? 'good' : 'accent'}>{run ? num(100 * run.hits / Math.max(1, neigh.length), 0) : '-'} %</b></span></div>
          <div className="rx-scroll"><table className="rx-table rx-ntable" data-rx="neighbours" data-version={version.id} data-query={q.id}>
            <thead><tr><th>№</th><th>{t('col.id')}</th><th>{t('col.code')}</th><th>{t('col.eyes')}</th><th className="n">{t('col.score')}</th><th className="n">{t('col.hit')}</th></tr></thead>
            <tbody>
              {neigh.map((n, i) => (
                <tr key={n.id} className={i === ni ? 'on' : ''}>
                  <td>{n.rank}</td>
                  <td><button className="rx-link" data-rx="neighbour" data-id={n.id} data-rank={n.rank} aria-pressed={i === ni} onClick={() => setResearch({ neighbour: i })}><code>{n.id}</code></button></td>
                  <td><code>{n.code}</code></td>
                  <td>{eyes(t, n.eyes)}</td>
                  <td className="n">{num(n.score, 3)}</td>
                  <td className={'n ' + (n.hit ? 'good' : 'accent')}><OkMark ok={n.hit} />{n.hit ? t('arc.hit') : t('arc.miss')}</td>
                </tr>
              ))}
            </tbody>
          </table></div>
          <p className="rx-cap">{nb ? t('arc.nbNote', { c: nb.code, e: eyes(t, nb.eyes), p: eyes(t, nb.eyesPred) }) : ''} {t('arc.hitDef')}</p>
        </div>
      </div>
      <Source name="archive" code={e.code} />
    </section>
  )
}

/** Detailed archive charts: per-query hits, gallery-size sweep, train factors and the two explanation cards. */
export function ArchiveDetails({ comp }: { comp: Competition }) {
  const t = useRT(), num = useNum()
  const exp = useExport('archive', parseArchive)
  const ev = comp.evidence.archive
  const compPanel = (
    <Panel title={t('arc.p.comp')} kind="comp" caption={t('arc.p.compCap')}>
      <BarsV title={t('arc.p.comp')} desc={t('arc.p.compDesc')} unit={t('arc.hitsUnit')} fmt={v => num(v, 0)} domain={[0, 10]}
        cols={ev.queries.map((q, i) => ({ id: q, label: q, values: ev.methods.map(m => Math.round(m.perQuery[i] * 10)) }))}
        series={ev.methods.map((m, k) => ({ label: m.name + (m.selected ? ' *' : ''), tone: k ? 'b' : 'a', fill: k ? 'hatch' : 'solid' }))} />
    </Panel>
  )
  if (exp.status !== 'ok') return <div className="rx-grid">{compPanel}<Panel title={t('arc.p.sweep')} kind="exp"><Fallback load={exp} name="archive" /></Panel></div>
  const e = exp.data
  const vs = e.methods
  const tones = ['a', 'b', 'coral'] as const, fills = ['solid', 'hatch', 'dots'] as const
  const series = [...vs.map((m, k) => ({ label: m.name, tone: tones[k % 3], fill: fills[k % 3] }))]
  const single = e.single
  const cols = e.queries.map((q, i) => ({ id: q.id, label: q.id, values: [...vs.map(m => q.runs[m.id]?.hits ?? null), ...(single ? [single.perQuery[i] ?? null] : [])] }))
  if (single) series.push({ label: t('arc.single'), tone: 'coral', fill: 'dots' })
  const v1 = pick(vs, null)!, v2 = vs.find(m => m.id !== v1.id)
  const gain = v2 ? e.queries.reduce<ArchiveQuery | null>((b, q) => { const d = (q.runs[v2.id]?.hits ?? 0) - (q.runs[v1.id]?.hits ?? 0); return !b || d > (b.runs[v2.id]?.hits ?? 0) - (b.runs[v1.id]?.hits ?? 0) ? q : b }, null) : null
  const flat = v2 ? e.queries.find(q => (q.runs[v2.id]?.hits ?? 0) <= (q.runs[v1.id]?.hits ?? 0)) : undefined
  const strips: StripGroup[] = []
  for (const r of e.sweep) for (const m of vs) {
    const v = r.perSplit[m.id + '_p10']
    if (v?.length) strips.push({ id: r.held + m.id, label: t('arc.heldLabel', { k: r.held, m: m.name }), values: v, tone: m.id === v1.id ? 'a' : 'b' })
  }
  const open = (qid: string, vid: string) => { setResearch({ archiveQuery: qid, archiveVersion: vid, neighbour: 0 }); document.getElementById('rx-archive')?.scrollIntoView({ behavior: 'smooth', block: 'start' }) }
  return (
    <div className="rx-grid">
      <Panel title={t('arc.p.hits')} kind="exp" wide caption={<>{t('arc.p.hitsCap')} {single && t('arc.singleCap', { k: single.hits, n: single.of })}</>}
        table={<DataTable head={[t('col.query'), ...series.map(s => s.label)]} num={[false, ...series.map(() => true)]} rows={cols.map(c => [c.label, ...c.values.map(v => (v == null ? '-' : v + ' / 10'))])} />}>
        <BarsV title={t('arc.p.hits')} desc={t('arc.p.hitsDesc')} unit={t('arc.hitsUnit')} fmt={v => num(v, 0)} domain={[0, 10]} cols={cols} series={series}
          onSelect={id => open(id, v1.id)} />
      </Panel>
      {gain && v2 && <ExplainCard e={e} q={gain} a={v1.id} b={v2.id} title={t('arc.p.gain', { id: gain.id })} open={open} />}
      {flat && v2 && <ExplainCard e={e} q={flat} a={v1.id} b={v2.id} title={t('arc.p.flat', { id: flat.id })} open={open} />}
      {compPanel}
      {e.sweep.length > 0 && <>
        <Panel title={t('arc.p.sweep')} kind="exp" wide caption={<>{t('arc.p.sweepCap')} {e.criterion && <details className="rx-crit"><summary>{t('criterion')}</summary><p>{e.criterion}</p></details>}</>}
          table={<DataTable head={[t('arc.held'), t('arc.splits'), ...vs.flatMap(m => ['Top-1 ' + m.id, 'P@10 ' + m.id]), t('arc.wins'), t('arc.ties'), t('arc.losses')]} num={[true, true, ...vs.flatMap(() => [true, true]), true, true, true]}
            rows={e.sweep.map(r => [r.held, r.splits, ...vs.flatMap(m => [num(r.top1[m.id]), num(r.p10[m.id])]), r.p10Wins, r.p10Ties, r.p10Losses])} />}>
          <div className="rx-pair">
            <BarsV title={t('arc.p.sweepTop1')} desc={t('arc.p.sweepDesc')} unit="Top-1" fmt={v => num(v, 2)} domain={[0, 1]}
              cols={e.sweep.map(r => ({ id: 'h' + r.held, label: t('arc.heldShort', { k: r.held }), values: vs.map(m => r.top1[m.id] ?? null) }))}
              series={vs.map((m, k) => ({ label: m.name, tone: tones[k % 3], fill: fills[k % 3] }))} />
            <BarsV title={t('arc.p.sweepP10')} desc={t('arc.p.sweepDesc')} unit="P@10" fmt={v => num(v, 2)} domain={[0, 1]}
              cols={e.sweep.map(r => ({ id: 'p' + r.held, label: t('arc.heldShort', { k: r.held }), values: vs.map(m => r.p10[m.id] ?? null) }))}
              series={vs.map((m, k) => ({ label: m.name, tone: tones[k % 3], fill: fills[k % 3] }))} />
          </div>
          <BarsH title={t('arc.p.lost')} desc={t('arc.p.lostDesc')} unit={t('unit.splits')} fmt={v => num(v, 0)}
            rows={e.sweep.map(r => ({ id: 'l' + r.held, label: t('arc.heldShort', { k: r.held }), values: [r.p10Wins, r.p10Ties, r.p10Losses] }))}
            series={[{ label: t('arc.wins'), tone: 'a' }, { label: t('arc.ties'), tone: 'soft', fill: 'dots' }, { label: t('arc.losses'), tone: 'coral', fill: 'hatch' }]} />
        </Panel>
        {strips.length > 0 && <Panel title={t('arc.p.dist')} kind="exp" wide caption={t('arc.p.distCap')}>
          <Strip title={t('arc.p.dist')} desc={t('arc.p.distDesc')} groups={strips} fmt={v => num(v, 2)} unit="P@10" domain={[0, 1]} />
        </Panel>}
      </>}
      {e.hypothesis && <Panel title={t('arc.p.hyp')} kind="exp" wide caption={t('arc.p.hypCap')}
        table={e.validationAblation.length ? <DataTable head={[t('arc.variant'), 'Top-1', t('arc.hitsCol')]} num={[false, true, true]} rows={e.validationAblation.map(a => [variantName(t, e, a.variant), a.top1.join(' / '), a.hits.join(' / ')])} /> : undefined}>
        <Hypothesis>{t('arc.hypText')}</Hypothesis>
        <ul className="rx-checks">
          <li><OkMark ok={e.hypothesis.supported === true} />{e.hypothesis.supported ? t('arc.hypSupported') : t('arc.hypNot')}</li>
          {e.hypothesis.validation && <li>{t('arc.hypVal', { a: e.hypothesis.validation.top1.join(' / '), b: e.hypothesis.validation.hits.join(' / ') })}</li>}
        </ul>
        <p className="rx-cap">{t('arc.hypCaveat')}</p>
        <details className="rx-crit"><summary>{t('arc.hypSource')}</summary><p>{e.hypothesis.statement} {e.hypothesis.caveat}</p></details>
        {e.sweep.some(r => r.ablation.with_diffs) && <BarsV title={t('arc.p.hyp')} desc={t('arc.p.hypDesc')} unit="P@10" fmt={v => num(v, 2)} domain={[0, 1]}
          cols={e.sweep.map(r => ({ id: 'd' + r.held, label: t('arc.heldShort', { k: r.held }), values: Object.keys(r.ablation).map(k => r.ablation[k].p10) }))}
          series={Object.keys(e.sweep[0].ablation).map((k, i) => ({ label: variantName(t, e, k), tone: (['a', 'b', 'coral', 'sky', 'soft', 'fg'] as const)[i % 6], fill: (['solid', 'hatch', 'dots', 'outline'] as const)[i % 4] }))} />}
      </Panel>}
      {e.trainDiag && e.trainDiag.ablation.length > 0 && (
        <Panel title={t('arc.p.factors', { n: e.trainDiag.codes })} kind="exp" caption={t('arc.p.factorsCap')}
          table={<DataTable head={[t('arc.variant'), 'Top-1', 'P@10']} num={[false, true, true]} rows={e.trainDiag.ablation.map(a => [a.label, a.top1.join(' / '), a.p10.join(' / ')])} />}>
          <BarsH title={t('arc.p.factors', { n: e.trainDiag.codes })} desc={t('arc.p.factorsDesc')} unit={t('unit.share')} fmt={v => num(v, 2)} domain={[0, 1]}
            rows={[...Object.entries(e.trainDiag.top1).map(([k, v]) => ({ id: 'base' + k, label: (vs.find(m => m.id === k)?.name ?? k), values: [v[0] / v[1], e.trainDiag!.p10[k] ? e.trainDiag!.p10[k][0] / e.trainDiag!.p10[k][1] : null] })),
              ...e.trainDiag.ablation.map((a, i) => ({ id: 'a' + i, label: a.label, values: [a.top1[0] / a.top1[1], a.p10[0] / a.p10[1]] }))]}
            series={[{ label: 'Top-1', tone: 'a' }, { label: 'P@10', tone: 'b', fill: 'hatch' }]} />
          <p className="rx-cap">{t('arc.mixedFolds')}</p>
        </Panel>
      )}
    </div>
  )
}

/** Readable name of an archive variant: a method name, a train-diagnostic label or the raw key. */
function variantName(t: T, e: ArchiveExport, k: string): string {
  const m = e.methods.find(x => x.id === k)
  if (m) return m.name
  const tr = t('arc.var.' + k)
  if (tr !== 'arc.var.' + k) return tr
  return e.trainDiag?.ablation.find(a => a.variant === k)?.label ?? k
}

/** Card that explains one query: hits of both versions and the computed reason. */
function ExplainCard({ e, q, a, b, title, open }: { e: ArchiveExport; q: ArchiveQuery; a: string; b: string; title: string; open: (q: string, v: string) => void }) {
  const t = useRT(), num = useNum()
  const ra = q.runs[a], rb = q.runs[b]
  const name = (id: string) => e.methods.find(m => m.id === id)?.name ?? id
  return (
    <Panel title={title} kind="exp">
      <div className="rx-kpis">
        <button className="rx-kpi" data-rx="openQuery" data-id={q.id} data-version={a} onClick={() => open(q.id, a)}><small>{name(a)}</small><b className={ra?.hits === 10 ? 'good' : 'accent'}>{ra?.hits ?? '-'}/10</b><span>{ra ? (ra.codeOk ? t('arc.codeOkShort') : t('arc.codeBadShort')) : ''}</span></button>
        <Ic name="arrowRight" />
        <button className="rx-kpi" data-rx="openQuery" data-id={q.id} data-version={b} onClick={() => open(q.id, b)}><small>{name(b)}</small><b className={rb?.hits === 10 ? 'good' : 'accent'}>{rb?.hits ?? '-'}/10</b><span>{rb ? (rb.codeOk ? t('arc.codeOkShort') : t('arc.codeBadShort')) : ''}</span></button>
      </div>
      <p className="rx-cap">{explain(t, num, e, q, a)}</p>
      <p className="rx-cap">{explain(t, num, e, q, b)}</p>
      {ra && rb && ra.hits === rb.hits && <p className="rx-cap"><b>{t('arc.noGain', { k: ra.hits })}</b></p>}
    </Panel>
  )
}
