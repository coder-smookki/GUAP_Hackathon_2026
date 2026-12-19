'use client'
/**
 * Analytics pages of the stand: «Алгоритмы» (page 1) and «Разбор ошибок» (page 2).
 *
 * The first block of every section keeps the DOM, classes and data attributes of the original
 * research.js (`.title`, `.two`, `data-cmd`/`data-index` buttons), so the stand CSS and the
 * browser checks apply unchanged. Below it, «Подробные данные» adds the charts of the section.
 * Every selection is bound by model, query or class id (see research-store.ts), never by a
 * fixed position, and every number and label comes from the data files: evidence.json and
 * cases.json for the competition version, R/stand/*.json for the post-final experiments.
 * The data load lazily when the page opens; a failed file affects only its own section.
 */
import { useEffect, type ReactNode } from 'react'
import { useShallow } from 'zustand/react/shallow'
import { engine } from '@/lib/engine'
import { useCompetition } from '@/lib/research-data'
import { pick, setResearch, useResearch } from '@/lib/research-store'
import type { Competition } from '@/lib/research-types'
import { setStand, useStand } from '@/lib/store'
import { ArchiveDetails, ArchiveExplorer, ArchiveSummary } from './research/Archive'
import { Act, Badge, Switches, useRT } from './research/common'
import { ForecastDetails, ForecastErrorDetails, ForecastMain } from './research/Forecast'
import { SpeedMain } from './research/Speed'
import { StatesCompare, StatesDetails, StatesErrorDetails, StatesErrors } from './research/States'
import { SynthDetails, SynthMain } from './research/Synthesis'
import '@/styles/research.css'

/** Section keys of the algorithms page, in the order of the stand-store `topic` index. */
const ALG_TOPICS = ['states', 'forecast', 'archive', 'synth', 'speed'] as const
/** Section keys of the error page. */
const ERR_TOPICS = ['states', 'forecast', 'archive'] as const

/** Detail of the jury-tour event `priliv:tour`. */
interface TourDetail { page?: number; topic?: string; focus?: string; variant?: string; handled?: boolean }

/** Query of the selected competition forecast with the largest error at the first horizon. */
function largestErrorQuery(comp: Competition): string | undefined {
  const fc = comp.evidence.forecast
  const sel = pick(fc.methods, null)
  if (!sel) return undefined
  let best: string | undefined, err = -1
  for (const q of fc.queries) {
    const e = Math.abs((q.predictions[sel.id]?.[0] ?? NaN) - q.actual[0])
    if (e > err) { err = e; best = q.id }
  }
  return best
}

/** Scroll an element of the analytics page into view after the next paint. */
function reveal(selector: string) {
  requestAnimationFrame(() => requestAnimationFrame(() => {
    const el = document.querySelector(selector)
    if (el) el.scrollIntoView({ behavior: document.documentElement.dataset.motion === 'reduce' ? 'auto' : 'smooth', block: 'start' })
  }))
}

/** Apply a jury-tour step: open the section and select the named item. */
function applyTour(d: TourDetail, comp: Competition | null) {
  const page = d.page === 2 ? 2 : 1
  const list: readonly string[] = page === 2 ? ERR_TOPICS : ALG_TOPICS
  const topic = Math.max(0, list.indexOf(d.topic ?? ''))
  if (useStand.getState().page !== page) engine.navigate(page)
  setStand({ topic })
  const f = d.focus ?? ''
  if (d.topic === 'states') {
    const m = /^cell:([^>]+)>(.+)$/.exec(f)
    if (m) { setResearch({ cell: [m[1], m[2]], caseIndex: 0, errModel: null }); reveal('#research .matrix') }
    else { setResearch({ stateModel: f && f !== 'selected' ? f : null, stateSplit: 'loso' }); reveal('#research .two') }
  } else if (d.topic === 'forecast') {
    setResearch({ forecastQuery: f || (comp ? largestErrorQuery(comp) ?? null : null), horizon: d.variant === 'h10' ? 1 : 0, forecastMethod: null })
    reveal('#research .two')
  } else if (d.topic === 'archive') {
    setResearch({ archiveQuery: f || null, archiveVersion: d.variant ?? null, neighbour: 0 })
    reveal('#rx-archive')
  } else if (d.topic === 'synth') {
    setResearch({ synthGen: null })
    reveal(f === 'jsd-df1' ? '#rx-syn-jsd, #rx-syn-comp' : '#research .two')
  }
  d.handled = true
}

/** Content of the analytics page selected by the store (1 = algorithms, 2 = error analysis). */
export default function Research() {
  const t = useRT()
  const { page, topic: rawTopic } = useStand(useShallow((s) => ({ page: s.page, topic: s.topic })))
  const load = useCompetition()
  const comp = load.status === 'ok' ? load.data : null
  const errors = page === 2
  const topics: readonly string[] = errors ? ERR_TOPICS : ALG_TOPICS
  const topic = rawTopic >= 0 && rawTopic < topics.length ? rawTopic : 0
  const key = topics[topic]

  useEffect(() => {
    const on = (e: Event) => applyTour((e as CustomEvent<TourDetail>).detail ?? {}, comp)
    window.addEventListener('priliv:tour', on)
    return () => window.removeEventListener('priliv:tour', on)
  }, [comp])

  const act: Act = (cmd, i) => {
    const s = useResearch.getState()
    const ev = comp?.evidence
    switch (cmd) {
      case 'topic': setStand({ topic: i }); break
      case 'algo': if (ev) setResearch({ stateModel: ev.states.models[i]?.id ?? null }); break
      case 'protocol':
        if (key === 'forecast') setResearch({ forecastSplit: i ? 'validation' : 'loso' })
        else setResearch({ stateSplit: i ? 'validation' : 'loso' })
        break
      case 'err':
      case 'alg':
        if (cmd === 'err' && i === 1 && comp) setResearch({ forecastQuery: largestErrorQuery(comp) ?? null, horizon: 0 })
        setStand({ topic: i })
        engine.navigate(cmd === 'err' ? 2 : 1)
        break
      case 'hz': setResearch({ horizon: i ? 1 : 0 }); break
      case 'query': if (ev) setResearch({ forecastQuery: ev.forecast.queries[i]?.id ?? null }); break
      case 'archive': if (ev) setResearch({ archiveQuery: ev.archive.queries[i] ?? null, neighbour: 0 }); break
      case 'forecast': if (ev) setResearch({ forecastMethod: ev.forecast.methods[i]?.id ?? null }); break
      case 'gen': if (ev) setResearch({ synthGen: ev.synthesis.methods[i]?.id ?? null }); break
      case 'cell': if (ev) { const c = ev.states.classes, k = c.length; setResearch({ cell: [c[Math.floor(i / k)], c[i % k]], caseIndex: 0 }) } break
      case 'prev': setResearch({ caseIndex: s.caseIndex - 1 }); break
      case 'next': setResearch({ caseIndex: s.caseIndex + 1 }); break
      case 'dream': engine.dream(); break
    }
  }

  let main: ReactNode = null, more: ReactNode = null
  if (!comp) {
    main = <p className={'rx-fallback ' + load.status} role="status">{load.status === 'error' ? t('compBroken', { e: load.error }) : t('loading')}</p>
    if (key === 'archive') more = <ArchiveExplorer />
    if (key === 'speed') main = <SpeedMain />
  } else if (key === 'states') {
    main = errors ? <StatesErrors comp={comp} act={act} /> : <StatesCompare comp={comp} act={act} />
    more = errors ? <StatesErrorDetails comp={comp} /> : <StatesDetails comp={comp} />
  } else if (key === 'forecast') {
    main = <ForecastMain comp={comp} errors={errors} act={act} />
    more = errors ? <ForecastErrorDetails comp={comp} /> : <ForecastDetails comp={comp} />
  } else if (key === 'archive') {
    main = errors ? null : <ArchiveSummary comp={comp} act={act} />
    more = <><ArchiveExplorer /><ArchiveDetails comp={comp} /></>
  } else if (key === 'synth') {
    main = <SynthMain comp={comp} act={act} />
    more = <SynthDetails comp={comp} />
  } else {
    main = <SpeedMain />
  }

  const two = comp && key !== 'speed' && main
  return (
    <>
      <div className="title">
        <div>
          <h1>{errors ? t('page.err') : t('page.alg')}</h1>
          <p>{errors ? t('page.errLead') : t('page.algLead')}</p>
        </div>
        <Switches items={topics.map(k => t('topic.' + k))} k={topic} fn="topic" act={act} label={t('topics')} />
      </div>
      {two ? <div className="two">{main}</div> : main}
      {more && (
        <section className="rx-more" aria-label={t('more')}>
          <div className="rx-morehead">
            <h2>{t('more')}</h2>
            <p className="muted">{t('moreLead')}</p>
            <ul className="rx-layers"><li><Badge kind="comp" /><span>{t('layers.comp')}</span></li><li><Badge kind="exp" /><span>{t('layers.exp')}</span></li></ul>
          </div>
          {more}
        </section>
      )}
    </>
  )
}
