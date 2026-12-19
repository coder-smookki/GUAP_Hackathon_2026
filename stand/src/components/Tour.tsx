'use client'
/**
 * "Показ жюри": a short guided route over the key moments of the stand with manual
 * Next / Back and an exit to free mode. Two routes follow page 14 of the audit: a 60-second
 * version and the defence script of up to five minutes. Entering a step only moves the
 * interface; sound starts only from an action button the presenter presses. Research views
 * are focused through the `priliv:tour` window event; when no listener handles it the tour
 * falls back to the section and topic index and says that the item must be opened by hand.
 */
import { useEffect, useRef } from 'react'
import { useShallow } from 'zustand/react/shallow'
import { engine } from '@/lib/engine'
import { useT } from '@/lib/i18n'
import { dict } from '@/lib/i18n/ui'
import { setStand, useStand } from '@/lib/store'
import { UxIcon } from './ux/icons'
import { setUx, useUx, type TourRoute } from './ux/state'

type Topic = 'states' | 'forecast' | 'archive' | 'synth'

/** Detail of the `priliv:tour` event; a listener sets `handled` when it applied the focus. */
export interface TourFocus { page: 1 | 2; topic: Topic; focus?: string; variant?: string; handled: boolean }

/** One button that performs a demonstration action. */
interface Act { id: string; label: string; run: () => void }

/** One step of a route. */
interface Step { id: string; time: string; title: string; say: string; show: string; enter: () => Promise<boolean>; acts: Act[] }

const TOPICS: Record<Topic, number> = { states: 0, forecast: 1, archive: 2, synth: 3 }

/** Wait for the next animation frame so freshly mounted sections can listen. */
const frame = () => new Promise<void>(r => requestAnimationFrame(() => r()))

/** Pause playback if it runs. */
function pause() {
  if (useStand.getState().playing) engine.toggle()
}

/** Open the installation with the given source and the full mix, without starting sound. */
function lab(source?: 0 | 1, rewind = false) {
  engine.navigate(0)
  const st = useStand.getState()
  if (st.solo) engine.isolate(st.solo)
  if (source !== undefined && Number(st.source) !== source) engine.changeSource(source)
  if (rewind) { pause(); engine.seek(0) }
}

/** Open a research section and ask it to focus one item; returns whether a listener handled it. */
async function research(page: 1 | 2, topic: Topic, focus?: string, variant?: string, fallback?: () => void): Promise<boolean> {
  pause()
  engine.navigate(page)
  setStand({ topic: TOPICS[topic] })
  await frame()
  const detail: TourFocus = { page, topic, focus, variant, handled: false }
  window.dispatchEvent(new CustomEvent('priliv:tour', { detail }))
  if (!detail.handled && fallback) fallback()
  return detail.handled
}

/** Index of an ID in a list of the loaded evidence, or -1. */
function indexOf(list: { id: string }[] | string[] | undefined, id: string): number {
  if (!list) return -1
  return (list as (string | { id: string })[]).findIndex(x => (typeof x === 'string' ? x : x.id) === id)
}

/** Build both routes with translated texts. */
function routes(t: (k: string) => string): Record<TourRoute, Step[]> {
  const listen: Act = { id: 'listen', label: t('act.listen'), run: () => { lab(0); engine.start() } }
  const peakA: Act = { id: 'peakA', label: t('act.peakA'), run: () => { lab(); engine.peak(0) } }
  const peakB: Act = { id: 'peakB', label: t('act.peakB'), run: () => { lab(); engine.peak(1) } }
  const soloA: Act = { id: 'soloA', label: t('act.soloA'), run: () => { engine.navigate(0); engine.isolate(1) } }
  const soloB: Act = { id: 'soloB', label: t('act.soloB'), run: () => { engine.navigate(0); engine.isolate(2) } }
  const synth: Act = { id: 'synth', label: t('act.synth'), run: () => engine.dream() }
  const done = async () => true
  const forecastFallback = () => {
    const k = indexOf(useStand.getState().data?.evidence.forecast.queries, '16d650efe936')
    if (k >= 0) setStand({ whichCase: k, horizon: 0 })
  }
  const archiveFallback = () => {
    const k = indexOf(useStand.getState().data?.evidence.archive.queries, '470754fcbd95')
    if (k >= 0) setStand({ whichQuery: k })
  }
  const horizon = (h: 0 | 1): Act => ({
    id: h ? 'h10' : 'h5', label: t(h ? 'act.h10' : 'act.h5'),
    run: () => { void research(2, 'forecast', '16d650efe936', h ? 'h10' : 'h5', () => setStand({ horizon: h })) },
  })
  const version = (v: 'current' | 'prototype'): Act => ({
    id: v, label: t('act.' + v),
    run: () => { void research(1, 'archive', '470754fcbd95', v, archiveFallback) },
  })
  return {
    short: [
      { id: 'listen', time: '0:00-0:15', title: t('ts.listenT'), say: t('ts.listen'), show: t('ts.listenDo'), enter: async () => { lab(0, true); return done() }, acts: [listen] },
      { id: 'peaks', time: '0:15-0:30', title: t('ts.peaksT'), say: t('ts.peaks'), show: t('ts.peaksDo'), enter: async () => { lab(0); return done() }, acts: [peakA, peakB, soloA, soloB] },
      { id: 'synth', time: '0:30-0:45', title: t('ts.synthT'), say: t('ts.synth'), show: t('ts.synthDo'), enter: async () => { lab(); return done() }, acts: [synth] },
      { id: 'check', time: '0:45-1:00', title: t('ts.checkT'), say: t('ts.check'), show: t('ts.checkDo'), enter: () => research(1, 'states', 'selected'), acts: [] },
    ],
    full: [
      { id: 'record', time: '0:00-0:35', title: t('tf.recordT'), say: t('tf.record'), show: t('tf.recordDo'), enter: async () => { lab(0, true); return done() }, acts: [listen, peakA, peakB, soloA, soloB] },
      { id: 'synth', time: '0:35-0:55', title: t('tf.synthT'), say: t('tf.synth'), show: t('tf.synthDo'), enter: async () => { lab(); return done() }, acts: [synth] },
      { id: 'model', time: '0:55-1:25', title: t('tf.modelT'), say: t('tf.model'), show: t('tf.modelDo'), enter: () => research(1, 'states', 'selected'), acts: [] },
      { id: 'error', time: '1:25-1:55', title: t('tf.errorT'), say: t('tf.error'), show: t('tf.errorDo'), enter: () => research(2, 'states', 'cell:rest>focus', undefined, () => setStand({ actual: 0, guess: 1, caseIndex: 0 })), acts: [] },
      { id: 'forecast', time: '1:55-2:35', title: t('tf.forecastT'), say: t('tf.forecast'), show: t('tf.forecastDo'), enter: () => research(2, 'forecast', '16d650efe936', undefined, forecastFallback), acts: [horizon(0), horizon(1)] },
      { id: 'archive', time: '2:35-3:50', title: t('tf.archiveT'), say: t('tf.archive'), show: t('tf.archiveDo'), enter: () => research(1, 'archive', '470754fcbd95', 'current', archiveFallback), acts: [version('current'), version('prototype')] },
      { id: 'dream', time: '3:50-5:00', title: t('tf.dreamT'), say: t('tf.dream'), show: t('tf.dreamDo'), enter: () => research(1, 'synth', 'jsd-df1'), acts: [synth] },
    ],
  }
}

/** Open the tour panel at the route chooser. */
export function openTour() {
  setUx({ tourOpen: true, route: null, step: 0, collapsed: false, missing: false })
}

/** Close the tour and leave the interface as it is (free mode). */
export function closeTour() {
  setUx({ tourOpen: false, route: null, step: 0, missing: false })
}

/** Floating tour panel. */
export default function Tour() {
  const t = useT(dict)
  const { tourOpen, route, step, collapsed, missing } = useUx(useShallow(s => ({ tourOpen: s.tourOpen, route: s.route, step: s.step, collapsed: s.collapsed, missing: s.missing })))
  const page = useStand(s => s.page)
  const ready = useStand(s => !!s.data)
  const panel = useRef<HTMLElement>(null)
  const all = routes(t)
  const steps = route ? all[route] : []
  const cur = steps[step]

  useEffect(() => {
    if (!tourOpen) return
    const el = panel.current?.querySelector<HTMLElement>('[data-autofocus]')
    el?.focus()
  }, [tourOpen, route, step])

  /** Go to step k of the route and apply its interface state. */
  const go = (r: TourRoute, k: number) => {
    const list = all[r]
    const n = Math.max(0, Math.min(list.length - 1, k))
    setUx({ route: r, step: n, missing: false })
    void list[n].enter().then(ok => { if (useUx.getState().route === r && useUx.getState().step === n) setUx({ missing: !ok }) })
  }

  if (!tourOpen) return <section id="tour" hidden aria-hidden="true" />
  return (
    <section id="tour" ref={panel} className={(collapsed ? 'collapsed ' : '') + (page ? 'onResearch' : 'onLab')} role="region" aria-label={t('tour.title')} data-route={route ?? ''} data-step={cur?.id ?? ''}>
      <div className="tourHead">
        <b><UxIcon name="tour" />{t('tour.title')}</b>
        {cur && <span className="stepNo" id="tourStepNo">{t('tour.step', { k: step + 1, n: steps.length })}<span aria-hidden="true"> · </span>{cur.time}</span>}
        <span className="tourTools">
          <button type="button" id="tourCollapse" aria-expanded={!collapsed} aria-label={t(collapsed ? 'tour.expand' : 'tour.collapse')} title={t(collapsed ? 'tour.expand' : 'tour.collapse')} onClick={() => setUx({ collapsed: !collapsed })}><UxIcon name={collapsed ? 'plus' : 'minus'} /></button>
          <button type="button" id="tourClose" aria-label={t('tour.close')} title={t('tour.close')} onClick={closeTour}><UxIcon name="close" /></button>
        </span>
      </div>
      {!collapsed && !route && (
        <div className="tourPick">
          <b>{t('tour.pickT')}</b>
          <p>{t('tour.pick')}</p>
          <div className="routes">
            <button type="button" id="tourShort" data-autofocus disabled={!ready} onClick={() => go('short', 0)}><b>{t('tour.short')}</b><small>{t('tour.shortHint')}</small></button>
            <button type="button" id="tourFull" disabled={!ready} onClick={() => go('full', 0)}><b>{t('tour.full')}</b><small>{t('tour.fullHint')}</small></button>
          </div>
        </div>
      )}
      {!collapsed && cur && (
        <div className="tourStep">
          <h3 id="tourTitle">{cur.title}</h3>
          <p className="say"><small>{t('tour.say')}</small>{cur.say}</p>
          <p className="show"><small>{t('tour.do')}</small>{cur.show}</p>
          {cur.acts.length > 0 && (
            <div className="tourActs">
              {cur.acts.map(a => <button key={a.id} type="button" data-act={a.id} onClick={a.run}>{a.label}</button>)}
            </div>
          )}
          {missing && <p className="missing" id="tourMissing" role="status">{t('tour.missing')}</p>}
        </div>
      )}
      {cur && (
        <div className="tourNav">
          <button type="button" id="tourPrev" disabled={step === 0} onClick={() => route && go(route, step - 1)}><UxIcon name="left" />{t('tour.prev')}</button>
          <span className="dots" aria-hidden="true">{steps.map((s, k) => <i key={s.id} className={k === step ? 'on' : k < step ? 'past' : ''} />)}</span>
          {step < steps.length - 1
            ? <button type="button" id="tourNext" data-autofocus onClick={() => route && go(route, step + 1)}>{t('tour.next')}<UxIcon name="right" /></button>
            : <button type="button" id="tourFree" data-autofocus onClick={closeTour}>{t('tour.free')}<UxIcon name="right" /></button>}
        </div>
      )}
    </section>
  )
}
