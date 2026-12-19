'use client'
import { Suspense, lazy, useEffect } from 'react'
import { useShallow } from 'zustand/react/shallow'
import { DATA_URLS } from '@/generated/manifest'
import { engine } from '@/lib/engine'
import { translate, usePrefs } from '@/lib/i18n'
import { dict } from '@/lib/i18n/lab'
import { setStand, useStand } from '@/lib/store'
import type { SceneData, Signal } from '@/lib/types'
import Dialogs from './Dialogs'
import Header from './Header'
import Lab from './Lab'

/** Analytics pages: a separate chunk, so the first frame of the scene does not wait for their code. */
const loadResearchCode = () => import('./Research')
const Research = lazy(loadResearchCode)

/** Fetch one hashed JSON file. */
const get = (url: string, low = false) => fetch(url, low ? ({ priority: 'low' } as RequestInit) : undefined)
  .then(r => { if (!r.ok) throw new Error(String(r.status)); return r.json() })

/** URL of a data file when the manifest lists it (per-source files are optional). */
const urlOf = (key: string) => (DATA_URLS as Record<string, string>)[key] as string | undefined

/**
 * Load what the first frame needs: the active (real) record and the audio envelopes. When
 * prepare-data.mjs writes per-source files (signalReal, signalSynthetic) only the real record is
 * awaited and the synthetic one is fetched later by rest(); otherwise the combined file is used.
 */
async function loadScene(): Promise<{ scene: SceneData; rest: () => Promise<Signal | null> }> {
  const real = urlOf('signalReal'), synth = urlOf('signalSynthetic')
  const envelopes = get(DATA_URLS.envelopes)
  if (real && synth) {
    const [r, e] = await Promise.all([get(real) as Promise<Signal>, envelopes])
    return { scene: { signals: [r], envelopes: e }, rest: () => get(synth, true) as Promise<Signal> }
  }
  const [signals, e] = await Promise.all([get(DATA_URLS.signals) as Promise<Signal[]>, envelopes])
  return { scene: { signals, envelopes: e }, rest: () => Promise.resolve(null) }
}

/** Run once the first audio track can play (or after 3 s), so background loads do not compete with it. */
function afterFirstAudio(run: () => void) {
  let done = false
  const go = () => { if (!done) { done = true; run() } }
  const au = document.getElementById('audio') as HTMLAudioElement | null
  au?.addEventListener('canplay', go, { once: true })
  setTimeout(go, 3000)
}

/** Load the analytics code and data after the scene; a failure here never blocks the installation. */
function loadResearch(scene: SceneData) {
  const w = window as Window & { requestIdleCallback?: (cb: () => void, o?: { timeout: number }) => number }
  const code = () => { loadResearchCode().catch(() => undefined) }
  if (w.requestIdleCallback) w.requestIdleCallback(code, { timeout: 3000 }); else setTimeout(code, 1500)
  Promise.all([get(DATA_URLS.evidence, true), get(DATA_URLS.cases, true)])
    .then(([evidence, cases]) => setStand({ data: { signals: scene.signals, envelopes: scene.envelopes, evidence, cases }, research: 'ready' }))
    .catch(() => setStand({ research: 'error' }))
}

/** Root of the stand: loads the scene data first, attaches the playback engine, then the rest. */
export default function Stand() {
  const { scene, page, message } = useStand(useShallow(st => ({ scene: st.scene, page: st.page, message: st.message })))
  useEffect(() => {
    loadScene().then(({ scene: sc, rest }) => {
      setStand({ scene: sc })
      afterFirstAudio(() => {
        rest().then(r => { if (r && !sc.signals[1]) { sc.signals[1] = r; setStand({ scene: { ...sc } }) } }).catch(() => undefined)
        loadResearch(sc)
      })
    }).catch(() => setStand({ message: translate(dict, usePrefs.getState().lang, 'msg.data') }))
  }, [])
  useEffect(() => { if (scene) engine.init(scene) }, [scene])
  return (
    <>
      <Header />
      <Lab />
      <main id="research" hidden={page === 0}>{page !== 0 && <Suspense fallback={null}><Research /></Suspense>}</main>
      <Dialogs />
      <audio id="audio" preload="auto" />
      <div id="alert" role="status" hidden={!message}>{message}</div>
    </>
  )
}
