'use client'
/**
 * The "Мой файл" session on the page: starts the worker job for a chosen file, shows its stages,
 * installs a finished result as the upload source of the engine and announces a summary.
 *
 * Privacy: the file stays in memory only (for "Retry") until another file, a cancel or a reload.
 * Nothing from it is logged, put in the URL, written to storage or sent over the network. The only
 * outward signal is the window event 'priliv:session' with {durationS, peaks, version, channels},
 * which the opt-in history may store. Timings (no data) are kept in window.__uploadPerf for checks,
 * and window.UPLOAD exposes the same functions as the panel for the browser checks.
 */
import { engine } from '@/lib/engine'
import { translate, usePrefs } from '@/lib/i18n'
import { dict } from '@/lib/i18n/lab'
import { UPLOAD_IDLE, setStand, useStand } from '@/lib/store'
import type { Signal } from '@/lib/types'
import { analyze, cancel as cancelJob, warm } from './client'
import { ANALYSIS_VERSION, SECONDS, type UploadResult } from './spec'

/** Timing marks of one analysis, ms from the file choice; no data. */
export interface UploadPerf { cold: boolean; result: number; chart: number; audio: number; worker: UploadResult['timings'] }

declare global {
  interface Window { __uploadPerf?: UploadPerf[] }
}

let lastFile: Blob | null = null
let current: { blobs: Blob[]; result: UploadResult; signal: Signal } | null = null
let jobs = 0

/** Translate in the current language. */
const tr = (key: string) => translate(dict, usePrefs.getState().lang, key)

/** Patch the upload state of the store. */
function patch(p: Partial<typeof UPLOAD_IDLE>) {
  setStand({ upload: { ...useStand.getState().upload, ...p } })
}

/** Plain arrays of a typed array (the scene code indexes plain arrays). */
const plain = (a: ArrayLike<number>) => Array.from(a)

/** Turn a worker result into a record of the scene. */
function toSignal(r: UploadResult): Signal {
  return {
    id: 'upload-' + jobs, label: tr('src.uploadLong'), kind: 'upload', fs: 125, channels: r.channels, raw: r.raw.map(plain),
    alpha: plain(r.alpha), beta: plain(r.beta), theta: [], width: plain(r.width), contrast: plain(r.contrast),
    brightness: plain(r.brightness), chord: plain(r.chord), segments: [], events: [], scale: r.scale, duration: SECONDS, audio: 'upload.wav',
  }
}

/** Show a finished result in the scene and announce the session summary. */
function install(r: UploadResult, t0: number, cold: boolean) {
  const tResult = performance.now()
  const blobs = [r.wav.mix, r.wav.a, r.wav.b].map(b => new Blob([b], { type: 'audio/wav' }))
  const signal = toSignal(r)
  const env = { 'upload.wav': plain(r.envelopes.mix), 'upload-a.wav': plain(r.envelopes.a), 'upload-b.wav': plain(r.envelopes.b) }
  current = { blobs, result: r, signal }
  const perf: UploadPerf = { cold, result: tResult - t0, chart: 0, audio: 0, worker: r.timings }
  ;(window.__uploadPerf ??= []).push(perf)
  engine.setUpload(signal, env, blobs, () => {
    perf.audio = performance.now() - t0
    patch({ audioReady: true })
  })
  patch({ phase: 'ready', issue: null, warnings: r.warnings, format: r.format, peaks: r.peaks, ms: Math.round(r.timings.total), available: true, audioReady: false })
  requestAnimationFrame(() => { perf.chart = performance.now() - t0 })
  window.dispatchEvent(new CustomEvent('priliv:session', { detail: { durationS: SECONDS, peaks: r.peaks, version: ANALYSIS_VERSION, channels: r.channels.length } }))
}

/** Analyse a chosen or dropped file; the previous sound stops at once. */
export function openFile(file: Blob) {
  const t0 = performance.now(), cold = jobs === 0
  jobs++
  lastFile = file
  engine.hush()
  setStand({ uploadOpen: true })
  patch({ phase: 'checking', issue: null, warnings: [] })
  analyze(file, {
    stage: st => patch({ phase: st }),
    done: r => install(r, t0, cold),
    error: issue => patch({ phase: 'error', issue }),
  })
}

/** Run the last file again. */
export function retry() {
  if (lastFile) openFile(lastFile)
}

/** Cancel a running analysis; the scene keeps what it showed before. */
export function cancel() {
  cancelJob()
  engine.hush()
  patch({ phase: 'cancelled' })
}

/** Prepare the worker in advance (called when the panel opens or the page is idle). */
export function prepare() {
  warm()
}

/** Forget the uploaded record and its file. */
export function forget() {
  cancelJob()
  engine.clearUpload()
  lastFile = null
  current = null
  setStand({ upload: UPLOAD_IDLE })
}

/** Data of the current uploaded record for export, or null. */
export function currentUpload() {
  return current
}

/** Hooks for the Playwright checks (Stand/Source/check_upload.cjs), like the globals of the engine; in memory only. */
if (typeof window !== 'undefined') {
  Object.defineProperty(window, 'UPLOAD', {
    configurable: true,
    value: { open: openFile, cancel, retry, forget, get current() { return current && { result: current.result, blobs: current.blobs } }, get state() { return useStand.getState().upload } },
  })
}
