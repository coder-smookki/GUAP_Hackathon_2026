'use client'
/**
 * UI state of the stand (Zustand). Playback time is not stored here: the engine reads
 * audio.currentTime in its own animation loop and draws directly, so React re-renders
 * only when a control, page or dialog changes.
 */
import { create } from 'zustand'
import type { SceneData, SourceKind, StandData } from './types'
import type { UploadIssue, UploadWarning } from './upload/spec'

export type DialogKind = 'about' | 'channels' | null

/** Stage of the "Мой файл" analysis. */
export type UploadPhase = 'idle' | 'checking' | 'computing' | 'ready' | 'error' | 'cancelled'

/** State of the "Мой файл" source shown by the upload panel; no file name or content is kept here. */
export interface UploadState {
  phase: UploadPhase
  issue: UploadIssue | null
  warnings: UploadWarning[]
  format: 'csv' | 'npz' | null
  peaks: { alpha: { t: number; value: number }; beta: { t: number; value: number } } | null
  ms: number
  available: boolean
  audioReady: boolean
}

export const UPLOAD_IDLE: UploadState = { phase: 'idle', issue: null, warnings: [], format: null, peaks: null, ms: 0, available: false, audioReady: false }

export interface StandState {
  /** Full data (records, evidence, cases, envelopes) once everything has loaded; used by the analytics pages. */
  data: StandData | null
  /** Records and envelopes, available before the analytics data; the scene starts from this. */
  scene: SceneData | null
  /** Index of the active source: 0 real, 1 synthetic, 2 upload (kept numeric for the original checks). */
  source: number
  sourceKind: SourceKind
  /** Label and half-height in uV of one EEG trace row of the active source. */
  sourceLabel: string
  traceScale: number
  upload: UploadState
  uploadOpen: boolean
  /** Analytics data state: the scene never waits for it. */
  research: 'loading' | 'ready' | 'error'
  mode: number
  solo: number
  page: number
  wide: boolean
  playing: boolean
  muted: boolean
  dialog: DialogKind
  message: string
  topic: number
  algo: number
  protocol: number
  forecastChoice: number
  horizon: number
  whichCase: number
  whichQuery: number
  actual: number
  guess: number
  caseIndex: number
  gen: number
}

export const useStand = create<StandState>()(() => ({
  data: null, scene: null, source: 0, sourceKind: 'real', sourceLabel: '', traceScale: 56, upload: UPLOAD_IDLE, uploadOpen: false,
  research: 'loading', mode: 0, solo: 0, page: 0, wide: false, playing: false, muted: false,
  dialog: null, message: '',
  topic: 0, algo: 2, protocol: 0, forecastChoice: 1, horizon: 0, whichCase: 1, whichQuery: 1,
  actual: 0, guess: 1, caseIndex: 0, gen: 0,
}))

export const setStand = (patch: Partial<StandState>) => useStand.setState(patch)
