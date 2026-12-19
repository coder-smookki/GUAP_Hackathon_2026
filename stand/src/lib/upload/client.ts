'use client'
/**
 * Page side of the analysis worker: one worker at a time, one job at a time.
 * The site loads the static worker file WORKER_URL (allowed by CSP worker-src 'self'); the
 * offline single file defines window.__PRILIV_WORKER_SRC__ and the worker is created from a Blob
 * URL of that text. A new file or a cancel terminates a busy worker, so its late result can never
 * arrive; replies of older jobs are ignored by id in any case.
 */
import type { UploadIssue, UploadResult, WorkerResponse } from './spec'
import { WORKER_URL } from './worker-manifest'

declare global {
  interface Window { __PRILIV_WORKER_SRC__?: string }
}

/** Callbacks of one analysis job. */
export interface JobHandlers {
  stage: (stage: 'checking' | 'computing') => void
  done: (result: UploadResult) => void
  error: (issue: UploadIssue) => void
}

let worker: Worker | null = null
let blobUrl = ''
let busy = false
let job = 0

/** Create the worker from the static file or, offline, from the inlined source text. */
function spawn(): Worker {
  const src = typeof window !== 'undefined' ? window.__PRILIV_WORKER_SRC__ : undefined
  if (typeof src === 'string') {
    blobUrl = URL.createObjectURL(new Blob([src], { type: 'text/javascript' }))
    return new Worker(blobUrl)
  }
  return new Worker(WORKER_URL)
}

/** Terminate the worker and free its Blob URL. */
function kill() {
  worker?.terminate()
  worker = null
  if (blobUrl) URL.revokeObjectURL(blobUrl)
  blobUrl = ''
  busy = false
}

/** Start the worker ahead of the first file so that the first analysis does not wait for it. */
export function warm() {
  if (worker) return
  try {
    worker = spawn()
    worker.postMessage({ type: 'ping', id: 0 })
  } catch {
    worker = null
  }
}

/** Analyse one file; a running job is cancelled first. Returns the job id. */
export function analyze(file: Blob, on: JobHandlers): number {
  if (busy) kill()
  const id = ++job
  try {
    if (!worker) worker = spawn()
  } catch {
    kill()
    on.error({ code: 'internal', params: { reason: 'worker' } })
    return id
  }
  busy = true
  worker.onmessage = (e: MessageEvent<WorkerResponse>) => {
    const m = e.data
    if (m.id !== job || id !== job) return
    if (m.type === 'stage') on.stage(m.stage)
    else if (m.type === 'result') { busy = false; on.done(m.result) }
    else if (m.type === 'error') { busy = false; on.error(m.issue) }
  }
  worker.onerror = (ev) => {
    ev.preventDefault()
    if (id !== job) return
    kill()
    on.error({ code: 'internal', params: { reason: 'worker' } })
  }
  worker.postMessage({ type: 'analyze', id, file })
  return id
}

/** Cancel the current job: its worker is terminated and any later reply is ignored. */
export function cancel() {
  job++
  if (busy) kill()
}

/** True while a job runs. */
export const isBusy = () => busy
