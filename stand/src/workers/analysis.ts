/**
 * Web Worker of "Мой файл". Receives one file at a time, reads it, validates it, computes the
 * reference curves and the three audio layers, and returns them as transferable buffers.
 * It has no network code and keeps nothing between jobs; the page terminates it to cancel.
 */
import { computeResult, readRecording, transferables } from '@/lib/upload/analyze'
import { UploadFailure, type UploadResult, type WorkerRequest, type WorkerResponse } from '@/lib/upload/spec'

/** Minimal view of the dedicated worker scope used here. */
interface Scope { onmessage: ((e: MessageEvent<WorkerRequest>) => void) | null; postMessage(msg: WorkerResponse, transfer?: Transferable[]): void }

const scope = self as unknown as Scope

/** Post one message to the page. */
function post(msg: WorkerResponse, transfer: Transferable[] = []) {
  scope.postMessage(msg, transfer)
}

/** Run one analysis job and report its stages, the result or the first problem. */
async function analyze(id: number, file: Blob) {
  const start = performance.now()
  try {
    post({ type: 'stage', id, stage: 'checking' })
    const bytes = new Uint8Array(await file.arrayBuffer())
    const read = performance.now()
    const rec = await readRecording(bytes)
    const parsed = performance.now()
    post({ type: 'stage', id, stage: 'computing' })
    const r = computeResult(rec)
    const { bandsMs, audioMs, ...rest } = r
    const result: UploadResult = { ...rest, timings: { read: read - start, parse: parsed - read, bands: bandsMs, audio: audioMs, total: performance.now() - start } }
    post({ type: 'result', id, result }, transferables(result))
  } catch (e) {
    const issue = e instanceof UploadFailure ? e.issue : { code: 'internal' as const, params: { reason: e instanceof Error ? e.name : 'error' } }
    post({ type: 'error', id, issue })
  }
}

scope.onmessage = (e) => {
  const msg = e.data
  if (msg.type === 'ping') post({ type: 'pong', id: msg.id })
  else if (msg.type === 'analyze') void analyze(msg.id, msg.file)
}
