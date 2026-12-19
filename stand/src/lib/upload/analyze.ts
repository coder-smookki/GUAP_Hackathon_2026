/**
 * One complete analysis of an uploaded file, as run inside the worker: detect the format by its
 * first bytes, read and validate the whole record, compute the reference curves, scale them,
 * synthesise the three audio layers and pack everything into transferable buffers.
 */
import { parseCsv } from './csv'
import { argmax, bandsOnGrid, envelope, makeParams, synthAudio } from './dsp'
import { parseNpz, type Inflate } from './npz'
import { ART_CHANNELS, FPS, MAX_BYTES, SR, fail, type Recording, type UploadResult } from './spec'
import { wavFile } from './wav'

/** True when the bytes start a ZIP local file header. */
export function isZip(b: Uint8Array): boolean {
  return b.length >= 4 && b[0] === 0x50 && b[1] === 0x4b && b[2] === 3 && b[3] === 4
}

/** Read and validate a file given as bytes. */
export async function readRecording(b: Uint8Array, inflate?: Inflate): Promise<Recording> {
  if (b.length > MAX_BYTES) fail('tooBig', { params: { size: b.length, limit: MAX_BYTES } })
  if (!b.length) fail('empty')
  if (isZip(b)) return parseNpz(b, inflate)
  if (b[0] === 0x93 || b[0] === 0x80 || (b[0] === 0x1f && b[1] === 0x8b)) fail('format')
  return parseCsv(b)
}

/** Nice upper bound of the display half-height of a trace row, uV. */
function traceScale(x: Float64Array[], means: number[]): number {
  const dev: number[] = []
  x.forEach((v, c) => { for (let i = 0; i < v.length; i += 3) dev.push(Math.abs(v[i] - means[c])) })
  dev.sort((p, q) => p - q)
  const p99 = dev[Math.floor(0.99 * (dev.length - 1))] || 1
  const steps = [5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 120, 150, 200, 250, 300, 400, 500, 600, 800, 1000]
  return steps.find(s => s >= p99 * 1.6) ?? 1000
}

/** Curves, peaks and audio of a validated record; timings in ms are filled by the caller. */
export function computeResult(rec: Recording): Omit<UploadResult, 'timings'> & { bandsMs: number; audioMs: number } {
  const t0 = performance.now()
  const bands = bandsOnGrid(rec.x)
  const params = makeParams(bands.alpha, bands.beta)
  const t1 = performance.now()
  const audio = synthAudio(params.chord, params.brightness)
  if (audio.mix.length !== Math.round(bands.alpha.length * SR / FPS)) fail('internal', { params: { reason: 'audio length' } })
  const t2 = performance.now()
  const means = rec.x.map(v => { let s = 0; for (let i = 0; i < v.length; i++) s += v[i]; return s / v.length })
  const raw = rec.x.map((v, c) => { const out = new Float32Array(v.length); for (let i = 0; i < v.length; i++) out[i] = v[i] - means[c]; return out })
  const ia = argmax(bands.alpha), ib = argmax(bands.beta)
  return {
    format: rec.format, channels: [...ART_CHANNELS], raw,
    alpha: bands.alpha, beta: bands.beta, ...params,
    envelopes: { mix: envelope(audio.mix), a: envelope(audio.a), b: envelope(audio.b) },
    wav: { mix: wavFile(audio.mix), a: wavFile(audio.a), b: wavFile(audio.b) },
    peaks: { alpha: { t: ia / FPS, value: bands.alpha[ia] }, beta: { t: ib / FPS, value: bands.beta[ib] } },
    scale: traceScale(rec.x, means), warnings: rec.warnings, audioPeak: audio.peak,
    bandsMs: t1 - t0, audioMs: t2 - t1,
  }
}

/** Buffers of a result that can be transferred to the page without copying. */
export function transferables(r: UploadResult): ArrayBuffer[] {
  return [
    ...r.raw.map(a => a.buffer as ArrayBuffer), r.alpha.buffer as ArrayBuffer, r.beta.buffer as ArrayBuffer, r.width.buffer as ArrayBuffer,
    r.contrast.buffer as ArrayBuffer, r.chord.buffer as ArrayBuffer, r.brightness.buffer as ArrayBuffer,
    r.envelopes.mix.buffer as ArrayBuffer, r.envelopes.a.buffer as ArrayBuffer, r.envelopes.b.buffer as ArrayBuffer,
    r.wav.mix, r.wav.a, r.wav.b,
  ]
}
