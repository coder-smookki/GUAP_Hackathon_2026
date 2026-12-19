/**
 * Contract of the "Мой файл" source: input format v1, method constants of the m1 reference
 * (neuroart/m1_av.py band_reference, make_params, synth_audio) and the messages exchanged
 * with the analysis worker. Pure data, no DOM, shared by the worker and the page.
 */

/** Sampling rate of the input, Hz. */
export const FS = 125
/** Record length, s, and the derived sample and frame counts. */
export const SECONDS = 30
export const SAMPLES = FS * SECONDS
export const FPS = 25
export const FRAMES = SECONDS * FPS
/** Hann window length and step in samples; window centre offset used for the time of a window. */
export const WIN = 250
export const STEP = 5
export const CENTRE = 125
/** DFT bins of the bands: f = k * FS / WIN = k * 0.5 Hz; alpha 8 <= f < 13, beta 13 <= f <= 30. */
export const ALPHA_BINS: readonly [number, number] = [16, 26]
export const BETA_BINS: readonly [number, number] = [26, 61]
/** Audio rate and the parameter ranges of make_params. */
export const SR = 24000
export const W_RANGE: readonly [number, number] = [24, 148]
export const C_RANGE: readonly [number, number] = [80, 255]
export const CHORD_RANGE: readonly [number, number] = [0.10, 0.50]
export const BRIGHT_RANGE: readonly [number, number] = [0.02, 0.18]
export const CHORD_HZ: readonly number[] = [110, 165, 220]
export const HARMONIC_HZ = 880
/** m1_av.CHORD_PEAK: peak of the raw 110/165/220 Hz sum on the reference grid (repr of the Python float). */
export const CHORD_PEAK = 2.750824755476807
/** Samples in one common period of all four carriers: 0.2 s holds 22, 33, 44 and 176 whole cycles. */
export const CARRIER_PERIOD = 4800
/** Audio headroom of synth_audio. */
export const HEADROOM = 0.95
/** Channel scheme of the art module, in the canonical order of the stand. */
export const ART_CHANNELS: readonly string[] = ['Fz', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 'Oz']
/** Largest accepted file. */
export const MAX_BYTES = 2 * 1024 * 1024
/** Tolerance of one time step: 1 % of 8 ms. */
export const STEP_TOLERANCE = 0.01
/** Tolerance of the whole time axis: half a sample. */
export const DRIFT_TOLERANCE_S = 0.5 / FS
/** Peak-to-peak below which a channel is flat, uV. */
export const FLAT_UV = 0.1
/** 99th percentile of |x - mean| below which values cannot be microvolts. */
export const UNITS_MIN_UV = 0.5
/** Deviation from the channel mean that is impossible for scalp EEG in uV. */
export const RANGE_MAX_UV = 1000
/** Deviation from the channel mean counted as an artefact (warning only). */
export const ARTEFACT_UV = 150
/** Version of the analysis written into the optional session summary. */
export const ANALYSIS_VERSION = 'upload-1/m1-ref (Hann 250, step 5, 125 Hz, alpha [8,13), beta [13,30], 25 fps, 24 kHz)'

/** Input formats. */
export type UploadFormat = 'csv' | 'npz'

/** Problems that stop the analysis; each has a message and a fix in the lab dictionary. */
export type IssueCode =
  | 'tooBig' | 'empty' | 'format' | 'encoding' | 'separator' | 'decimalComma' | 'missingTime' | 'missingChannel'
  | 'unknownColumn' | 'duplicate' | 'columns' | 'value' | 'nonFinite' | 'rowsFew' | 'rowsMany' | 'timeOrder'
  | 'timeStep' | 'gap' | 'drift' | 'flat' | 'units' | 'range' | 'flatPower' | 'zip' | 'zipMember' | 'zipSize'
  | 'zipNested' | 'zipMethod' | 'zipCrc' | 'npy' | 'pickle' | 'dtype' | 'endian' | 'shape' | 'fs' | 'npzUnits'
  | 'npzChannels' | 'inflate' | 'internal'

/** Conditions that do not stop the analysis. */
export type WarningCode = 'artefact' | 'offset'

/** One problem: row is the line number in the file (header = 1), column the column name and 1-based index. */
export interface UploadIssue {
  code: IssueCode
  row?: number
  column?: string
  columnIndex?: number
  params?: Record<string, string | number>
}

/** One warning shown next to the result. */
export interface UploadWarning { code: WarningCode; params?: Record<string, string | number> }

/** Error carrying an issue across the worker boundary. */
export class UploadFailure extends Error {
  issue: UploadIssue
  /** Wrap an issue. */
  constructor(issue: UploadIssue) {
    super(issue.code)
    this.issue = issue
  }
}

/** Shortcut that throws an issue. */
export function fail(code: IssueCode, rest: Omit<UploadIssue, 'code'> = {}): never {
  throw new UploadFailure({ code, ...rest })
}

/** A validated record: ten channels in canonical order, uV, 125 Hz, 3750 samples each. */
export interface Recording { format: UploadFormat; x: Float64Array[]; t0: number; warnings: UploadWarning[] }

/** Timings of one analysis inside the worker, ms. */
export interface WorkerTimings { read: number; parse: number; bands: number; audio: number; total: number }

/** Everything the page needs to show an uploaded record in the scene. */
export interface UploadResult {
  format: UploadFormat
  channels: string[]
  raw: Float32Array[]
  alpha: Float64Array
  beta: Float64Array
  width: Float64Array
  contrast: Float64Array
  chord: Float64Array
  brightness: Float64Array
  envelopes: { mix: Float32Array; a: Float32Array; b: Float32Array }
  wav: { mix: ArrayBuffer; a: ArrayBuffer; b: ArrayBuffer }
  peaks: { alpha: { t: number; value: number }; beta: { t: number; value: number } }
  scale: number
  warnings: UploadWarning[]
  audioPeak: number
  timings: WorkerTimings
}

/** Page to worker. */
export type WorkerRequest = { type: 'analyze'; id: number; file: Blob } | { type: 'ping'; id: number }

/** Worker to page. */
export type WorkerResponse =
  | { type: 'stage'; id: number; stage: 'checking' | 'computing' }
  | { type: 'error'; id: number; issue: UploadIssue }
  | { type: 'result'; id: number; result: UploadResult }
  | { type: 'pong'; id: number }
