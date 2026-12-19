/** Shapes of the stand data written by scripts/prepare-data.mjs from the original stand files. */
export interface Segment { start: number; end: number; label: string }

/** Kind of a playback source: the open validation record, the synthetic EEG or the visitor's own file. */
export type SourceKind = 'real' | 'synthetic' | 'upload'

/** Source kinds by their numeric index (window.source of the original checks: 0 real, 1 synthetic, 2 upload). */
export const SOURCE_KINDS: readonly SourceKind[] = ['real', 'synthetic', 'upload']

/**
 * One playable record. kind is optional in the shipped JSON: index 0 is the real record and index 1
 * the synthetic one; an uploaded record always carries kind 'upload'. events are control events of
 * the source (the real record has the jury tones at 4, 15 and 26 s); an upload has none.
 */
export interface Signal {
  id: string; label: string; fs: number; channels: string[]; raw: number[][]
  alpha: number[]; beta: number[]; theta: number[]; width: number[]; contrast: number[]; brightness: number[]; chord: number[]
  segments: Segment[]; duration: number; audio: string
  kind?: SourceKind; events?: number[]; scale?: number
  low?: number; high?: number
}

/** Data the scene needs before its first frame: the records and the envelopes of their audio tracks. */
export interface SceneData { signals: Signal[]; envelopes: Record<string, number[]> }
export interface Split { matrix: number[][]; f1: number; accuracy: number; perClass: Record<string, number>; n: number }
export interface StateModel { id: string; name: string; selected: boolean; loso: Split; validation: Split }
export interface Window { id: string; truth: string; predicted: string; artifact: boolean }
export interface ForecastSplit { mae: number; rmse: number; mae5: number; rmse5: number; mae10: number; rmse10: number }
export interface ForecastMethod { id: string; name: string; selected: boolean; loso: ForecastSplit; validation: ForecastSplit }
export interface ForecastQuery { id: string; history: number[]; actual: number[]; predictions: Record<string, number[]> }
export interface ArchiveMethod { id: string; name: string; selected: boolean; top1: number; p10: number; perQuery: number[]; galleryAccuracy: number; queryAccuracy: number }
export interface SynthMethod { id: string; name: string; selected: boolean; jsd: number; acc: number; delta: number; deltaStd: number; nn: number; copies: number }
export interface Evidence {
  states: { classes: string[]; models: StateModel[]; windows: Window[]; flaggedTrain: number; flaggedValidation: number }
  forecast: { methods: ForecastMethod[]; queries: ForecastQuery[] }
  archive: { queries: string[]; methods: ArchiveMethod[] }
  synthesis: { methods: SynthMethod[]; seeds: number[] }
}
export interface Case { channel: string; trace: number[]; alpha: number; beta: number }
export interface StandData { signals: Signal[]; evidence: Evidence; cases: Record<string, Case>; envelopes: Record<string, number[]> }
