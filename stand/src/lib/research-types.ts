/**
 * Shapes of the analytics data.
 *
 * The competition layer (`Evidence`, `Case`) mirrors evidence.json and cases.json written by
 * scripts/prepare-data.mjs from the packed original stand; it is the version that was handed in.
 * The experiment layer (`*Export`) is the normalised form of the post-final exports in
 * R/stand/*.json; research-parse.ts reads them tolerantly into these shapes.
 */

/** Confusion matrix and summary scores of one model on one split. */
export interface Split { matrix: number[][]; f1: number; accuracy: number; perClass: Record<string, number>; n: number }
/** One state classifier of the competition comparison. */
export interface StateModel { id: string; name: string; selected: boolean; loso: Split; validation: Split }
/** One validation window with the prediction of the selected competition model. */
export interface EvWindow { id: string; truth: string; predicted: string; artifact: boolean }
/** Errors of one forecast method on one split, overall and per horizon. */
export interface ForecastSplit { mae: number; rmse: number; mae5: number; rmse5: number; mae10: number; rmse10: number }
/** One forecast method of the competition comparison. */
export interface ForecastMethod { id: string; name: string; selected: boolean; loso: ForecastSplit; validation: ForecastSplit }
/** One validation query: ten visible indices, two targets and every method's predictions. */
export interface ForecastQuery { id: string; history: number[]; actual: number[]; predictions: Record<string, number[]> }
/** One archive ranking of the competition comparison. */
export interface ArchiveMethod { id: string; name: string; selected: boolean; top1: number; p10: number; perQuery: number[]; galleryAccuracy: number; queryAccuracy: number }
/** One synthesis generator averaged over the pilot seeds. */
export interface SynthMethod { id: string; name: string; selected: boolean; jsd: number; acc: number; delta: number; deltaStd: number; nn: number; copies: number }
/** Competition evidence (evidence.json). */
export interface Evidence {
  states: { classes: string[]; models: StateModel[]; windows: EvWindow[]; flaggedTrain: number; flaggedValidation: number }
  forecast: { methods: ForecastMethod[]; queries: ForecastQuery[] }
  archive: { queries: string[]; methods: ArchiveMethod[] }
  synthesis: { methods: SynthMethod[]; seeds: number[] }
}
/** One validation window trace (channel E75) with ten-channel mean alpha and beta powers. */
export interface Case { channel: string; trace: number[]; alpha: number; beta: number }
/** Competition layer as loaded by the analytics pages. */
export interface Competition { evidence: Evidence; cases: Record<string, Case> }

/** Names of the post-final experiment exports. */
export type ExportName = 'archive' | 'states' | 'forecast' | 'synth' | 'm1'

/** Common provenance fields of an experiment export. */
export interface Provenance { criterion: string; created: string; code: string; nPeople: number | null }
