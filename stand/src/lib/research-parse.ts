/**
 * Tolerant readers of the post-final experiment exports (R/stand/*.json).
 *
 * The exports are written by separate Python workers, so each reader accepts the documented
 * field names plus close variants (snake_case, camelCase, short names) and drops anything that
 * is not a finite number or a plain string. A reader never invents a value: a missing field
 * stays empty and the section shows that the data was not collected.
 */
import type { Provenance } from './research-types'

/** Loose JSON object. */
export type Obj = Record<string, unknown>

/** Value as a plain object, or an empty one. */
export const obj = (v: unknown): Obj => (v && typeof v === 'object' && !Array.isArray(v) ? v as Obj : {})
/** Value as an array, or an empty one. */
export const arr = (v: unknown): unknown[] => (Array.isArray(v) ? v : [])
/** Finite number or NaN. */
export const num = (v: unknown): number => (typeof v === 'number' && Number.isFinite(v) ? v : typeof v === 'string' && v.trim() !== '' && Number.isFinite(+v) ? +v : NaN)
/** Finite number or null. */
export const numOrNull = (v: unknown): number | null => { const n = num(v); return Number.isFinite(n) ? n : null }
/** String value or the fallback. */
export const str = (v: unknown, fallback = ''): string => (typeof v === 'string' ? v : typeof v === 'number' ? String(v) : fallback)
/** Boolean value or null. */
export const bool = (v: unknown): boolean | null => (typeof v === 'boolean' ? v : v === 1 || v === 0 ? v === 1 : null)
/** Array of finite numbers (non-finite entries become NaN, so positions are kept). */
export const nums = (v: unknown): number[] => arr(v).map(num)
/** Square or rectangular numeric matrix. */
export const matrix = (v: unknown): number[][] => arr(v).map(nums).filter(r => r.length)

/** First present field among the given names. */
export function field(o: Obj, ...names: string[]): unknown {
  for (const n of names) if (o[n] !== undefined && o[n] !== null) return o[n]
  return undefined
}

/** Provenance fields shared by all exports. */
export function provenance(o: Obj): Provenance {
  const code = obj(field(o, 'code', 'code_version', 'version', 'environment'))
  const codeStr = typeof field(o, 'code', 'code_version') === 'string' ? str(field(o, 'code', 'code_version'))
    : [str(field(code, 'git_head', 'head', 'commit')).slice(0, 10), field(code, 'dirty', 'git_dirty') === true ? 'dirty' : ''].filter(Boolean).join(' ')
  const crit = field(o, 'criterion', 'acceptance', 'acceptance_criterion')
  return {
    criterion: typeof crit === 'string' ? crit : crit ? JSON.stringify(crit) : '',
    created: str(field(o, 'created', 'created_at', 'timestamp', 'date')),
    code: codeStr,
    nPeople: numOrNull(field(o, 'n_people', 'nPeople', 'people')),
  }
}

/** Map an object or an array of {id, ...} records into [id, record] pairs. */
export function entries(v: unknown, idNames: string[] = ['id', 'name', 'key']): [string, Obj][] {
  if (Array.isArray(v)) return v.map(x => obj(x)).map(x => [str(field(x, ...idNames)), x] as [string, Obj]).filter(([k]) => k)
  return Object.entries(obj(v)).map(([k, x]) => [k, obj(x)] as [string, Obj])
}

/** Precision, recall and F1 of one class. */
export interface ClassScore { cls: string; precision: number; recall: number; f1: number }
/** Scores of one model on one split of the experiment. */
export interface ExpScores { f1: number; accuracy: number; correct: number; n: number; matrix: number[][] | null; perClass: ClassScore[]; perPerson: { person: string; f1: number; acc: number; n: number }[] }
/** Distribution of a model over the triples or quads of held-out people. */
export interface ExpDist { n: number; f1: number[]; acc: number[]; mean: number; accMean: number; median: number; shareGe: number; wins: number; losses: number; ties: number }
/** Changes of a model against the team choice on one split. */
export interface ExpVs { fixed: number; broken: number; fixedIds: string[]; brokenIds: string[]; largest: { truth: string; pred: string; added: number } | null; peopleWorse: string[] }
/** One classifier of the experiment comparison. */
export interface ExpModel {
  id: string; name: string; selected: boolean; experimental: boolean; batchOnly: boolean; desc: string; scoreKind: string
  splits: Partial<Record<'loso' | 'validation', ExpScores>>; dists: Partial<Record<'triples' | 'quads', ExpDist>>
  windows: Record<string, string>; proba: Record<string, number[]>; vs: Partial<Record<'loso' | 'validation', ExpVs>>
}
/** Effect of removing one channel or one feature group. */
export interface Ablation { id: string; name: string; f1: number; delta: number; deltaVal: number; recall: number[] }
/** Normalised states.json. */
export interface StatesExport extends Provenance {
  classes: string[]; classNames: Record<string, string>; models: ExpModel[]; truth: Record<string, string>; subjects: Record<string, string>; order: string[]
  ablation: { model: string; metric: string; desc: string; base: number; baseVal: number; channels: Ablation[]; groups: Ablation[]; note: string } | null
  decision: { def: string; note: string; candidates: { id: string; recommended: boolean | null; checks: Record<string, boolean> }[] } | null
  hypotheses: { id: string; statement: string; supported: boolean | null; label: string; base: number; without: number; n: number; deltaF1: number }[]
  spectra: { freq: number[]; unit: string; classMean: Record<string, number[]>; windows: Record<string, number[]> } | null
  signals: { fs: number; channels: string[]; unit: string; data: Record<string, number[][]> } | null
  thresholds: { f1: number | null; f1Second: number | null; acc: number | null; note: string }
  nested: { model: string; grid: number[]; rule: string; losoF1: number; valF1: number } | null
}

/** Scores of one split in the states.json layout. */
function expScores(v: unknown, classes: string[]): ExpScores | null {
  const o = obj(v)
  const f1 = num(field(o, 'f1', 'f1_macro'))
  if (!Number.isFinite(f1)) return null
  const m = matrix(field(o, 'confusion', 'matrix'))
  return {
    f1, accuracy: num(field(o, 'acc', 'accuracy')), correct: num(o.correct), n: num(o.n), matrix: m.length ? m : null,
    perClass: arr(o.per_class).map(obj).map((c, i) => ({ cls: str(c.class, classes[i] ?? String(i)), precision: num(c.precision), recall: num(c.recall), f1: num(c.f1) })),
    perPerson: arr(o.per_person).map(obj).map(q => ({ person: str(field(q, 'subject', 'person')), f1: num(q.f1), acc: num(q.acc), n: num(q.n) })),
  }
}

/** Distribution over held-out triples or quads. */
function expDist(v: unknown): ExpDist | undefined {
  const d = obj(v)
  if (!Object.keys(d).length) return undefined
  return { n: num(d.n), f1: nums(d.f1).filter(Number.isFinite), acc: nums(d.acc).filter(Number.isFinite), mean: num(d.mean), accMean: num(d.acc_mean), median: num(d.median), shareGe: num(d.share_ge_055), wins: num(d.wins), losses: num(d.losses), ties: num(d.ties) }
}

/** Fixed and broken windows of a model against the team choice. */
function expVs(v: unknown): ExpVs | undefined {
  const d = obj(v)
  if (!Object.keys(d).length) return undefined
  const l = obj(d.largest_new_confusion)
  return {
    fixed: num(d.fixed), broken: num(d.broken), fixedIds: arr(d.fixed_ids).map(x => str(x)), brokenIds: arr(d.broken_ids).map(x => str(x)),
    largest: Object.keys(l).length ? { truth: str(l.truth), pred: str(l.pred), added: num(l.added_windows) } : null, peopleWorse: arr(d.people_worse).map(x => str(x)),
  }
}

/** Ablation rows of channels or feature groups. */
const ablRows = (v: unknown): Ablation[] => arr(v).map(obj).map(r => ({ id: str(field(r, 'id', 'channel')), name: str(field(r, 'name', 'channel')), f1: num(r.f1), delta: num(r.delta), deltaVal: num(r.delta_validation), recall: nums(r.recall) })).filter(r => r.id)

/** Reader of states.json (task 2.1 experiment). */
export function parseStates(raw: unknown): StatesExport {
  const o = obj(raw)
  const cls = arr(field(o, 'classes')).map(x => (typeof x === 'string' ? { id: x, name: x } : { id: str(obj(x).id), name: str(obj(x).name) })).filter(c => c.id)
  const classes = cls.map(c => c.id)
  const wins = arr(field(o, 'windows')).map(obj)
  const order = wins.map(w => str(w.id))
  const truth: Record<string, string> = {}, subjects: Record<string, string> = {}
  for (const w of wins) { truth[str(w.id)] = str(w.truth); subjects[str(w.id)] = str(w.subject) }
  const results = obj(o.results)
  const models: ExpModel[] = entries(field(o, 'models')).map(([id, m]) => {
    const r = obj(results[id])
    const val = obj(r.validation)
    const windows: Record<string, string> = {}, proba: Record<string, number[]> = {}
    const pred = arr(val.pred), sc = arr(field(val, 'proba', 'scores'))
    order.forEach((wid, i) => {
      const k = num(pred[i])
      if (Number.isInteger(k) && classes[k]) windows[wid] = classes[k]
      const pv = nums(sc[i])
      if (pv.length) proba[wid] = pv
    })
    const splits: ExpModel['splits'] = {}
    for (const k of ['loso', 'validation'] as const) { const s2 = expScores(r[k], classes); if (s2) splits[k] = s2 }
    const dists: ExpModel['dists'] = {}
    for (const k of ['triples', 'quads'] as const) { const d = expDist(r[k]); if (d) dists[k] = d }
    const vsr = obj(r.vs_lr_current)
    const vs: ExpModel['vs'] = {}
    for (const k of ['loso', 'validation'] as const) { const d = expVs(vsr[k]); if (d) vs[k] = d }
    return {
      id, name: str(field(m, 'name'), id), selected: m.selected === true, experimental: m.experimental === true, batchOnly: m.batch_only === true,
      desc: str(m.desc), scoreKind: str(field(m, 'score_kind') ?? val.score_kind), splits, dists, windows, proba, vs,
    }
  })
  const ab = obj(o.ablation), dec = obj(o.decision), sp = obj(o.spectra), sg = obj(o.signals), th = obj(o.thresholds), ne = obj(o.nested), crit = obj(o.criterion)
  return {
    ...provenance({ ...o, criterion: str(field(crit, 'rule')) || field(dec, 'criterion'), created: field(o, 'created', 'generated') }),
    classes, classNames: Object.fromEntries(cls.map(c => [c.id, c.name])), models, truth, subjects, order,
    ablation: Object.keys(ab).length ? { model: str(ab.model), metric: str(ab.metric, 'f1'), desc: str(ab.metric_desc), base: num(ab.base_f1), baseVal: num(ab.base_f1_validation), channels: ablRows(ab.channels), groups: ablRows(ab.groups), note: str(ab.note) } : null,
    decision: Object.keys(dec).length ? {
      def: str(dec.default), note: str(dec.note),
      candidates: Object.entries(obj(dec.candidates)).map(([id, c]) => ({ id, recommended: bool(obj(c).recommended), checks: Object.fromEntries(Object.entries(obj(obj(c).checks)).map(([k, v]) => [k, v === true])) })),
    } : null,
    hypotheses: Object.entries(obj(o.hypotheses)).map(([id, h0]) => { const h = obj(h0); return { id, statement: str(h.statement), supported: bool(h.supported), label: str(h.label), base: num(h.rest_correct_base), without: num(h.rest_correct_without_logtotal), n: num(h.rest_n), deltaF1: num(h.delta_f1) } }),
    spectra: Object.keys(sp).length ? {
      freq: nums(sp.freq), unit: str(sp.unit), classMean: Object.fromEntries(Object.entries(obj(sp.train_class_mean)).map(([k, v]) => [k, nums(v)])),
      windows: Object.fromEntries(arr(sp.windows).map((v, i) => [order[i], nums(v)] as [string, number[]]).filter(([k]) => k)),
    } : null,
    signals: Object.keys(sg).length ? {
      fs: num(sg.fs), channels: arr(sg.channels).map(x => str(x)), unit: str(sg.unit),
      data: Object.fromEntries(arr(sg.data).map((v, i) => [order[i], matrix(v)] as [string, number[][]]).filter(([k]) => k)),
    } : null,
    thresholds: { f1: numOrNull(th.f1), f1Second: numOrNull(th.f1_second), acc: numOrNull(th.acc), note: str(th.note) },
    nested: Object.keys(ne).length ? { model: str(ne.model), grid: nums(ne.grid), rule: str(ne.rule_ru), losoF1: num(obj(ne.loso).f1), valF1: num(obj(ne.validation).f1) } : null,
  }
}

/** One method entry of an experiment export. */
export interface ExpMethod { id: string; name: string; selected: boolean; experimental: boolean; desc: string; parts: Record<string, string> }

/** Method list shared by the archive and forecast exports. */
function methods(v: unknown): ExpMethod[] {
  return entries(v).map(([id, m]) => ({
    id, name: str(field(m, 'name', 'label'), id), selected: field(m, 'selected') === true, experimental: field(m, 'experimental') === true,
    desc: str(field(m, 'desc', 'description')),
    parts: Object.fromEntries(Object.entries(obj(field(m, 'parts'))).map(([k, x]) => [k, str(x)])),
  }))
}

/** Archive window of the gallery or a query with its mean spectrum in dB. */
export interface ArchiveWindow { id: string; code: string; eyes: string; role: string; psd: number[] }
/** One ranked neighbour. */
export interface ArchiveNeighbour { rank: number; id: string; code: string; eyes: string; eyesPred: string; score: number; hit: boolean }
/** Result of one query under one version. */
export interface ArchiveRun {
  predCode: string; codeOk: boolean; eyesPred: string; eyesOk: boolean; eyesScore: number; eyesRaw: number; assignment: string
  neighbours: ArchiveNeighbour[]; hits: number
}
/** One validation query with its results by version id. */
export interface ArchiveQuery { id: string; code: string; eyes: string; runs: Record<string, ArchiveRun> }
/** One gallery size of the group evaluation inside train. */
export interface SweepRow {
  held: number; splits: number; top1: Record<string, number>; p10: Record<string, number>
  p10Wins: number; p10Ties: number; p10Losses: number; top1Wins: number; top1Ties: number; top1Losses: number
  perSplit: Record<string, number[]>; lost: number; ablation: Record<string, { top1: number; p10: number }>
}
/** Factor check of the archive prototype on the 12 train codes. */
export interface TrainAblation { name: string; label: string; variant: string; top1: [number, number]; p10: [number, number] }
/** Normalised archive.json. */
export interface ArchiveExport extends Provenance {
  split: string; freq: number[]; psdDef: string; windows: Record<string, ArchiveWindow>; queries: ArchiveQuery[]; methods: ExpMethod[]
  totals: Record<string, { top1: number; n: number; hits: number; of: number }>
  single: { method: string; assignment: string; top1: number; n: number; hits: number; of: number; perQuery: number[] } | null
  sweep: SweepRow[]; trainDiag: { codes: number; top1: Record<string, [number, number]>; p10: Record<string, [number, number]>; ablation: TrainAblation[] } | null
  explain: Record<string, string>; recommended: boolean | null; defaultMethod: string
  validationAblation: { variant: string; top1: [number, number]; hits: [number, number] }[]
  hypothesis: { statement: string; supported: boolean | null; caveat: string; validation: { top1: [number, number]; hits: [number, number] } | null } | null
}

/** Pair [k, n] from a two-number array. */
const pair = (v: unknown): [number, number] => { const a = nums(v); return [a[0] ?? NaN, a[1] ?? NaN] }
/** Record of numbers. */
const numRecord = (v: unknown): Record<string, number> => Object.fromEntries(Object.entries(obj(v)).map(([k, x]) => [k, num(x)]))

/** Reader of archive.json (task 3.1 experiment). */
export function parseArchive(raw: unknown): ArchiveExport {
  const o = obj(raw)
  const notes = obj(field(o, 'notes'))
  const windows: Record<string, ArchiveWindow> = {}
  for (const [id, w] of entries(field(o, 'windows', 'items'))) {
    windows[id] = { id, code: str(field(w, 'code', 'subject')), eyes: str(field(w, 'eyes', 'condition')), role: str(field(w, 'role')), psd: nums(field(w, 'psd_db', 'psd')) }
  }
  const queries: ArchiveQuery[] = arr(field(o, 'queries')).map(obj).map(q => ({
    id: str(field(q, 'id')), code: str(field(q, 'code', 'subject')), eyes: str(field(q, 'eyes', 'condition')),
    runs: Object.fromEntries(Object.entries(obj(field(q, 'by_method', 'runs', 'methods'))).map(([k, r0]) => {
      const r = obj(r0)
      return [k, {
        predCode: str(field(r, 'pred_code')), codeOk: field(r, 'code_ok') === true, eyesPred: str(field(r, 'eyes_pred')), eyesOk: field(r, 'eyes_ok') === true,
        eyesScore: num(field(r, 'eyes_score')), eyesRaw: num(field(r, 'eyes_raw')), assignment: str(field(r, 'assignment')),
        neighbours: arr(field(r, 'neighbours')).map(obj).map(n => ({ rank: num(field(n, 'rank')), id: str(field(n, 'id')), code: str(field(n, 'code')), eyes: str(field(n, 'eyes')), eyesPred: str(field(n, 'eyes_pred')), score: num(field(n, 'score')), hit: field(n, 'hit') === true })),
        hits: num(field(r, 'hits')),
      } as ArchiveRun]
    })),
  })).filter(q => q.id)
  const totals = Object.fromEntries(Object.entries(obj(field(o, 'totals'))).map(([k, v]) => { const t = obj(v); return [k, { top1: num(t.top1), n: num(t.n), hits: num(t.hits), of: num(t.of) }] }))
  const sq = obj(field(o, 'single_query'))
  const sweep: SweepRow[] = arr(field(o, 'sweep')).map(obj).map(r => ({
    held: num(field(r, 'held_out')), splits: num(field(r, 'splits')), top1: numRecord(field(r, 'top1')), p10: numRecord(field(r, 'p10')),
    p10Wins: num(r.p10_wins), p10Ties: num(r.p10_ties), p10Losses: num(r.p10_losses), top1Wins: num(r.top1_wins), top1Ties: num(r.top1_ties), top1Losses: num(r.top1_losses),
    perSplit: Object.fromEntries(Object.entries(obj(field(r, 'per_split'))).map(([k, v]) => [k, nums(v)])),
    lost: arr(field(r, 'lost')).length,
    ablation: Object.fromEntries(Object.entries(obj(field(r, 'ablation'))).map(([k, v]) => [k, { top1: num(obj(v).top1), p10: num(obj(v).p10) }])),
  }))
  const td = obj(field(o, 'train_diag'))
  const decision = obj(field(notes, 'decision'))
  return {
    ...provenance({ ...o, criterion: field(o, 'criterion') ?? field(notes, 'criterion'), created: field(o, 'created', 'generated') }),
    split: str(field(o, 'split')), freq: nums(field(o, 'freq', 'freqs')), psdDef: str(field(o, 'psd_def')), windows, queries, methods: methods(field(o, 'methods')), totals,
    single: Object.keys(sq).length ? { method: str(sq.method), assignment: str(sq.assignment), top1: num(sq.top1), n: num(sq.n), hits: num(sq.hits), of: num(sq.of), perQuery: nums(sq.per_query_hits) } : null,
    sweep,
    trainDiag: Object.keys(td).length ? {
      codes: num(td.codes),
      top1: Object.fromEntries(Object.entries(obj(td.top1)).map(([k, v]) => [k, pair(v)])),
      p10: Object.fromEntries(Object.entries(obj(td.p10)).map(([k, v]) => [k, pair(v)])),
      ablation: arr(td.ablation).map(obj).map(a => ({ name: str(a.name), label: str(field(a, 'label_ru', 'label'), str(a.name)), variant: str(a.variant), top1: pair(a.top1), p10: pair(a.p10) })),
    } : null,
    explain: Object.fromEntries(Object.entries(obj(field(o, 'explain'))).map(([k, v]) => [k, str(v)])),
    recommended: bool(field(decision, 'recommended_experimental')), defaultMethod: str(field(decision, 'default_method')),
    validationAblation: arr(field(o, 'validation_ablation')).map(obj).map(a => ({ variant: str(a.variant), top1: pair(a.top1), hits: pair(a.hits) })),
    hypothesis: (() => {
      const h = obj(field(o, 'hypothesis'))
      if (!Object.keys(h).length) return null
      const v = obj(h.validation_with_diffs)
      return { statement: str(h.statement), supported: bool(h.supported_on_sweep), caveat: str(h.caveat), validation: Object.keys(v).length ? { top1: pair(v.top1), hits: pair(v.hits) } : null }
    })(),
  }
}

/** Forecast errors of one method on one split. */
export interface FcScores { mae: number; rmse: number; mae5: number; mae10: number; rmse5: number; rmse10: number; improved: number; pairs: number; perPerson: { person: string; mae: number; rmse: number; n: number }[] }
/** One query series with the truth and every method's predictions per horizon. */
export interface FcQuery { id: string; subject: string; t: number[]; series: number[]; truth: Record<number, number>; pred: Record<string, Record<number, number>> }
/** One split of the forecast export. */
export interface FcSplit { people: number; byMethod: Record<string, FcScores>; queries: FcQuery[] }
/** Normalised forecast.json. */
export interface ForecastExport extends Provenance {
  methods: ExpMethod[]; splits: Record<string, FcSplit>; horizons: number[]; boundary: number | null; targetWindows: Record<number, [number, number]>
  largest: { id: string; split: string; method: string; horizon: number; truth: number; pred: number; err: number }[]
  jump: { id: string; share: number; truth: number; pred: number; visibleMax: number; maeAll: number; maeWithout: number; trainAbove: string; noteRu: string; noteEn: string; without: Record<string, FcScores> } | null
  leak: { passed: boolean | null; maxChange: number; variants: string[] } | null
  decision: { candidate: string; reference: string; accepted: boolean | null; checks: Record<string, boolean>; people: string; valPeople: string; defaultMethod: string } | null
  curve: { k: number; mae5: number; mae10: number }[]
}

/** Horizon number from keys such as h5, mae_h10 or 5. */
const horizonKey = (k: string) => { const m = /(\d+)\s*$/.exec(k); return m ? +m[1] : NaN }

/** Forecast scores from the usual key layouts. */
function fcScores(v: unknown): FcScores {
  const s = obj(v)
  return {
    mae: num(s.mae), rmse: num(s.rmse), mae5: num(field(s, 'mae_h5', 'mae5')), mae10: num(field(s, 'mae_h10', 'mae10')),
    rmse5: num(field(s, 'rmse_h5', 'rmse5')), rmse10: num(field(s, 'rmse_h10', 'rmse10')), improved: num(field(s, 'improved_vs_default')), pairs: num(field(s, 'pairs')),
    perPerson: arr(field(s, 'per_person')).map(obj).map(p => ({ person: str(field(p, 'subject', 'person', 'id')), mae: num(p.mae), rmse: num(p.rmse), n: num(p.n) })),
  }
}

/** Reader of forecast.json (task 2.2 experiment). */
export function parseForecast(raw: unknown): ForecastExport {
  const o = obj(raw)
  const horizons = new Set<number>()
  const splits: Record<string, FcSplit> = {}
  for (const name of ['loso', 'validation']) {
    const sp = obj(o[name])
    if (!Object.keys(sp).length) continue
    const byMethod = Object.fromEntries(Object.entries(obj(field(sp, 'by_method'))).map(([k, v]) => [k, fcScores(v)]))
    const queries: FcQuery[] = arr(field(sp, 'queries')).map(obj).map(q => {
      const truth: Record<number, number> = {}
      for (const [k, v] of Object.entries(obj(q.truth))) { const h = horizonKey(k); if (Number.isFinite(h)) { truth[h] = num(v); horizons.add(h) } }
      const pred: Record<string, Record<number, number>> = {}
      for (const [m, v] of Object.entries(obj(q.pred))) pred[m] = Object.fromEntries(Object.entries(obj(v)).map(([k, x]) => [horizonKey(k), num(x)]))
      return { id: str(q.id), subject: str(field(q, 'subject')), t: nums(field(q, 't', 'times')), series: nums(field(q, 'series', 'history')), truth, pred }
    })
    splits[name] = { people: num(field(sp, 'people')), byMethod, queries }
  }
  const j = obj(field(o, 'jump'))
  const d = obj(field(o, 'decision'))
  const lk = obj(field(o, 'leak_test'))
  const tw = obj(field(o, 'target_windows_s'))
  return {
    ...provenance({ ...o, created: field(o, 'created', 'generated') }),
    methods: methods(field(o, 'methods')), splits, horizons: [...horizons].sort((a, b) => a - b),
    boundary: numOrNull(field(o, 'boundary_s', 'visible_s')),
    targetWindows: Object.fromEntries(Object.entries(tw).map(([k, v]) => [+k, pair(v)])),
    largest: arr(field(o, 'largest_errors')).map(obj).map(e => ({ id: str(e.id), split: str(e.split), method: str(e.method), horizon: num(e.horizon), truth: num(e.truth), pred: num(e.pred), err: num(field(e, 'abs_err', 'error')) })),
    jump: Object.keys(j).length ? {
      id: str(j.id), share: num(field(j, 'share_of_abs_error_h5')), truth: num(j.truth_h5), pred: num(j.pred_h5), visibleMax: num(j.visible_max),
      maeAll: num(j.mae_h5_all), maeWithout: num(j.mae_h5_without), trainAbove: str(j.train_people_h5_above_visible_max), noteRu: str(j.note), noteEn: str(j.note_en),
      without: Object.fromEntries(Object.entries(obj(j.validation_without_query)).map(([k, v]) => [k, fcScores(v)])),
    } : null,
    leak: Object.keys(lk).length ? { passed: bool(lk.passed), maxChange: num(lk.max_change), variants: arr(lk.variants).map(x => str(x)) } : null,
    decision: Object.keys(d).length ? {
      candidate: str(d.candidate), reference: str(d.reference), accepted: bool(d.accepted),
      checks: Object.fromEntries(Object.entries(obj(d.checks)).map(([k, v]) => [k, v === true])), people: str(d.people_improved), valPeople: str(d.validation_people_improved), defaultMethod: str(d.default_unchanged),
    } : null,
    curve: Object.entries(obj(field(o, 'window_curve_train'))).map(([k, v]) => ({ k: +k, mae5: num(obj(v).mae_5s), mae10: num(obj(v).mae_10s) })).filter(r => Number.isFinite(r.k)).sort((a, b) => a.k - b.k),
  }
}

/** Metrics of one generation run. */
export interface SeedRun { seed: number; jsd: number; acc: number; ba: number; df1: number; df1Loso: number; accLoso: number; movieDelta: number }
/** Result of the fixed seed, including the movie windows before and after augmentation. */
export interface FixedRun extends SeedRun { movieBase: number; movieAug: number; movieOf: number; f1Base: number; f1Aug: number }
/** Seed summary and pre-registered conditions of one generator. */
export interface SynthSummary {
  jsdMean: number; accMean: number; df1Median: number; df1Mean: number; df1Sd: number; df1MedianLoso: number; pos: number; of: number; posLoso: number
  conditions: Record<string, boolean>; baseline: boolean; accepted: boolean | null; verdict: string
}
/** Spread band of a spectrum over seeds. */
export interface Band { p10: number[]; p50: number[]; p90: number[] }
/** Per-person mean ΔF1 over the seeds. */
export interface PersonDelta { person: string; mean: number; median: number; pos: number; neg: number; of: number }
/** One synthesis generator of synth.json. */
export interface ExpGenerator {
  id: string; name: string; generator: string; selected: boolean; experimental: boolean; accepted: boolean | null; verdict: string
  fixed: FixedRun | null; seeds: SeedRun[]; summary: SynthSummary | null
  spectra: Record<string, number[]>; spread: Record<string, Band>; coupling: Record<string, number[][]>; couplingMae: Record<string, number>
  closeness: Record<string, number | boolean>; persons: { validation: PersonDelta[]; loso: PersonDelta[] }; waveforms: Record<string, number[][]>
}
/** Normalised synth.json. */
export interface SynthExport extends Provenance {
  freqs: number[]; states: string[]; channels: string[]; realSpectra: Record<string, number[]>; realCoupling: Record<string, number[][]>
  realWaveforms: Record<string, number[][]>; fs: number; generators: ExpGenerator[]; thresholds: { jsd: number | null; acc: number | null }
  fixedSeed: number | null; counts: Record<string, number>; notes: Record<string, string>; juryProtocol: string
}

/** One run from the usual key layouts. */
function seedRun(v: unknown): SeedRun {
  const r = obj(v)
  return { seed: num(r.seed), jsd: num(r.jsd), acc: num(r.acc), ba: num(r.ba), df1: num(field(r, 'df1', 'dF1')), df1Loso: num(r.df1_loso), accLoso: num(r.acc_loso), movieDelta: num(r.movie_delta) }
}

/** Per-state record of spectra or matrices. */
function perState<T>(v: unknown, read: (x: unknown) => T, ok: (x: T) => boolean): Record<string, T> {
  return Object.fromEntries(Object.entries(obj(v)).map(([k, x]) => [k, read(x)] as [string, T]).filter(([, x]) => ok(x)))
}

/** Per-person deltas. */
const persons = (v: unknown): PersonDelta[] => arr(v).map(obj).map(p => ({ person: str(p.person), mean: num(p.df1_mean), median: num(p.df1_median), pos: num(p.pos), neg: num(p.neg), of: num(p.of) }))

/** Reader of synth.json (task 3.2 experiment). */
export function parseSynth(raw: unknown): SynthExport {
  const o = obj(raw)
  const spectra = obj(o.spectra), spread = obj(o.spread), coupling = obj(o.coupling), waves = obj(o.waveforms)
  const fixed = obj(o.fixed), seeds = obj(o.seeds), summary = obj(o.summary), cmae = obj(o.coupling_mae), close = obj(o.closeness), pers = obj(o.persons)
  const thr = obj(field(o, 'thresholds'))
  const generators: ExpGenerator[] = entries(field(o, 'methods', 'generators')).map(([id, g]) => {
    const f = obj(fixed[id]), sm = obj(summary[id])
    return {
      id, name: str(field(g, 'name', 'label'), id), generator: str(g.generator), selected: g.selected === true, experimental: g.experimental === true,
      accepted: bool(field(g, 'accepted') ?? sm.accepted), verdict: str(field(g, 'verdict') ?? sm.verdict),
      fixed: Object.keys(f).length ? { ...seedRun(f), movieBase: num(f.movie_base), movieAug: num(f.movie_aug), movieOf: num(f.movie_of), f1Base: num(f.f1_base), f1Aug: num(f.f1_aug) } : null,
      seeds: arr(seeds[id]).map(seedRun),
      summary: Object.keys(sm).length ? {
        jsdMean: num(sm.jsd_mean), accMean: num(sm.acc_mean), df1Median: num(sm.df1_median), df1Mean: num(sm.df1_mean), df1Sd: num(sm.df1_sd), df1MedianLoso: num(sm.df1_median_loso),
        pos: num(sm.pos), of: num(sm.of), posLoso: num(sm.pos_loso),
        conditions: Object.fromEntries(Object.entries(obj(sm.conditions)).map(([k, v]) => [k, v === true])), baseline: sm.baseline === true, accepted: bool(sm.accepted), verdict: str(sm.verdict),
      } : null,
      spectra: perState(spectra[id], nums, x => x.length > 0),
      spread: perState(spread[id], x => ({ p10: nums(obj(x).p10), p50: nums(obj(x).p50), p90: nums(obj(x).p90) }), x => x.p50.length > 0),
      coupling: perState(coupling[id], matrix, x => x.length > 0),
      couplingMae: Object.fromEntries(Object.entries(obj(cmae[id])).map(([k, v]) => [k, num(v)])),
      closeness: Object.fromEntries(Object.entries(obj(close[id])).filter(([, v]) => typeof v === 'number' || typeof v === 'boolean').map(([k, v]) => [k, v as number | boolean])),
      persons: { validation: persons(obj(pers[id]).validation), loso: persons(obj(pers[id]).loso) },
      waveforms: perState(waves[id], matrix, x => x.length > 0),
    }
  })
  return {
    ...provenance({ ...o, created: field(o, 'created', 'generated') }),
    freqs: nums(field(spectra, 'freq') ?? field(o, 'freq')), states: arr(field(o, 'states')).map(x => str(x)).filter(Boolean),
    channels: arr(field(coupling, 'channels') ?? field(o, 'channels')).map(x => str(x)).filter(Boolean),
    realSpectra: perState(spectra.real, nums, x => x.length > 0), realCoupling: perState(coupling.real, matrix, x => x.length > 0),
    realWaveforms: perState(waves.real, matrix, x => x.length > 0), fs: num(waves.fs),
    generators, thresholds: { jsd: numOrNull(field(thr, 'jsd')), acc: numOrNull(field(thr, 'acc')) },
    fixedSeed: numOrNull(field(obj(o.n), 'fixed_seed')),
    counts: Object.fromEntries(Object.entries(obj(o.n)).map(([k, v]) => [k, num(v)])),
    notes: Object.fromEntries(Object.entries(obj(o.notes)).map(([k, v]) => [k, str(v)])), juryProtocol: str(o.jury_protocol),
  }
}

/** One team row of the 1.1/1.2 comparison; `source` separates our measurement from a team report. */
export interface M1Team { team: string; rVideo: number | null; rAudio: number | null; dVideo: number | null; dAudio: number | null; shift: number | null; shiftNoEdit: number | null; source: string; note: string }
/** Normalised m1.json. */
export interface M1Export extends Provenance {
  accepted: boolean | null; defaultMethod: string
  speed: { before: Record<string, number>; after: Record<string, number>; device: string; record: string; pairs: number; speedupMedian: number; speedupP95: number; memoryPct: number
    runsBefore: number[]; runsAfter: number[]; stagesBefore: Record<string, number>; stagesAfter: Record<string, number>; scope: string } | null
  parity: { pcmDiffs: number; samples: number; maxPowerDiff: number; maxAudioDiff: number; warnings: number } | null
  sync: { ffmpeg: string; events: number[]; maxShift: number; maxShiftNoEdit: number; maxShiftWav: number; uncertainty: number; perEvent: { event: number; shift: number; noEdit: number; wav: number; records: number }[] } | null
  corr: { videoR: number; audioR: number; d: number; videoDecodedMin: number; audioWavMin: number; audioAacMin: number; clipped: number; peak: number } | null
  teams: M1Team[]
  variation: { accepted: boolean | null; deltaRmsDb: number; deltaLufs: number; lufs: number; peak: number; peakOriginal: number; rChord: number; rBrightness: number; criterion: string } | null
  curves: { record: string; t: number[]; series: Record<string, number[]> } | null
  versions: Record<string, string>
}

/** Reader of m1.json (tasks 1.1 and 1.2 experiment). */
export function parseM1(raw: unknown): M1Export {
  const o = obj(raw)
  const sp = obj(o.speed), pa = obj(o.parity), sy = obj(o.sync), co = obj(o.corr), va = obj(o.variation), cu = obj(o.curves)
  const rec = (v: unknown) => Object.fromEntries(Object.entries(obj(v)).map(([k, x]) => [k, num(x)]))
  const curveKeys = ['width', 'width_px', 'contrast', 'contrast_px', 'chord', 'chord_wav', 'chord_aac', 'brightness', 'brightness_wav', 'brightness_aac', 'alpha', 'beta']
  return {
    ...provenance({ ...o, created: field(o, 'created', 'generated') }),
    accepted: bool(o.accepted), defaultMethod: str(o.default_method),
    speed: Object.keys(sp).length ? {
      before: rec(sp.before), after: rec(sp.after), device: str(sp.device), record: str(sp.record), pairs: num(sp.pairs), speedupMedian: num(sp.speedup_median), speedupP95: num(sp.speedup_p95),
      memoryPct: num(sp.memory_change_pct), runsBefore: nums(obj(sp.runs_ms).before), runsAfter: nums(obj(sp.runs_ms).after),
      stagesBefore: rec(obj(sp.stages_median_ms).before), stagesAfter: rec(obj(sp.stages_median_ms).after), scope: str(sp.scope),
    } : null,
    parity: Object.keys(pa).length ? { pcmDiffs: num(pa.pcm16_diffs), samples: num(pa.samples), maxPowerDiff: num(pa.max_power_diff), maxAudioDiff: num(pa.max_audio_diff), warnings: num(pa.runtime_warnings) } : null,
    sync: Object.keys(sy).length ? {
      ffmpeg: str(sy.ffmpeg), events: nums(sy.events_s), maxShift: num(sy.max_shift_ms), maxShiftNoEdit: num(sy.max_shift_ms_no_editlist), maxShiftWav: num(sy.max_shift_ms_wav_vs_video), uncertainty: num(sy.uncertainty_ms),
      perEvent: arr(sy.per_event).map(obj).map(e => ({ event: num(e.event_s), shift: num(e.max_shift_ms), noEdit: num(e.max_shift_ms_no_editlist), wav: num(e.max_shift_ms_wav_vs_video), records: num(e.records) })),
    } : null,
    corr: Object.keys(co).length ? { videoR: num(co.video_r), audioR: num(co.audio_r), d: num(co.D), videoDecodedMin: num(co.video_r_decoded_min), audioWavMin: num(co.audio_r_wav_min), audioAacMin: num(co.audio_r_aac_min), clipped: num(co.clipped_samples), peak: num(co.max_wav_peak) } : null,
    teams: arr(o.competitors).map(obj).map(c => ({
      team: str(c.team), rVideo: numOrNull(c.r_video), rAudio: numOrNull(c.r_audio), dVideo: numOrNull(c.D_video), dAudio: numOrNull(c.D_audio),
      shift: numOrNull(c.max_shift_ms), shiftNoEdit: numOrNull(c.max_shift_ms_no_editlist), source: str(c.source), note: str(field(c, 'reported_by', 'method')),
    })),
    variation: Object.keys(va).length ? {
      accepted: bool(va.accepted), deltaRmsDb: num(va.delta_rms_db), deltaLufs: num(va.delta_lufs), lufs: num(obj(va.lufs).variation), peak: num(va.peak), peakOriginal: num(va.peak_original),
      rChord: num(va.r_chord), rBrightness: num(va.r_brightness), criterion: str(va.criterion),
    } : null,
    curves: Object.keys(cu).length ? { record: str(cu.record_id), t: nums(cu.time_s), series: Object.fromEntries(curveKeys.filter(k => Array.isArray(cu[k])).map(k => [k, nums(cu[k])])) } : null,
    versions: Object.fromEntries(Object.entries(obj(o.versions)).filter(([k]) => k !== 'ffmpeg_banner').map(([k, v]) => [k, str(v)])),
  }
}
