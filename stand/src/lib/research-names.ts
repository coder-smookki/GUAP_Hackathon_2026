/**
 * Display names of models and methods by stable id.
 *
 * The data files carry Russian names. In Russian the data name is shown as is; in English the
 * analytics dictionary provides `name.<kind>.<id>` (and `desc.<kind>.<id>` for descriptions).
 * An unknown id keeps the data name with the " · " separator replaced by a comma, so a new
 * model never disappears from the page. Data units in Russian are swapped for the English unit.
 */
import type { Lang } from './i18n'
import { dict } from './i18n/research'
import type { ArchiveExport, ForecastExport, M1Export, StatesExport, SynthExport } from './research-parse'
import type { Competition, ExportName } from './research-types'

/** English name of an item by kind and id, or the cleaned data name. */
export function nameOf(lang: Lang, kind: string, id: string, fallback: string): string {
  if (lang === 'ru') return fallback
  return dict.en['name.' + kind + '.' + id] ?? fallback.replace(/ · /g, ', ')
}

/** English description by kind and id; an unknown id gives an empty text in English. */
export function descOf(lang: Lang, kind: string, id: string, fallback: string): string {
  if (lang === 'ru') return fallback
  return dict.en['desc.' + kind + '.' + id] ?? ''
}

/** Unit text of the data in the interface language. */
export function unitOf(lang: Lang, unit: string): string {
  if (lang === 'ru') return unit
  return unit.replace(/мкВ²\/Гц/g, 'µV²/Hz').replace(/мкВ²/g, 'µV²').replace(/мкВ/g, 'µV').replace(/среднее по (\d+) каналам/g, 'mean over $1 channels')
}

/** Competition data with localised method names. */
export function localizeCompetition(c: Competition, lang: Lang): Competition {
  if (lang === 'ru') return c
  const ev = c.evidence
  const n = <T extends { id: string; name: string }>(kind: string, xs: T[]) => xs.map(x => ({ ...x, name: nameOf(lang, kind, x.id, x.name) }))
  return {
    ...c,
    evidence: {
      ...ev,
      states: { ...ev.states, models: n('cstate', ev.states.models) },
      forecast: { ...ev.forecast, methods: n('cfc', ev.forecast.methods) },
      archive: { ...ev.archive, methods: n('carc', ev.archive.methods) },
      synthesis: { ...ev.synthesis, methods: n('csyn', ev.synthesis.methods) },
    },
  }
}

/** Experiment export with localised names, descriptions and units. */
export function localizeExport(name: ExportName, data: unknown, lang: Lang): unknown {
  if (lang === 'ru') return data
  if (name === 'states') {
    const d = data as StatesExport
    return {
      ...d,
      models: d.models.map(m => ({ ...m, name: nameOf(lang, 'state', m.id, m.name), desc: descOf(lang, 'state', m.id, m.desc) })),
      ablation: d.ablation && { ...d.ablation, desc: '', note: '', groups: d.ablation.groups.map(g => ({ ...g, name: nameOf(lang, 'group', g.id, g.name) })) },
      spectra: d.spectra && { ...d.spectra, unit: unitOf(lang, d.spectra.unit) },
      signals: d.signals && { ...d.signals, unit: unitOf(lang, d.signals.unit) },
      thresholds: { ...d.thresholds, note: '' },
      decision: d.decision && { ...d.decision, note: '' },
      nested: d.nested && { ...d.nested, rule: dict.en['states.nestedRule'] ?? '' },
    } satisfies StatesExport
  }
  if (name === 'forecast') {
    const d = data as ForecastExport
    return { ...d, methods: d.methods.map(m => ({ ...m, name: nameOf(lang, 'fc', m.id, m.name), desc: '' })) } satisfies ForecastExport
  }
  if (name === 'archive') {
    const d = data as ArchiveExport
    return {
      ...d, methods: d.methods.map(m => ({ ...m, name: nameOf(lang, 'arc', m.id, m.name), desc: descOf(lang, 'arc', m.id, m.desc) })),
      trainDiag: d.trainDiag && { ...d.trainDiag, ablation: d.trainDiag.ablation.map(a => ({ ...a, label: a.name })) },
    } satisfies ArchiveExport
  }
  if (name === 'synth') {
    const d = data as SynthExport
    return { ...d, generators: d.generators.map(g => ({ ...g, name: nameOf(lang, 'syn', g.id, g.name), verdict: '' })), notes: {}, juryProtocol: /[А-Яа-яЁё]/.test(d.juryProtocol) ? dict.en['syn.juryUnknown'] ?? '' : d.juryProtocol } satisfies SynthExport
  }
  if (name === 'm1') {
    const d = data as M1Export
    return { ...d, teams: d.teams.map(r => ({ ...r, team: nameOf(lang, 'team', r.team, r.team) })) } satisfies M1Export
  }
  return data
}
