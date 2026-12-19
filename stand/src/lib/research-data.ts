'use client'
/**
 * Lazy loading of the analytics data.
 *
 * Nothing here runs before the analytics page is opened: the competition files (evidence,
 * cases) are reused from the stand store when the scene already loaded them and fetched on
 * demand otherwise; every post-final export is fetched only when its section renders.
 * Each file is fetched at most once per page load, and a failure of one file is reported to
 * its own section only, so the scene and the other sections keep working.
 */
import { useEffect, useMemo, useState } from 'react'
import { DATA_URLS, RESEARCH_INFO, RESEARCH_URLS } from '@/generated/manifest'
import { usePrefs } from './i18n'
import { localizeCompetition, localizeExport } from './research-names'
import { useStand } from './store'
import type { Case, Competition, Evidence, ExportName } from './research-types'

/** State of one lazily loaded file. */
export type Load<T> =
  | { status: 'loading' }
  | { status: 'missing' }
  | { status: 'error'; error: string }
  | { status: 'ok'; data: T }

const pending = new Map<string, Promise<unknown>>()

/** Fetch a same-origin JSON file once; a failed request may be retried later. */
function fetchJson(url: string): Promise<unknown> {
  let p = pending.get(url)
  if (!p) {
    p = fetch(url).then(r => { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json() as Promise<unknown> })
    p.catch(() => pending.delete(url))
    pending.set(url, p)
  }
  return p
}

/** Read the competition data already present in the stand store, if any. */
function fromStore(): Competition | null {
  const d = useStand.getState().data as unknown as { evidence?: Evidence; cases?: Record<string, Case> } | null
  return d && d.evidence && d.cases ? { evidence: d.evidence, cases: d.cases } : null
}

/** Competition evidence and cases with names in the interface language. */
export function useCompetition(): Load<Competition> {
  const raw = useCompetitionRaw()
  const lang = usePrefs(s => s.lang)
  return useMemo(() => (raw.status === 'ok' ? { status: 'ok', data: localizeCompetition(raw.data, lang) } : raw), [raw, lang])
}

/** Competition evidence and cases, reused from the store or fetched on first use. */
function useCompetitionRaw(): Load<Competition> {
  const [state, setState] = useState<Load<Competition>>(() => { const c = fromStore(); return c ? { status: 'ok', data: c } : { status: 'loading' } })
  useEffect(() => {
    if (state.status === 'ok') return
    let live = true
    const urls = DATA_URLS as Record<string, string>
    Promise.all([fetchJson(urls.evidence), fetchJson(urls.cases)])
      .then(([evidence, cases]) => { if (live) setState({ status: 'ok', data: { evidence: evidence as Evidence, cases: cases as Record<string, Case> } }) })
      .catch((e: Error) => { if (live) setState({ status: 'error', error: e.message }) })
    return () => { live = false }
  }, [state.status])
  return state
}

/** True when the build found the export; false means the experiment was not collected. */
export function hasExport(name: ExportName): boolean {
  return !!(RESEARCH_URLS as Partial<Record<ExportName, string>>)[name]
}

/** Size and hash of the source export, for the provenance line. */
export function exportInfo(name: ExportName): { bytes: number; sha256: string } | undefined {
  return (RESEARCH_INFO as Partial<Record<string, { bytes: number; sha256: string }>>)[name]
}

const parsed = new Map<string, unknown>()

/**
 * One post-final export parsed by `parse`. Each export has exactly one stable module-level
 * parser, so the parsed result is cached by URL; a thrown error marks only this export as unreadable.
 */
export function useExport<T>(name: ExportName, parse: (raw: unknown) => T): Load<T> {
  const raw = useExportRaw(name, parse)
  const lang = usePrefs(s => s.lang)
  return useMemo(() => (raw.status === 'ok' ? { status: 'ok', data: localizeExport(name, raw.data, lang) as T } : raw), [raw, lang, name])
}

/** One post-final export parsed by `parse`, in the language of the data. */
function useExportRaw<T>(name: ExportName, parse: (raw: unknown) => T): Load<T> {
  const url = (RESEARCH_URLS as Partial<Record<ExportName, string>>)[name]
  const key = url ?? ''
  const [state, setState] = useState<Load<T>>(() => {
    if (!url) return { status: 'missing' }
    return parsed.has(key) ? { status: 'ok', data: parsed.get(key) as T } : { status: 'loading' }
  })
  useEffect(() => {
    if (!url || state.status === 'ok') return
    let live = true
    fetchJson(url)
      .then(raw => {
        const data = parsed.has(key) ? parsed.get(key) as T : parse(raw)
        parsed.set(key, data)
        if (live) setState({ status: 'ok', data })
      })
      .catch((e: Error) => { if (live) setState({ status: 'error', error: e.message }) })
    return () => { live = false }
  }, [url, key, parse, state.status])
  return state
}
