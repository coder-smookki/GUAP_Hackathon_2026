'use client'
/**
 * UI state of the analytics pages (Zustand), kept apart from the stand store.
 *
 * Every selection is stored by ID, never by list position: `null` means "the method marked
 * `selected` in the data", so a reordered or resized model list cannot change which model is
 * shown as the team's choice. The section (`topic`) stays in the stand store because the
 * engine, the jury tour and the browser checks address it there.
 */
import { create } from 'zustand'

/** Split of the state-classifier comparison. */
export type StateSplit = 'loso' | 'validation' | 'triples' | 'quads'
/** Split of the forecast comparison. */
export type ForecastSplitName = 'loso' | 'validation'

/** Selections of the analytics pages. */
export interface ResearchState {
  stateSplit: StateSplit
  stateModel: string | null
  expModel: string | null
  expSplit: 'loso' | 'validation' | 'triples' | 'quads'
  errModel: string | null
  diff: boolean
  cell: [string, string] | null
  caseIndex: number
  windowId: string | null
  forecastSplit: ForecastSplitName
  forecastMethod: string | null
  forecastQuery: string | null
  horizon: 0 | 1
  archiveVersion: string | null
  archiveQuery: string | null
  neighbour: number
  synthGen: string | null
  synthState: string | null
  focus: string | null
}

export const useResearch = create<ResearchState>()(() => ({
  stateSplit: 'loso', stateModel: null, expModel: null, expSplit: 'loso', errModel: null, diff: false, cell: null, caseIndex: 0, windowId: null,
  forecastSplit: 'loso', forecastMethod: null, forecastQuery: null, horizon: 0,
  archiveVersion: null, archiveQuery: null, neighbour: 0,
  synthGen: null, synthState: null, focus: null,
}))

/** Merge a change into the analytics state. */
export const setResearch = (patch: Partial<ResearchState>) => useResearch.setState(patch)

/** Item whose id equals `id`, else the one marked selected, else the first. */
export function pick<T extends { id: string; selected?: boolean }>(items: T[], id: string | null | undefined): T | undefined {
  return (id != null ? items.find(m => m.id === id) : undefined) ?? items.find(m => m.selected) ?? items[0]
}
