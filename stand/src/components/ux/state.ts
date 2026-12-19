'use client'
/**
 * Interface state owned by the header tools: which W-ux panel is open in the shared dialog
 * and the progress of the jury tour. Playback state stays in the stand store.
 */
import { create } from 'zustand'

/** Panel of the shared dialog opened by the W-ux tools. */
export type UxPanel = 'profile' | null

/** Jury tour route: the 60-second version or the script of up to five minutes. */
export type TourRoute = 'short' | 'full'

/** State of the W-ux tools. */
export interface UxState {
  panel: UxPanel
  tourOpen: boolean
  route: TourRoute | null
  step: number
  collapsed: boolean
  missing: boolean
}

/** Zustand store of the W-ux tools. */
export const useUx = create<UxState>()(() => ({
  panel: null, tourOpen: false, route: null, step: 0, collapsed: false, missing: false,
}))

/** Merge a change into the W-ux state. */
export const setUx = (patch: Partial<UxState>) => useUx.setState(patch)
