'use client'
/**
 * Client start-up of the W-ux layer: applies the stored language, palette and motion
 * preferences (reduced motion defaults to the system setting), starts the optional
 * history and renders the jury tour panel.
 */
import { useEffect } from 'react'
import { initPrefs } from '@/lib/i18n'
import { initHistory } from '@/lib/history'
import Tour from '../Tour'

/** Mounts once next to the stand. */
export default function Boot() {
  useEffect(() => {
    initPrefs()
    void initHistory()
  }, [])
  return <Tour />
}
