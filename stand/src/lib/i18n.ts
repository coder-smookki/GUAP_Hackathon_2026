'use client'
/**
 * Shared language and display preferences of the stand.
 *
 * Every component keeps its own dictionary (`Dict`) next to its code and reads text
 * through {@link useT}; numbers and dates go through {@link fmtNum} and {@link fmtDate}.
 * Preferences (language, palette, reduced motion) are stored only in this browser
 * under the `priliv.prefs` key, independently of the optional session history.
 */
import { create } from 'zustand'

/** Interface language. */
export type Lang = 'ru' | 'en'
/** Colour palette: mint (default), iris and high contrast. */
export type Theme = 'mint' | 'iris' | 'contrast'

/** Per-language message table; `{name}` placeholders are filled from `vars`. */
export interface Dict { ru: Record<string, string>; en: Record<string, string> }

/** Display preferences shared by every component. */
export interface Prefs { lang: Lang; theme: Theme; reducedMotion: boolean }

const KEY = 'priliv.prefs'
const DEFAULTS: Prefs = { lang: 'ru', theme: 'mint', reducedMotion: false }

/** Read stored preferences; falls back to defaults when storage is unavailable. */
function readPrefs(): Prefs {
  if (typeof window === 'undefined') return DEFAULTS
  const motion = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false
  try {
    const raw = JSON.parse(window.localStorage.getItem(KEY) ?? 'null') as Partial<Prefs> | null
    const lang: Lang = raw?.lang === 'en' ? 'en' : 'ru'
    const theme: Theme = raw?.theme === 'iris' || raw?.theme === 'contrast' ? raw.theme : 'mint'
    return { lang, theme, reducedMotion: typeof raw?.reducedMotion === 'boolean' ? raw.reducedMotion : motion }
  } catch {
    return { ...DEFAULTS, reducedMotion: motion }
  }
}

/** Apply preferences to the document root so CSS, Canvas and WebGL can read them. */
function applyPrefs(p: Prefs) {
  if (typeof document === 'undefined') return
  const root = document.documentElement
  root.lang = p.lang
  root.dataset.theme = p.theme
  root.dataset.motion = p.reducedMotion ? 'reduce' : 'full'
  window.dispatchEvent(new CustomEvent('priliv:prefs', { detail: p }))
}

/** Zustand store of the preferences. */
export const usePrefs = create<Prefs>()(() => DEFAULTS)

/** Load stored preferences once on the client and apply them. */
export function initPrefs() {
  const p = readPrefs()
  usePrefs.setState(p)
  applyPrefs(p)
}

/** Change preferences, persist them locally and notify the drawing code. */
export function setPrefs(patch: Partial<Prefs>) {
  usePrefs.setState(patch)
  const p = usePrefs.getState()
  try { window.localStorage.setItem(KEY, JSON.stringify(p)) } catch { usePrefs.setState(p) }
  applyPrefs(p)
}

/** Translate one key with optional placeholder values; missing keys fall back to Russian, then to the key. */
export function translate(dict: Dict, lang: Lang, key: string, vars?: Record<string, string | number>): string {
  let s = dict[lang][key] ?? dict.ru[key] ?? key
  if (vars) for (const [k, v] of Object.entries(vars)) s = s.split('{' + k + '}').join(String(v))
  return s
}

/** React hook returning a translator bound to the current language. */
export function useT(dict: Dict) {
  const lang = usePrefs(s => s.lang)
  return (key: string, vars?: Record<string, string | number>) => translate(dict, lang, key, vars)
}

/** Format a number for the given language (comma decimals in Russian). */
export function fmtNum(n: number, digits: number, lang: Lang = usePrefs.getState().lang): string {
  if (!Number.isFinite(n)) return '-'
  return n.toLocaleString(lang === 'ru' ? 'ru-RU' : 'en-GB', { minimumFractionDigits: digits, maximumFractionDigits: digits })
}

/** Format a date and time for the given language. */
export function fmtDate(d: Date | number, lang: Lang = usePrefs.getState().lang): string {
  return new Date(d).toLocaleString(lang === 'ru' ? 'ru-RU' : 'en-GB', { dateStyle: 'medium', timeStyle: 'short' })
}
