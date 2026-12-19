/**
 * Number and time formatting shared by the installation and the analytics pages.
 * The decimal separator follows the interface language: comma in Russian, dot in English.
 */
import { usePrefs } from './i18n'

/** Decimal separator of the current language. */
const sep = () => usePrefs.getState().lang === 'en' ? '.' : ','

/** Fixed-point number with the language decimal separator. */
export const fmt = (n: number, d = 2) => n.toFixed(d).replace('.', sep())
/** Three decimals. */
export const pn = (n: number) => fmt(n, 3)
/** Clamp n into [l, h]. */
export const clamp = (n: number, l: number, h: number) => Math.max(l, Math.min(h, n))
/** Playback clock mm:ss,cc for records shorter than an hour. */
export const clock = (t: number) => String(Math.floor(t / 60)).padStart(2, '0') + ':' + (t % 60).toFixed(2).padStart(5, '0').replace('.', sep())
