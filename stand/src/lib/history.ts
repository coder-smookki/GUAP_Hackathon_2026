'use client'
/**
 * Optional local history of uploaded sessions, kept only in this browser on this device.
 *
 * Nothing is written to persistent storage until the visitor explicitly turns the history on.
 * The only input is the `priliv:session` window event that the upload analysis dispatches when
 * a file has been analysed; it carries the duration, the alpha and beta peaks, the analysis
 * version and the channel count. A summary adds a random ID, a pseudonym number for the label
 * "Сеанс 03" and the date. The file, its real name, the raw EEG and the audio are never stored.
 *
 * With consent the summaries live in IndexedDB (database `priliv-history`), at most
 * {@link MAX_SESSIONS} of them and for at most {@link MAX_AGE_DAYS} days; older or surplus
 * summaries are deleted on start, on every write and whenever the profile is opened.
 * When IndexedDB is unavailable, blocked or over quota, the sessions of the current tab stay
 * in memory and the store reports the reason so the interface can say so honestly.
 */
import { create } from 'zustand'

/** Largest number of stored summaries. */
export const MAX_SESSIONS = 20
/** Longest storage time of a summary in days. */
export const MAX_AGE_DAYS = 30
/** Longest storage time of a summary in milliseconds. */
export const MAX_AGE_MS = MAX_AGE_DAYS * 86_400_000

const DB_NAME = 'priliv-history'
const DB_VERSION = 1
const STORE = 'sessions'
const META = 'meta'
const CONSENT_KEY = 'priliv.history'
const OPEN_TIMEOUT_MS = 4000

/** Time and value of the largest power of one band. */
export interface Peak { t: number; value: number }

/** Fields accepted from the upload analysis; everything else in the event is ignored. */
export interface SessionInput {
  durationS: number
  peaks: { alpha: Peak; beta: Peak }
  version: string
  channels: number
}

/** One session summary as shown in the profile and, with consent, stored in IndexedDB. */
export interface SessionSummary extends SessionInput {
  id: string
  n: number
  createdAt: number
}

/** A summary together with the place it lives in. */
export type ListedSession = SessionSummary & { saved: boolean }

/** Where summaries currently live: nowhere persistent, IndexedDB, or only this tab's memory. */
export type HistoryMode = 'off' | 'idb' | 'memory'

/** Why persistent storage is not used even though the visitor asked for it. */
export type HistoryReason = '' | 'unavailable' | 'blocked' | 'quota' | 'error'

/** Observable state of the history for the profile panel. */
export interface HistoryState {
  consent: boolean
  mode: HistoryMode
  reason: HistoryReason
  stored: SessionSummary[]
  memory: SessionSummary[]
  ready: boolean
}

/** Zustand store of the history; `stored` and `memory` are newest first. */
export const useHistory = create<HistoryState>()(() => ({
  consent: false, mode: 'off', reason: '', stored: [], memory: [], ready: false,
}))

let db: IDBDatabase | null = null
let counter = 0
let listening = false

/** Random identifier from the platform generator; works without a secure context. */
function randomId(): string {
  const bytes = new Uint8Array(16)
  crypto.getRandomValues(bytes)
  return Array.from(bytes, b => b.toString(16).padStart(2, '0')).join('')
}

/** Check that a number is finite and inside a range. */
function within(v: unknown, lo: number, hi: number): v is number {
  return typeof v === 'number' && Number.isFinite(v) && v >= lo && v <= hi
}

/** Validate an untrusted event payload and copy only the allowed fields. */
export function sanitizeInput(raw: unknown): SessionInput | null {
  if (!raw || typeof raw !== 'object') return null
  const r = raw as Record<string, unknown>
  const peaks = r.peaks as Record<string, unknown> | undefined
  if (!within(r.durationS, 0.04, 36_000) || !peaks || typeof peaks !== 'object') return null
  const duration = r.durationS
  const peak = (p: unknown): Peak | null => {
    if (!p || typeof p !== 'object') return null
    const q = p as Record<string, unknown>
    return within(q.t, 0, duration) && within(q.value, -1e12, 1e12) ? { t: q.t, value: q.value } : null
  }
  const alpha = peak(peaks.alpha), beta = peak(peaks.beta)
  if (!alpha || !beta) return null
  if (typeof r.version !== 'string' || !/^[\x20-\x7e]{1,160}$/.test(r.version)) return null
  if (!within(r.channels, 1, 512) || !Number.isInteger(r.channels)) return null
  return { durationS: duration, peaks: { alpha, beta }, version: r.version, channels: r.channels }
}

/** Two summaries can be compared when the analysis version and the channel count agree. */
export function compatible(a: SessionSummary, b: SessionSummary): boolean {
  return a.id !== b.id && a.version === b.version && a.channels === b.channels
}

/** Read the consent flag; storage errors mean no consent. */
function readConsent(): boolean {
  try { return window.localStorage.getItem(CONSENT_KEY) === 'on' } catch { return false }
}

/** Persist or remove the consent flag; returns false when local storage refuses it. */
function writeConsent(on: boolean): boolean {
  try {
    if (on) window.localStorage.setItem(CONSENT_KEY, 'on')
    else window.localStorage.removeItem(CONSENT_KEY)
    return true
  } catch {
    return false
  }
}

/** Map a storage exception to a reason shown to the visitor. */
function reasonOf(e: unknown): HistoryReason {
  const name = e && typeof e === 'object' && 'name' in e ? String((e as { name: unknown }).name) : ''
  if (name === 'QuotaExceededError') return 'quota'
  if (['SecurityError', 'InvalidStateError', 'NotAllowedError', 'BlockedError'].includes(name)) return 'blocked'
  if (name === 'UnavailableError') return 'unavailable'
  return 'error'
}

/** Open the database, failing on errors, a blocked upgrade or no answer within a few seconds. */
function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    let settled = false
    const timer = window.setTimeout(() => finish(() => reject(new DOMException('IndexedDB did not answer', 'UnavailableError'))), OPEN_TIMEOUT_MS)
    const finish = (fn: () => void) => { if (!settled) { settled = true; window.clearTimeout(timer); fn() } }
    let req: IDBOpenDBRequest
    try {
      if (typeof indexedDB === 'undefined' || !indexedDB) throw new DOMException('IndexedDB is missing', 'UnavailableError')
      req = indexedDB.open(DB_NAME, DB_VERSION)
    } catch (e) {
      finish(() => reject(e))
      return
    }
    req.onupgradeneeded = () => {
      const d = req.result
      if (!d.objectStoreNames.contains(STORE)) d.createObjectStore(STORE, { keyPath: 'id' }).createIndex('createdAt', 'createdAt')
      if (!d.objectStoreNames.contains(META)) d.createObjectStore(META)
    }
    req.onsuccess = () => finish(() => {
      const d = req.result
      d.onversionchange = () => { d.close(); if (db === d) db = null }
      resolve(d)
    })
    req.onerror = () => finish(() => reject(req.error ?? new DOMException('IndexedDB error', 'UnknownError')))
    req.onblocked = () => finish(() => reject(new DOMException('IndexedDB upgrade blocked', 'BlockedError')))
  })
}

/** Run one transaction over both stores and resolve when it commits. */
function tx<T>(mode: IDBTransactionMode, body: (s: IDBObjectStore, m: IDBObjectStore) => T): Promise<T> {
  return new Promise((resolve, reject) => {
    if (!db) { reject(new DOMException('database closed', 'InvalidStateError')); return }
    let t: IDBTransaction
    try { t = db.transaction([STORE, META], mode) } catch (e) { reject(e); return }
    let out: T
    try {
      out = body(t.objectStore(STORE), t.objectStore(META))
    } catch (e) {
      try { t.abort() } catch { }
      reject(e)
      return
    }
    t.oncomplete = () => resolve(out)
    t.onerror = () => reject(t.error)
    t.onabort = () => reject(t.error ?? new DOMException('transaction aborted', 'AbortError'))
  })
}

/** Read every stored summary and the stored pseudonym counter, newest first. */
async function readAll(): Promise<{ list: SessionSummary[]; last: number }> {
  const holder = { list: [] as SessionSummary[], last: 0 }
  await tx('readonly', (s, m) => {
    const all = s.getAll()
    all.onsuccess = () => { holder.list = (all.result as SessionSummary[]).filter(Boolean) }
    const c = m.get('counter')
    c.onsuccess = () => { holder.last = typeof c.result === 'number' ? c.result : 0 }
  })
  holder.list.sort((a, b) => b.createdAt - a.createdAt)
  return holder
}

/** Delete summaries older than the limit or dated in the future, then all but the newest MAX_SESSIONS. */
async function prune(now: number): Promise<{ list: SessionSummary[]; last: number }> {
  const { list, last } = await readAll()
  const keep = list.filter(x => now - x.createdAt <= MAX_AGE_MS && x.createdAt <= now + 86_400_000).slice(0, MAX_SESSIONS)
  const drop = list.filter(x => !keep.includes(x))
  if (drop.length) await tx('readwrite', s => { for (const x of drop) s.delete(x.id) })
  return { list: keep, last }
}

/** Fall back to memory-only mode and record why. */
function degrade(e: unknown) {
  if (db) { try { db.close() } catch { } db = null }
  useHistory.setState({ mode: 'memory', reason: reasonOf(e), stored: [], ready: true })
}

/** Refresh the stored list from IndexedDB after expiry. */
async function refresh(now = Date.now()) {
  const { list, last } = await prune(now)
  counter = Math.max(counter, last, ...list.map(x => x.n), ...useHistory.getState().memory.map(x => x.n))
  useHistory.setState({ stored: list, mode: 'idb', reason: '', ready: true })
}

/** Handle one `priliv:session` event. */
function onSession(e: Event) {
  const input = sanitizeInput((e as CustomEvent).detail)
  if (input) void recordSession(input)
}

/** Start the history: read consent, open storage only with consent, expire old summaries and listen for sessions. */
export async function initHistory(now = Date.now()): Promise<void> {
  if (typeof window === 'undefined') return
  if (!listening) { window.addEventListener('priliv:session', onSession); listening = true }
  const consent = readConsent()
  useHistory.setState({ consent })
  if (!consent) { useHistory.setState({ mode: 'off', reason: '', ready: true }); return }
  try {
    db = db ?? await openDb()
    await refresh(now)
  } catch (e) {
    degrade(e)
  }
}

/** Re-apply expiry, for example when the profile opens. */
export async function expireNow(now = Date.now()): Promise<void> {
  if (!db || useHistory.getState().mode !== 'idb') return
  try { await refresh(now) } catch (e) { degrade(e) }
}

/** Turn the history on after explicit consent; reports memory-only mode if storage is refused. */
export async function enableHistory(now = Date.now()): Promise<HistoryMode> {
  const saved = writeConsent(true)
  useHistory.setState({ consent: true })
  if (!saved) { degrade(new DOMException('local storage refused', 'SecurityError')); return 'memory' }
  try {
    db = db ?? await openDb()
    await refresh(now)
    return 'idb'
  } catch (e) {
    degrade(e)
    return 'memory'
  }
}

/** Delete the IndexedDB database of the history. */
async function eraseDatabase(): Promise<void> {
  if (db) { try { db.close() } catch { } db = null }
  await new Promise<void>(resolve => {
    try {
      const req = indexedDB.deleteDatabase(DB_NAME)
      req.onsuccess = () => resolve()
      req.onerror = () => resolve()
      req.onblocked = () => resolve()
    } catch {
      resolve()
    }
  })
}

/** Turn the history off; with `erase` the whole database is deleted. */
export async function disableHistory(erase: boolean): Promise<void> {
  writeConsent(false)
  if (erase) await eraseDatabase()
  if (db) { try { db.close() } catch { } db = null }
  useHistory.setState({ consent: false, mode: 'off', reason: '', stored: [] })
}

/** Store one summary in IndexedDB; on failure switch to memory mode. */
async function persist(x: SessionSummary, now: number): Promise<boolean> {
  if (!db) return false
  try {
    await tx('readwrite', (s, m) => { s.put(x); m.put(counter, 'counter') })
    await refresh(now)
    return true
  } catch (e) {
    degrade(e)
    return false
  }
}

/** Add a finished analysis: always to this tab's memory, and to IndexedDB when the history is on. */
export async function recordSession(input: SessionInput, now = Date.now()): Promise<SessionSummary> {
  counter += 1
  const summary: SessionSummary = { ...input, id: randomId(), n: counter, createdAt: now }
  useHistory.setState(st => ({ memory: [summary, ...st.memory].slice(0, MAX_SESSIONS) }))
  const st = useHistory.getState()
  if (st.consent && st.mode === 'idb') await persist(summary, now)
  return summary
}

/** Save a summary that so far lives only in this tab. */
export async function saveSession(id: string, now = Date.now()): Promise<boolean> {
  const st = useHistory.getState()
  const x = st.memory.find(z => z.id === id)
  if (!x || !st.consent || st.mode !== 'idb') return false
  return persist(x, now)
}

/** Delete one summary from memory and, if present, from IndexedDB. */
export async function deleteSession(id: string): Promise<void> {
  useHistory.setState(st => ({ memory: st.memory.filter(x => x.id !== id), stored: st.stored.filter(x => x.id !== id) }))
  if (!db) return
  try { await tx('readwrite', s => { s.delete(id) }) } catch (e) { degrade(e) }
}

/** Delete every summary, stored and in memory; the consent setting stays as it is. */
export async function clearHistory(): Promise<void> {
  useHistory.setState({ memory: [], stored: [] })
  if (!db) return
  try { await tx('readwrite', s => { s.clear() }) } catch (e) { degrade(e) }
}

/** Every summary visible in this tab, newest first, without duplicates. */
export function allSessions(st: Pick<HistoryState, 'stored' | 'memory'>): ListedSession[] {
  const seen = new Set(st.stored.map(x => x.id))
  return [
    ...st.stored.map(x => ({ ...x, saved: true })),
    ...st.memory.filter(x => !seen.has(x.id)).map(x => ({ ...x, saved: false })),
  ].sort((a, b) => b.createdAt - a.createdAt)
}
