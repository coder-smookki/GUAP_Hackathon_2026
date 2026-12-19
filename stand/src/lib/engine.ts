'use client'
/**
 * Playback engine of the installation, ported from the original main.js.
 * Time comes only from audio.currentTime of the single audio element. The animation loop draws
 * the scene, the curves, the EEG traces and the readings straight into the DOM; React renders
 * the controls from the store, and every control change is committed synchronously with flushSync
 * so that drawing right after it sees the new layout.
 *
 * Sources are explicit kinds: 'real' (index 0), 'synthetic' (1) and 'upload' (2, the visitor's
 * own file analysed in the worker). The kind decides the trace scale, the timeline events, the
 * sleep stages (synthetic only), the use of theta (synthetic only) and the audio layers. Static
 * parts of every canvas (grid, labels, whole-record curves, the envelope timeline) are cached in
 * offscreen canvases until the record, the canvas size or the theme changes; each frame draws
 * only the cursor, the moving EEG window and the readings. Colours come from CSS custom
 * properties and are re-read on the 'priliv:prefs' event.
 */
import { flushSync } from 'react-dom'
import { AUDIO_URLS } from '@/generated/manifest'
import { clamp, clock, fmt } from './format'
import { translate, usePrefs } from './i18n'
import { dict } from './i18n/lab'
import { icHtml } from './icons'
import { setStand, useStand, type StandState } from './store'
import { SCENE_PALETTE, createTide, tideFallback, type Draw } from './tide'
import { SOURCE_KINDS, type SceneData, type Signal, type SourceKind } from './types'

const $ = (id: string) => document.getElementById(id)
const sep = icHtml('dot', 'sep')
const tracks: Record<string, string> = { ...AUDIO_URLS }
const UPLOAD_TRACKS = ['upload.wav', 'upload-a.wav', 'upload-b.wav']
/** Control events of the real record: the jury check tones of media.EVENT_TIMES. */
const REAL_EVENTS = [4, 15, 26]

/** Translate a key of the lab dictionary in the current language. */
const tr = (key: string, vars?: Record<string, string | number>) => translate(dict, usePrefs.getState().lang, key, vars)

/** Canvas colours read from the CSS custom properties of the theme. */
interface Colors { a: string; b: string; grid: string; cursor: string; traces: string[]; label: string; track: string; trackDone: string; mark: string; ink: string; fg: string }
const FALLBACK: Colors = {
  a: '#66f3de', b: '#c5a1ff', grid: '#bacdea14', cursor: '#f1f7ff88', traces: ['#bddbff', '#97abf9', '#aae6ee', '#ccd1fb'],
  label: '#aebfd8', track: '#50637c', trackDone: '#63e4d4', mark: '#d7e1fb77', ink: '#09232c', fg: '#ffffff',
}
let colors: Colors = FALLBACK
let theme = 0

let sig: (Signal | null)[] = []
let s: Signal
let envelopes: Record<string, number[]> = {}
let au: HTMLAudioElement
let stage: HTMLCanvasElement
let glow: HTMLCanvasElement
let ocean: Draw
let source = 0, mode = 0, solo = 0, page = 0, x = 0, y = 0, frame = -1, ready = false, position = 0, raf = 0, serial = 0
let wave: ArrayLike<number> = []
let waveKey = ''
let prefersReduced = false
let initialized = false
let messageTimer = 0
let dragStart: [number, number, number, number] | null = null
let uploadUrls: string[] = []
let lastScale = ''
let preloadStarted = false

/** Commit a store change synchronously. */
function commit(patch: Partial<StandState>) {
  flushSync(() => setStand(patch))
}

/** Kind of a source index. */
const kindOf = (k: number): SourceKind => SOURCE_KINDS[k] ?? 'real'

/** Half-height of one trace row in uV for a record of a given source. */
function scaleOf(r: Signal, k: number) {
  return r.scale ?? (kindOf(k) === 'synthetic' ? 90 : 56)
}

/** Times of the control events drawn on the timeline: jury tones, stage changes, or none for an upload. */
function eventsOf(r: Signal, k: number): number[] {
  if (r.events) return r.events
  const kind = kindOf(k)
  if (kind === 'real') return REAL_EVENTS
  if (kind === 'synthetic') return r.segments.slice(1).map((z, i) => +((r.segments[i].end + z.start) / 2).toFixed(3))
  return []
}

/** Frame of the first maximum of a curve. */
function peakFrame(v: ArrayLike<number>) {
  let k = 0
  for (let i = 1; i < v.length; i++) if (v[i] > v[k]) k = i
  return k
}

/** Labelled timeline buttons of a source: event seconds, stage names, or the two peaks of an upload. */
export function marksOf(r: Signal | null | undefined, kind: SourceKind): [number, string][] {
  if (!r) return []
  if (kind === 'synthetic') return r.segments.map(z => [(z.start + z.end) / 2, z.label])
  if (kind === 'upload') return [[peakFrame(r.alpha) / 25, tr('mark.alpha')], [peakFrame(r.beta) / 25, tr('mark.beta')]]
  return eventsOf(r, 0).map(t => [t, t + ' ' + tr('sec')])
}

/** Read the theme colours from CSS custom properties, keeping fallbacks for missing ones. */
function readColors() {
  const cs = getComputedStyle(document.documentElement)
  const v = (name: string, fb: string) => cs.getPropertyValue(name).trim() || fb
  colors = {
    a: v('--a', FALLBACK.a), b: v('--b', FALLBACK.b), grid: v('--grid', FALLBACK.grid), cursor: v('--cursor', FALLBACK.cursor),
    traces: [1, 2, 3, 4].map((n, i) => v('--trace' + n, FALLBACK.traces[i])), label: v('--label', FALLBACK.label),
    track: v('--track', FALLBACK.track), trackDone: v('--track-done', FALLBACK.trackDone), mark: v('--mark', FALLBACK.mark),
    ink: v('--ink', FALLBACK.ink), fg: v('--fg', FALLBACK.fg),
  }
  theme++
}

/** Hex colour #rgb/#rrggbb as linear 0..1 RGB, or null. */
function rgb(col: string): number[] | null {
  const m = /^#([0-9a-f]{3}|[0-9a-f]{6}|[0-9a-f]{8})$/i.exec(col.trim())
  if (!m) return null
  let hex = m[1]
  if (hex.length === 3) hex = [...hex].map(ch => ch + ch).join('')
  return [0, 2, 4].map(i => parseInt(hex.slice(i, i + 2), 16) / 255)
}

/** Particle colours of the scene from the optional --scene1..4 theme variables; the original colours otherwise. */
function scenePalette() {
  const cs = getComputedStyle(document.documentElement)
  const cols = [1, 2, 3, 4].map((n, i) => rgb(cs.getPropertyValue('--scene' + n)) ?? SCENE_PALETTE[i])
  ocean?.setPalette?.(cols)
}

/** Reduced motion from the html data-motion attribute, falling back to the system setting. */
function readMotion() {
  const m = document.documentElement.dataset.motion
  prefersReduced = m ? m === 'reduce' : matchMedia('(prefers-reduced-motion: reduce)').matches
}

/** Draw one line segment. */
function seg(ctx: CanvasRenderingContext2D, x0: number, y0: number, x1: number, y1: number, col: string, width = 1) {
  ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.lineWidth = width; ctx.strokeStyle = col; ctx.stroke()
}

/** Draw the shared time cursor and, if given, the point on a curve. */
function cursor(ctx: CanvasRenderingContext2D, X: number, h: number, Y?: number, color?: string) {
  seg(ctx, X, 0, X, h, colors.cursor)
  if (Y != null) { ctx.beginPath(); ctx.arc(X, Y, 3.8, 0, 7); ctx.fillStyle = color!; ctx.fill(); ctx.strokeStyle = colors.ink; ctx.stroke() }
}

/** Offscreen copy of the static part of one canvas. */
interface Layer { key: string; c: HTMLCanvasElement }
const layers = new WeakMap<HTMLCanvasElement, Layer[]>()

/**
 * Size a canvas to its CSS box and return its 2D context with the static layers drawn.
 * Each layer is rebuilt only when its key, the canvas size or the theme changes.
 */
function cached(c: HTMLCanvasElement, parts: [string, (ctx: CanvasRenderingContext2D, w: number, h: number) => void][]) {
  const rect = c.getBoundingClientRect(), d = Math.min(devicePixelRatio, 2)
  const W = Math.round(rect.width * d), H = Math.round(rect.height * d)
  if (!W || !H) return null
  const w = W / d, h = H / d
  if (c.width !== W || c.height !== H) { c.width = W; c.height = H }
  const list = layers.get(c) ?? []
  const ctx = c.getContext('2d')!
  ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.clearRect(0, 0, W, H)
  parts.forEach(([key, draw], n) => {
    const full = key + '|' + W + 'x' + H + '|' + theme
    let L = list[n]
    if (!L || L.key !== full) {
      const off = L?.c ?? document.createElement('canvas')
      off.width = W; off.height = H
      const o = off.getContext('2d')!
      o.setTransform(d, 0, 0, d, 0, 0); o.clearRect(0, 0, w, h); draw(o, w, h)
      L = list[n] = { key: full, c: off }
    }
    ctx.drawImage(L.c, 0, 0)
  })
  layers.set(c, list)
  ctx.setTransform(d, 0, 0, d, 0, 0)
  return { ctx, w, h }
}

/** Largest value of a curve, cached per array; never zero, so flat or empty curves do not divide by zero. */
const maxima = new WeakMap<object, number>()
function maxOf(values: ArrayLike<number>) {
  let m = maxima.get(values as object)
  if (m === undefined) {
    m = 0
    for (let i = 0; i < values.length; i++) if (values[i] > m) m = values[i]
    if (!(m > 0) || !Number.isFinite(m)) m = 1
    maxima.set(values as object, m)
  }
  return m
}

/** Draw a 2 s window of four or all ten EEG channels around time t. */
function traces(el: HTMLCanvasElement | null, time: number, all = false) {
  if (!el) return
  const ids = all ? s.channels.map((_, i) => i) : [0, 3, 7, 9]
  const L = 37, peak = scaleOf(s, source)
  const r = cached(el, [[s.id + '|' + ids.join(',') + '|' + s.channels.join(','), (ctx, w, h) => {
    const row = h / ids.length, W = w - L - 2
    for (let k = 0; k <= 8; k++) seg(ctx, L + k * W / 8, 0, L + k * W / 8, h, colors.grid)
    ctx.font = '12px Arial'
    ids.forEach((id, i) => { const mid = (i + .5) * row; ctx.fillStyle = colors.label; ctx.fillText(s.channels[id], 0, mid + 4); seg(ctx, L, mid, w, mid, colors.grid) })
  }]])
  if (!r) return
  const { ctx, w, h } = r, n = s.raw[0].length
  const row = h / ids.length, W = w - L - 2, start = clamp(Math.round(time * 125) - 125, 0, n - 250)
  ids.forEach((id, i) => {
    const mid = (i + .5) * row, values = s.raw[id]
    ctx.beginPath()
    for (let j = 0; j < 250; j++) ctx.lineTo(L + W * j / 249, mid - row * .5 * values[start + j] / peak)
    ctx.strokeStyle = colors.traces[i % 4]; ctx.lineWidth = 1.23; ctx.stroke()
  })
  cursor(ctx, L + W * clamp((time * 125 - start) / 249, 0, 1), h)
  const scale = $('rawScale')
  if (scale && !all) {
    const txt = fmt(start / 125, 1) + '-' + fmt((start + 250) / 125, 1) + ' ' + tr('sec') + sep + '±' + peak + ' ' + tr('uv')
    if (txt !== lastScale) { scale.innerHTML = txt; lastScale = txt }
  }
}

/** Fill colour of a curve: the line colour at a reduced opacity (hex colours with or without alpha). */
function fade(col: string, alpha: number) {
  const m = /^#([0-9a-f]{3,8})$/i.exec(col.trim())
  if (!m) return col
  let hex = m[1]
  if (hex.length <= 4) hex = [...hex].map(ch => ch + ch).join('')
  const n = (i: number) => parseInt(hex.slice(i, i + 2), 16)
  const a0 = hex.length === 8 ? n(6) / 255 : 1
  return `rgba(${n(0)},${n(2)},${n(4)},${(a0 * alpha).toFixed(3)})`
}

/** Draw a whole-record power curve with the cursor at frame idx. */
function plot(c: HTMLCanvasElement | null, values: number[], idx: number, col: string, name: string) {
  if (!c) return
  const max = maxOf(values), n = Math.max(2, values.length)
  const r = cached(c, [[s.id + '|' + name + '|' + col, (ctx, w, h) => {
    const H = h - 10, W = w - 8, X = (i: number) => 4 + W * i / (n - 1), Y = (v: number) => h - 5 - v * H / max
    for (let k = 1; k < 5; k++) seg(ctx, w * k / 5, 0, w * k / 5, h, colors.grid)
    ctx.beginPath()
    for (let i = 0; i < values.length; i++) ctx.lineTo(X(i), Y(values[i]))
    ctx.strokeStyle = col; ctx.lineWidth = 1.65; ctx.lineJoin = 'round'; ctx.stroke()
    ctx.lineTo(w - 4, h); ctx.lineTo(4, h)
    const grd = ctx.createLinearGradient(0, 0, 0, h); grd.addColorStop(0, fade(col, .28)); grd.addColorStop(1, fade(col, .01)); ctx.fillStyle = grd; ctx.fill()
  }]])
  if (!r) return
  const { ctx, w, h } = r, X = 4 + (w - 8) * idx / (n - 1), Y = h - 5 - (values[idx] ?? 0) * (h - 10) / max
  cursor(ctx, X, h, Y, col)
}

/**
 * Device-pixel size of the timeline canvas reported by a ResizeObserver (device-pixel-content-box where
 * supported). It is used only when it agrees with the CSS box times devicePixelRatio within 1 px
 * (emulated pixel ratios report CSS pixels); otherwise the rounded CSS box is used.
 */
const barsSize = { w: 0, h: 0, observed: false }

/** Observe the timeline canvas so its bitmap matches the device pixels it covers exactly (no resampling). */
function observeBars(el: HTMLCanvasElement) {
  if (barsSize.observed || typeof ResizeObserver === 'undefined') return
  barsSize.observed = true
  const ro = new ResizeObserver(entries => {
    for (const e of entries) {
      const dp = (e as ResizeObserverEntry & { devicePixelContentBoxSize?: ReadonlyArray<ResizeObserverSize> }).devicePixelContentBoxSize
      if (dp && dp[0]) { barsSize.w = dp[0].inlineSize; barsSize.h = dp[0].blockSize }
      else { const r = el.getBoundingClientRect(); barsSize.w = Math.round(r.width * devicePixelRatio); barsSize.h = Math.round(r.height * devicePixelRatio) }
    }
    render(true)
  })
  try { ro.observe(el, { box: 'device-pixel-content-box' }) } catch { ro.observe(el) }
}

/** Geometry of the timeline in device pixels: bar pitch and width, bar count, and the last drawn state for checks. */
interface BarsGeometry { W: number; H: number; pitch: number; bar: number; count: number; marks: number[]; mark: number; head: number; headWidth: number; done: number }
let barsGeom: BarsGeometry | null = null

/**
 * Draw the sound envelope timeline with progress and event marks, entirely in device pixels:
 * every bar is a filled rectangle of the same integer width at an integer position, so bars do
 * not change width or brightness; only whole bars change colour (a bar is played when its centre
 * is at or before the playhead, as in the original main.js); the playhead is snapped to device
 * pixels; the envelope is the mix envelope of the source and does not change with play or solo.
 */
function bars(t: number) {
  const el = $('bars') as HTMLCanvasElement | null
  if (!el) return
  observeBars(el)
  const dpr = devicePixelRatio || 1, r = el.getBoundingClientRect()
  let W = Math.round(r.width * dpr), H = Math.round(r.height * dpr)
  if (barsSize.w && Math.abs(barsSize.w - r.width * dpr) <= 1 && Math.abs(barsSize.h - r.height * dpr) <= 1) { W = barsSize.w; H = barsSize.h }
  if (!W || !H) return
  if (el.width !== W || el.height !== H) { el.width = W; el.height = H }
  const events = eventsOf(s, source), dur = s.duration
  const pitch = Math.max(2, Math.round(4 * dpr)), bar = Math.max(1, Math.round(2 * dpr)), count = Math.floor((W - bar) / pitch) + 1
  const mark = Math.max(1, Math.round(dpr)), marks = events.map(v => Math.min(W - mark, Math.round(W * v / dur)))
  const draw = (col: string) => (o: CanvasRenderingContext2D) => {
    o.fillStyle = col
    for (let k = 0; k < count; k++) {
      const x = k * pitch, amp = wave[Math.floor((x + bar / 2) / W * wave.length)] || .015
      const hh = Math.min(Math.round(H * .83), Math.max(Math.round(3 * dpr), Math.round(amp * H * .98)))
      o.fillRect(x, Math.round((H - hh) / 2), bar, hh)
    }
    o.fillStyle = colors.mark
    const top = Math.round(4 * dpr), bottom = H - Math.round(3 * dpr)
    for (const x of marks) o.fillRect(x, top, mark, bottom - top)
  }
  const key = s.id + '|' + waveKey + '|' + events.join(',') + '|' + W + 'x' + H + '|' + theme
  const list = layers.get(el) ?? []
  ;['rest', 'done'].forEach((name, n) => {
    if (list[n]?.key === key + name) return
    const off = list[n]?.c ?? document.createElement('canvas')
    off.width = W; off.height = H
    const o = off.getContext('2d')!
    o.setTransform(1, 0, 0, 1, 0, 0); o.clearRect(0, 0, W, H)
    draw(n ? colors.trackDone : colors.track)(o)
    list[n] = { key: key + name, c: off }
  })
  layers.set(el, list)
  const progress = clamp(t / dur, 0, 1)
  const done = clamp(Math.floor((W * progress - bar / 2) / pitch) + 1, 0, count)
  const ctx = el.getContext('2d')!
  ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.clearRect(0, 0, W, H)
  ctx.drawImage(list[0].c, 0, 0)
  const clip = done ? (done - 1) * pitch + bar : 0
  if (clip > 0) ctx.drawImage(list[1].c, 0, 0, clip, H, 0, 0, clip, H)
  const headWidth = Math.max(2, Math.round(2 * dpr)), head = clamp(Math.round(W * progress) - (headWidth >> 1), 0, W - headWidth)
  ctx.fillStyle = colors.fg
  ctx.fillRect(head, 0, headWidth, H)
  barsGeom = { W, H, pitch, bar, count, marks, mark, head, headWidth, done }
}

/** Write a text into an element only when it changed. */
function text(id: string, value: string) {
  const el = $(id)
  if (el && el.textContent !== value) el.textContent = value
}

/** Draw everything for the current audio time; skips work when the 25 Hz frame has not changed. */
let render = (force = false) => {
  if (page !== 0 || !s) return
  const t = ready ? au.currentTime : position
  const i = clamp(Math.floor(t * 25 + .00001), 0, s.alpha.length - 1)
  if (!force && i === frame) return
  frame = i
  const kind = kindOf(source)
  const a = (s.width[i] - 24) / 124, b = (s.contrast[i] - 80) / 175
  const seeker = $('seek') as HTMLInputElement | null
  text('time', clock(t))
  if (seeker) seeker.value = String(t)
  text('alpha', fmt(s.alpha[i])); text('beta', fmt(s.beta[i]))
  const sa = solo === 2 ? 0 : a, sb = solo === 1 ? 0 : b
  text('alphaShape', Math.round(sa * 100) + ' %'); text('alphaLevel', fmt(solo === 2 ? 0 : s.chord[i]))
  text('betaGlow', Math.round(sb * 100) + ' %'); text('betaLevel', fmt(solo === 1 ? 0 : s.brightness[i]))
  const label = $('stateLabel')
  if (kind === 'synthetic' && label) label.innerHTML = s.segments.filter(z => t >= z.start && t <= z.end).map(z => z.label).join(icHtml('arrowRight'))
  const span = (s.high ?? 0) - (s.low ?? 0)
  const theta = kind === 'synthetic' && span > 0 && Number.isFinite(s.theta[i]) ? (s.theta[i] - s.low!) / span : .5
  ocean(mode, prefersReduced ? 0 : i / 25, sa, sb, theta, x, y)
  if (glow.width !== Math.round(stage.clientWidth * .25) || glow.height !== Math.round(stage.clientHeight * .25)) { glow.width = Math.round(stage.clientWidth * .25); glow.height = Math.round(stage.clientHeight * .25) }
  const gc = glow.getContext('2d')!; gc.clearRect(0, 0, glow.width, glow.height); if (glow.width && glow.height) gc.drawImage(stage, 0, 0, glow.width, glow.height)
  traces($('traces') as HTMLCanvasElement | null, t)
  plot($('alphaGraph') as HTMLCanvasElement | null, s.alpha, i, colors.a, 'alpha')
  plot($('betaGraph') as HTMLCanvasElement | null, s.beta, i, colors.b, 'beta')
  bars(t)
  const all = $('allGraph') as HTMLCanvasElement | null
  if (all) traces(all, t, true)
}

/** Animation loop while the audio plays. */
function tick() { render(); if (!au.paused) raf = requestAnimationFrame(tick) }

/** Follow play and pause of the audio element. */
function playState() {
  const playing = !au.paused
  commit({ playing })
  cancelAnimationFrame(raf)
  if (playing) tick()
}

/** Show a short status message. */
function message(txt: string) {
  setStand({ message: txt }); clearTimeout(messageTimer)
  messageTimer = window.setTimeout(() => setStand({ message: '' }), 5000)
}

/** Start playback, from the beginning if the record has ended. */
function start() {
  if (!s) return
  if (au.ended || au.currentTime >= s.duration - .012) seek(0)
  au.play().catch((e: Error) => { if (e.name !== 'AbortError') message(tr('msg.audioFail')) })
}

/** Play or pause. */
function toggle() { if (!initialized) return; if (au.paused) start(); else au.pause() }

/** Move to time t in seconds. */
function seek(t: number) { if (!s) return; position = clamp(t, 0, s.duration); if (ready) au.currentTime = position; render(true) }

/** Load the full mix or a solo layer of the current source, keeping time t. */
function loadTrack(t: number, resume: boolean) {
  const current = ++serial
  ready = false; position = t
  const file = s.audio.replace('.wav', ['.wav', '-a.wav', '-b.wav'][solo])
  au.pause()
  au.onloadedmetadata = () => {
    if (serial !== current) return
    ready = true; au.currentTime = position
    if (Math.abs(au.duration - s.duration) > .01) message(tr('msg.length'))
    render(true)
  }
  au.src = tracks[file] || file
  au.load()
  if (resume) start()
  wave = envelopes[s.audio] || s.chord
  waveKey = s.audio
  render(true)
}

/** Prepare per-record values once: theta range for the synthetic scene. */
function prepare(r: Signal) {
  if (r.low === undefined || r.high === undefined) {
    let lo = Infinity, hi = -Infinity
    for (const v of r.theta ?? []) { if (v < lo) lo = v; if (v > hi) hi = v }
    r.low = Number.isFinite(lo) ? lo : 0; r.high = Number.isFinite(hi) ? hi : 0
  }
}

/** Source index of a numeric index or a kind; -1 when unknown. */
function indexOf(k: number | SourceKind) {
  return typeof k === 'number' ? (k >= 0 && k < SOURCE_KINDS.length ? k : -1) : SOURCE_KINDS.indexOf(k)
}

/**
 * Switch the source: 0 or 'real', 1 or 'synthetic', 2 or 'upload'. Time stays within the new
 * record unless at is given; playback continues if it was running and resume is not false.
 * Switching to an upload that does not exist yet opens the file panel instead.
 */
function changeSource(k: number | SourceKind, at?: number, resume?: boolean) {
  const idx = indexOf(k), next = idx >= 0 ? sig[idx] : null
  if (!next) { if (idx === 2) commit({ uploadOpen: true }); return }
  const playing = resume ?? !au.paused, t = at ?? Math.min(ready ? au.currentTime : position, next.duration - .04)
  source = idx; s = next; prepare(s)
  commit({ source: idx, sourceKind: kindOf(idx), sourceLabel: s.label, traceScale: scaleOf(s, idx) })
  loadTrack(t, playing)
}

/** Toggle a solo layer: 1 alpha chord, 2 beta harmonic; the same key returns the full mix. */
function isolate(k: number) {
  if (!initialized) return
  solo = solo === k ? 0 : k
  commit({ solo })
  const t = ready ? au.currentTime : position
  loadTrack(t, !au.paused || !!solo)
}

/** Apply the volume slider. */
function volume() {
  if (!au) return
  const v = +($('gain') as HTMLInputElement).value
  au.volume = v / 100; au.muted = !v
  setStand({ muted: !v })
}

/** Mute or restore the previous volume. */
function toggleSound() {
  const el = $('gain') as HTMLInputElement
  if (+el.value) { el.dataset.old = el.value; el.value = '0' } else el.value = el.dataset.old || '62'
  volume()
}

/** Choose the scene: 0 jellyfish, 1 wave, 2 orbit. */
function chooseMode(k: number) {
  mode = k; x = y = 0
  commit({ mode: k })
  render(true)
}

/** Hide or show the side panel with the graphs. */
function focused() {
  const on = document.body.classList.toggle('wide')
  commit({ wide: on })
  render(true)
}

/** Open a section: 0 installation, 1 algorithms, 2 error analysis. */
function navigate(k: number) {
  if (k) au?.pause()
  page = k
  const topic = useStand.getState().topic
  commit({ page: k, ...(k === 2 && topic > 1 ? { topic: 0 } : {}) })
  if (!k) render(true)
  window.scrollTo(0, 0)
}

/** Jump from the synthesis comparison to the synthetic EEG on the installation. */
function dream() {
  navigate(0); if (solo) isolate(solo); changeSource(1); seek(0); start()
}

/** Pause at the maximum of alpha (0) or beta (1). */
function peak(k: number) {
  if (!s) return
  au.pause()
  seek(peakFrame(k ? s.beta : s.alpha) / 25)
}

/** Seek from a pointer position on a band plot. */
function seekOnPlot(el: HTMLElement, clientX: number) {
  if (!s) return
  const rect = el.getBoundingClientRect()
  seek((clientX - rect.left - 4) / (rect.width - 8) * (s.duration - .04))
}

/** Start rotating the sculpture; pointer events before the engine is attached (data still loading) are ignored. */
function dragBegin(e: PointerEvent | React.PointerEvent) {
  if (!initialized) return
  dragStart = [e.clientX, e.clientY, x, y]; stage.setPointerCapture(e.pointerId)
}

/** Rotate the sculpture while dragging. */
function dragMove(e: PointerEvent | React.PointerEvent) {
  if (!initialized || !dragStart || !stage.hasPointerCapture(e.pointerId)) return
  x = clamp(dragStart[2] + (e.clientX - dragStart[0]) * .008, -2.8, 2.8); y = clamp(dragStart[3] + (e.clientY - dragStart[1]) * .006, -1, 1); render(true)
}

/** Return to the initial view angle. */
function dragReset() { if (!initialized) return; x = y = 0; render(true) }

/** Toggle fullscreen for the whole page. */
async function fullscreen() {
  try { if (document.fullscreenElement) await document.exitFullscreen(); else await document.documentElement.requestFullscreen() } catch { message(tr('msg.fullscreen')) }
}

/** Keyboard: space, arrows, Shift+arrows, 1-3 and Esc as in the original stand. */
function onKey(e: KeyboardEvent) {
  const dialog = $('dialog') as HTMLDialogElement | null, target = e.target as HTMLElement
  if (dialog?.open || e.altKey || e.ctrlKey || e.metaKey || ['INPUT', 'SELECT', 'TEXTAREA'].includes(target.tagName)) return
  if (['1', '2', '3'].includes(e.key)) navigate(+e.key - 1)
  if (page) return
  if (e.key === 'Escape' && document.body.classList.contains('wide')) focused()
  if (e.code === 'Space' && !(target.tagName === 'BUTTON' && target.matches(':focus-visible'))) { e.preventDefault(); toggle() }
  if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') { e.preventDefault(); seek(au.currentTime + (e.key === 'ArrowRight' ? 1 : -1) * (e.shiftKey ? .04 : 1)) }
}

/**
 * Download the remaining tracks in the background after the first track is playable, the solo
 * layers of the current source first, and keep in-memory copies for instant switching.
 */
function preloadTracks() {
  if (preloadStarted) return
  preloadStarted = true
  const first = s.audio.replace('.wav', '')
  const names = Object.keys(AUDIO_URLS).sort((p, q) => +!p.startsWith(first) - +!q.startsWith(first))
  const next = () => {
    const name = names.shift()
    if (!name) return
    if (tracks[name] !== AUDIO_URLS[name]) { next(); return }
    fetch(AUDIO_URLS[name], { priority: 'low' } as RequestInit).then(r => r.ok ? r.arrayBuffer() : Promise.reject(r.status))
      .then(b => { tracks[name] = URL.createObjectURL(new Blob([b], { type: 'audio/flac' })) })
      .catch(() => {})
      .finally(next)
  }
  next(); next()
}

/** Schedule the background preload when the browser is idle. */
function schedulePreload() {
  const go = () => preloadTracks()
  const w = window as Window & { requestIdleCallback?: (cb: () => void, o?: { timeout: number }) => number }
  if (w.requestIdleCallback) w.requestIdleCallback(go, { timeout: 2500 }); else setTimeout(go, 800)
}

/**
 * Install an analysed upload as source 2 and show it paused at 0 s: the previous sound stops,
 * the previous upload's Blob URLs are revoked once the audio element no longer uses them.
 */
function setUpload(next: Signal, env: Record<string, number[]>, blobs: Blob[], onAudio?: () => void) {
  au.pause()
  const old = uploadUrls
  uploadUrls = blobs.map(b => URL.createObjectURL(b))
  UPLOAD_TRACKS.forEach((name, i) => { tracks[name] = uploadUrls[i]; envelopes[name] = env[name] })
  sig[2] = next
  if (onAudio) {
    const check = () => { if (uploadUrls.includes(au.src)) { au.removeEventListener('canplay', check); onAudio() } }
    au.addEventListener('canplay', check)
  }
  changeSource(2, 0, false)
  old.forEach(u => URL.revokeObjectURL(u))
}

/** Remove the uploaded record: back to the real record if it was active, then free its Blob URLs. */
function clearUpload() {
  if (source === 2) changeSource(0, 0, false)
  uploadUrls.forEach(u => URL.revokeObjectURL(u))
  uploadUrls = []
  UPLOAD_TRACKS.forEach(name => { delete tracks[name]; delete envelopes[name] })
  sig.length = Math.min(sig.length, 2)
}

/** Stop the sound before a new file is analysed. */
function hush() { au?.pause() }

/** Re-read colours and motion after a language, theme or motion change; time and state are kept. */
function onPrefs() {
  readColors(); readMotion(); scenePalette(); lastScale = ''
  render(true)
}

/** Globals used by the Playwright checks of the original stand, so the same scripts test this build. */
function exposeForChecks() {
  const g = window as unknown as Record<string, unknown>
  const props: PropertyDescriptorMap = {
    au: { get: () => au, configurable: true }, stage: { get: () => stage, configurable: true },
    frame: { get: () => frame, configurable: true }, ready: { get: () => ready, configurable: true },
    source: { get: () => source, configurable: true }, sourceKind: { get: () => kindOf(source), configurable: true },
    solo: { get: () => solo, configurable: true },
    page: { get: () => page, configurable: true }, SIGNALS: { get: () => sig, configurable: true },
    WAVS: { get: () => tracks, configurable: true }, BARS: { get: () => barsGeom, configurable: true },
    topic: { get: () => useStand.getState().topic, set: (v: number) => setStand({ topic: v }), configurable: true },
    render: { get: () => render, set: (f: typeof render) => { render = f }, configurable: true },
  }
  Object.defineProperties(g, props)
  Object.assign(g, { $, seek, start, toggle, navigate, changeSource, isolate, chooseMode, focused })
}

/** Attach to the rendered DOM once the records and envelopes have loaded. */
function init(data: SceneData) {
  if (initialized) return
  initialized = true
  sig = data.signals; envelopes = data.envelopes; s = sig[0]!
  sig.forEach((r, k) => { if (r && !r.kind) r.kind = kindOf(k) })
  au = $('audio') as HTMLAudioElement; stage = $('sea') as HTMLCanvasElement; glow = $('glow') as HTMLCanvasElement
  readColors(); readMotion()
  try { ocean = createTide(stage) } catch (e) {
    const repl = stage.cloneNode() as HTMLCanvasElement
    stage.removeAttribute('id'); stage.style.display = 'none'; stage.after(repl); stage = repl
    stage.addEventListener('pointerdown', dragBegin); stage.addEventListener('pointermove', dragMove); stage.addEventListener('dblclick', dragReset)
    ocean = tideFallback(stage); console.warn(e)
  }
  scenePalette()
  au.onplay = playState; au.onpause = playState; au.onended = () => { playState(); render(true) }
  au.onerror = () => { if (au.getAttribute('src')) message(tr('msg.audioRead')) }
  au.onseeked = () => render(true)
  au.addEventListener('canplay', schedulePreload, { once: true })
  document.addEventListener('keydown', onKey)
  window.addEventListener('resize', () => render(true))
  window.addEventListener('priliv:prefs', onPrefs)
  document.addEventListener('visibilitychange', () => { if (document.hidden) au.pause() })
  exposeForChecks()
  volume()
  changeSource(0)
}

/** Current source record, or null before init. */
const current = () => (initialized ? s : null)

export const engine = {
  init, render: (force = false) => render(force), seek, start, toggle, changeSource, isolate, chooseMode, focused,
  navigate, dream, peak, seekOnPlot, dragBegin, dragMove, dragReset, fullscreen, volume, toggleSound,
  step: (d: number) => { if (initialized) seek(au.currentTime + d) },
  setUpload, clearUpload, hush, current, marksOf,
  /** Real record of the stand (for the sample CSV). */
  real: () => (initialized ? sig[0] : null),
}
