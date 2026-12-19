'use client'
/**
 * Generic inline-SVG chart primitives of the analytics pages, without a chart library.
 *
 * Every chart renders at the measured pixel width of its container, so text keeps its real
 * size on a phone and on a projector. Colours come only from CSS custom properties through
 * tone classes (`rx-t-a`, `rx-t-b`, ...) defined in research.css, and every series also
 * carries a pattern or a dash style, so identity never depends on colour alone. Each chart
 * has an accessible `<title>`/`<desc>` pair, axes with units and per-mark `<title>` tooltips.
 */
import { useEffect, useId, useRef, useState, type ReactNode, type RefObject } from 'react'

/** Colour role of a series; mapped to a CSS custom property by research.css. */
export type Tone = 'a' | 'b' | 'coral' | 'soft' | 'fg' | 'sky'
/** Secondary encoding of a filled mark. */
export type Fill = 'solid' | 'hatch' | 'dots' | 'outline'
/** Secondary encoding of a line. */
export type Dash = 'solid' | 'dash' | 'dot'

/** Series description shared by the charts and the legend. */
export interface SeriesStyle { label: string; tone: Tone; fill?: Fill; dash?: Dash }

/** Number formatter supplied by the caller (language aware). */
export type Fmt = (v: number) => string

const DASH: Record<Dash, string | undefined> = { solid: undefined, dash: '7 5', dot: '2 4' }

/** Linear scale from a domain to a pixel range. */
export function linear(d0: number, d1: number, r0: number, r1: number) {
  const k = d1 === d0 ? 0 : (r1 - r0) / (d1 - d0)
  return (v: number) => r0 + (v - d0) * k
}

/** Round tick values covering [min, max] with about `count` steps. */
export function niceTicks(min: number, max: number, count = 5): number[] {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return [0, 1]
  if (min === max) { const pad = Math.abs(min) * 0.1 || 1; min -= pad; max += pad }
  const raw = (max - min) / Math.max(1, count)
  const mag = Math.pow(10, Math.floor(Math.log10(raw)))
  const step = [1, 2, 5, 10].map(m => m * mag).find(s => s >= raw) ?? 10 * mag
  const start = Math.floor(min / step + 1e-9) * step
  const out: number[] = []
  for (let v = start; v <= max + step * 0.5 && out.length < 40; v += step) out.push(Math.round(v / step) * step)
  return out
}

/** Extent of finite values with optional forced inclusion of zero. */
export function extent(values: number[], withZero = false): [number, number] {
  const v = values.filter(Number.isFinite)
  if (!v.length) return [0, 1]
  let lo = Math.min(...v), hi = Math.max(...v)
  if (withZero) { lo = Math.min(lo, 0); hi = Math.max(hi, 0) }
  if (lo === hi) { const pad = Math.abs(lo) * 0.1 || 1; lo -= pad; hi += pad }
  return [lo, hi]
}

/** Quantile with linear interpolation of a sorted copy. */
export function quantile(values: number[], q: number): number {
  const v = values.filter(Number.isFinite).slice().sort((a, b) => a - b)
  if (!v.length) return NaN
  const pos = (v.length - 1) * q, lo = Math.floor(pos), hi = Math.ceil(pos)
  return v[lo] + (v[hi] - v[lo]) * (pos - lo)
}

/** Tick label: the value formatter with trailing fractional zeros removed (0,200 becomes 0,2). */
export const tickFmt = (fmt: Fmt) => (v: number) => fmt(v).replace(/([.,]\d*?)0+$/, '$1').replace(/[.,]$/, '')

/** Arithmetic mean of the finite values. */
export function mean(values: number[]): number {
  const v = values.filter(Number.isFinite)
  return v.length ? v.reduce((s, x) => s + x, 0) / v.length : NaN
}

/** Width of a container element, updated on resize; `fallback` before the first measurement. */
export function useWidth<T extends HTMLElement>(fallback = 640): [RefObject<T | null>, number] {
  const ref = useRef<T>(null)
  const [w, setW] = useState(fallback)
  useEffect(() => {
    const el = ref.current
    if (!el) return
    const update = () => { const next = Math.round(el.clientWidth); if (next > 0) setW(next) }
    update()
    const ro = new ResizeObserver(update)
    ro.observe(el)
    return () => ro.disconnect()
  }, [])
  return [ref, w]
}

/** Shared pattern definitions referenced by the `fill` encodings. */
function Patterns({ id }: { id: string }) {
  return (
    <defs>
      <pattern id={id + '-hatch'} width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
        <line x1="0" y1="0" x2="0" y2="6" className="rx-pat-line" />
      </pattern>
      <pattern id={id + '-dots'} width="6" height="6" patternUnits="userSpaceOnUse">
        <circle cx="3" cy="3" r="1.4" className="rx-pat-dot" />
      </pattern>
    </defs>
  )
}

/** Overlay that adds the secondary pattern of a filled mark on top of its tone fill. */
function PatternOverlay({ id, fill, x, y, width, height, rx = 3 }: { id: string; fill?: Fill; x: number; y: number; width: number; height: number; rx?: number }) {
  if (!fill || fill === 'solid' || fill === 'outline' || width <= 0 || height <= 0) return null
  return <rect x={x} y={y} width={width} height={height} rx={rx} fill={`url(#${id}-${fill})`} pointerEvents="none" />
}

/** Accessible SVG frame with a title and description. */
export function Frame({ title, desc, width, height, children, className = '' }: { title: string; desc: string; width: number; height: number; children: ReactNode; className?: string }) {
  const id = useId().replace(/:/g, '')
  return (
    <svg className={'rx-chart ' + className} width={width} height={height} viewBox={`0 0 ${width} ${height}`} role="img" aria-labelledby={`${id}-t ${id}-d`}>
      <title id={`${id}-t`}>{title}</title>
      <desc id={`${id}-d`}>{desc}</desc>
      {children}
    </svg>
  )
}

/** HTML legend with swatches that repeat the pattern or dash of each series. */
export function Legend({ series }: { series: SeriesStyle[] }) {
  if (series.length < 2) return null
  return (
    <ul className="rx-legend">
      {series.map((s, k) => (
        <li key={k} className={'rx-t-' + s.tone}>
          {s.dash
            ? <svg width="28" height="10" aria-hidden="true"><line x1="1" y1="5" x2="27" y2="5" className="rx-line" strokeDasharray={DASH[s.dash]} /></svg>
            : <i className={'rx-sw rx-sw-' + (s.fill ?? 'solid')} aria-hidden="true" />}
          {s.label}
        </li>
      ))}
    </ul>
  )
}

/** One row of a horizontal bar chart. */
export interface BarRow { id: string; label: string; values: (number | null)[]; note?: string }
/** Reference line drawn across a chart at a value. */
export interface RefLine { value: number; label: string; tone?: Tone }

/** Keyboard handler that activates a role="button" SVG group with Enter or Space. */
const keyAct = (fn: () => void) => (e: React.KeyboardEvent) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fn() } }

/**
 * Horizontal grouped bars: one row per category, one bar per series.
 * Negative values grow left of the zero line; `selected` outlines one row and `onSelect`
 * turns rows into buttons.
 */
export function BarsH({ title, desc, rows, series, fmt, unit, domain, refs = [], selected, onSelect }: {
  title: string; desc: string; rows: BarRow[]; series: SeriesStyle[]; fmt: Fmt; unit: string
  domain?: [number, number]; refs?: RefLine[]; selected?: string; onSelect?: (id: string) => void
}) {
  const [box, width] = useWidth<HTMLDivElement>()
  const id = useId().replace(/:/g, '')
  const all = rows.flatMap(r => r.values.filter((v): v is number => v != null && Number.isFinite(v)))
  const [lo, hi] = domain ?? extent([...all, ...refs.map(r => r.value)], true)
  const lw = Math.min(230, Math.max(92, width * 0.34))
  const valueW = 62, left = lw + 8, right = width - valueW
  const barH = series.length > 1 ? 13 : 18, gap = 3
  const rowH = series.length * (barH + gap) + 14
  const top = 24, height = top + rows.length * rowH + 24
  const x = linear(lo, hi, left, right)
  const ticks = niceTicks(lo, hi, width < 480 ? 3 : 5).filter(t => t >= lo - 1e-12 && t <= hi + 1e-12)
  return (
    <div ref={box} className="rx-box">
      <Frame title={title} desc={desc} width={width} height={height}>
        <Patterns id={id} />
        {ticks.map(t => <g key={t}><line x1={x(t)} x2={x(t)} y1={top - 6} y2={height - 22} className="rx-gl" /><text x={x(t)} y={height - 6} className="rx-tick" textAnchor="middle">{tickFmt(fmt)(t)}</text></g>)}
        <text x={right} y={12} className="rx-unit" textAnchor="end">{unit}</text>
        {lo < 0 && <line x1={x(0)} x2={x(0)} y1={top - 6} y2={height - 22} className="rx-zero" />}
        {rows.map((r, i) => {
          const y0 = top + i * rowH
          const sel = selected === r.id
          const body = (
            <>
              {sel && <rect x={2} y={y0 - 5} width={width - 4} height={rowH - 4} rx={8} className="rx-sel" />}
              <Label x={8} y={y0 + (rowH - 14) / 2} cls={'rx-label' + (sel ? ' on' : '')} text={r.label} n={lw / 8.4} title={r.label + (r.note ? ' - ' + r.note : '')} />
              {r.values.map((v, k) => {
                const s = series[k]
                const yy = y0 + k * (barH + gap)
                if (v == null || !Number.isFinite(v)) return <text key={k} x={x(0) + 4} y={yy + barH / 2} className="rx-val" dominantBaseline="middle">-</text>
                const xa = Math.min(x(0), x(v)), w = Math.max(1.5, Math.abs(x(v) - x(0)))
                return (
                  <g key={k} className={'rx-t-' + s.tone}>
                    <rect x={xa} y={yy} width={w} height={barH} rx={3} className={'rx-bar' + (s.fill === 'outline' ? ' rx-outline' : '')} />
                    <PatternOverlay id={id} fill={s.fill} x={xa} y={yy} width={w} height={barH} />
                    <text x={right + 6} y={yy + barH / 2} className="rx-val" dominantBaseline="middle">{fmt(v)}</text>
                    <title>{r.label} - {s.label}: {fmt(v)} {unit}</title>
                  </g>
                )
              })}
            </>
          )
          return onSelect
            ? <g key={r.id} className="rx-hit" role="button" tabIndex={0} aria-pressed={sel} aria-label={r.label} onClick={() => onSelect(r.id)} onKeyDown={keyAct(() => onSelect(r.id))}>
                <rect x={0} y={y0 - 5} width={width} height={rowH - 4} className="rx-hitbox" />{body}
              </g>
            : <g key={r.id}>{body}</g>
        })}
        {refs.map((r, k) => <g key={k} className={'rx-t-' + (r.tone ?? 'coral')}><line x1={x(r.value)} x2={x(r.value)} y1={top - 8} y2={height - 22} className="rx-ref" /><text x={x(r.value) + 4} y={top - 10} className="rx-reflabel">{r.label}</text></g>)}
      </Frame>
      <Legend series={series} />
    </div>
  )
}

/** One category of a vertical bar chart; `marks` replace the value label of a bar. */
export interface BarCol { id: string; label: string; values: (number | null)[]; marks?: (string | null)[] }

/** Vertical grouped bars with short category labels under the axis. */
export function BarsV({ title, desc, cols, series, fmt, unit, domain, refs = [], selected, onSelect, height = 240, showValues = true }: {
  title: string; desc: string; cols: BarCol[]; series: SeriesStyle[]; fmt: Fmt; unit: string; domain?: [number, number]
  refs?: RefLine[]; selected?: string; onSelect?: (id: string) => void; height?: number; showValues?: boolean
}) {
  const [box, width] = useWidth<HTMLDivElement>()
  const id = useId().replace(/:/g, '')
  const all = cols.flatMap(c => c.values.filter((v): v is number => v != null && Number.isFinite(v)))
  const [lo, hi] = domain ?? extent([...all, ...refs.map(r => r.value)], true)
  const left = 48, right = width - 8, top = 26, bottom = height - 40
  const y = linear(lo, hi, bottom, top)
  const band = (right - left) / Math.max(1, cols.length)
  const inner = Math.min(band * 0.82, series.length * 30)
  const bw = Math.max(3, inner / series.length - 2)
  const ticks = niceTicks(lo, hi, 4).filter(t => t >= lo - 1e-12 && t <= hi + 1e-12)
  const maxChars = Math.max(3, Math.floor(band / 7.4))
  const zero = y(Math.max(lo, Math.min(hi, 0)))
  return (
    <div ref={box} className="rx-box">
      <Frame title={title} desc={desc} width={width} height={height}>
        <Patterns id={id} />
        {ticks.map(t => <g key={t}><line x1={left} x2={right} y1={y(t)} y2={y(t)} className="rx-gl" /><text x={left - 6} y={y(t)} className="rx-tick" textAnchor="end" dominantBaseline="middle">{tickFmt(fmt)(t)}</text></g>)}
        <text x={4} y={12} className="rx-unit">{unit}</text>
        <line x1={left} x2={right} y1={zero} y2={zero} className="rx-zero" />
        {cols.map((c, i) => {
          const cx = left + band * (i + 0.5)
          const sel = selected === c.id
          const body = (
            <>
              {sel && <rect x={cx - band / 2 + 1} y={top - 18} width={band - 2} height={bottom - top + 42} rx={6} className="rx-sel" />}
              {c.values.map((v, k) => {
                const s = series[k]
                const bx = cx - inner / 2 + k * (bw + 2)
                if (v == null || !Number.isFinite(v)) return <text key={k} x={bx + bw / 2} y={zero - 4} className="rx-val small" textAnchor="middle">-</text>
                const ya = Math.min(zero, y(v)), h = Math.max(1.5, Math.abs(y(v) - zero))
                return (
                  <g key={k} className={'rx-t-' + s.tone}>
                    <rect x={bx} y={ya} width={bw} height={h} rx={2} className={'rx-bar' + (s.fill === 'outline' ? ' rx-outline' : '')} />
                    <PatternOverlay id={id} fill={s.fill} x={bx} y={ya} width={bw} height={h} rx={2} />
                    {showValues && bw >= 15 && <text x={bx + bw / 2} y={v >= 0 ? ya - 4 : ya + h + 12} className="rx-val small" textAnchor="middle">{c.marks?.[k] ?? fmt(v)}</text>}
                    <title>{c.label} - {s.label}: {c.marks?.[k] ?? fmt(v)} {unit}</title>
                  </g>
                )
              })}
              <text x={cx} y={bottom + 17} className={'rx-tick' + (sel ? ' on' : '')} textAnchor="middle">{clip(c.label, maxChars)}<title>{c.label}</title></text>
            </>
          )
          return onSelect
            ? <g key={c.id} className="rx-hit" role="button" tabIndex={0} aria-pressed={sel} aria-label={c.label} onClick={() => onSelect(c.id)} onKeyDown={keyAct(() => onSelect(c.id))}>
                <rect x={cx - band / 2} y={top} width={band} height={bottom - top + 24} className="rx-hitbox" />{body}
              </g>
            : <g key={c.id}>{body}</g>
        })}
        {refs.map((r, k) => <g key={k} className={'rx-t-' + (r.tone ?? 'coral')}><line x1={left} x2={right} y1={y(r.value)} y2={y(r.value)} className="rx-ref" /><text x={right} y={y(r.value) - 5} className="rx-reflabel" textAnchor="end">{r.label}</text></g>)}
      </Frame>
      <Legend series={series} />
    </div>
  )
}

/** One group of a strip plot; `marker` highlights one value such as the fixed seed. */
export interface StripGroup { id: string; label: string; values: number[]; tone: Tone; marker?: { value: number; label: string } }

/**
 * Distribution strips: every value as a dot with deterministic jitter, the interquartile box,
 * the median line and the mean diamond; optional thresholds and one highlighted value per group.
 */
export function Strip({ title, desc, groups, fmt, unit, domain, refs = [] }: {
  title: string; desc: string; groups: StripGroup[]; fmt: Fmt; unit: string; domain?: [number, number]; refs?: RefLine[]
}) {
  const [box, width] = useWidth<HTMLDivElement>()
  const all = groups.flatMap(g => [...g.values, ...(g.marker ? [g.marker.value] : [])])
  const [lo, hi] = domain ?? (() => { const [a, b] = extent([...all, ...refs.map(r => r.value)]); const pad = (b - a) * 0.05; return [a - pad, b + pad] as [number, number] })()
  const lw = Math.min(170, Math.max(92, width * 0.26))
  const left = lw + 12, right = width - 16, rowH = 64, top = 34
  const height = top + groups.length * rowH + 24
  const x = linear(lo, hi, left, right)
  const ticks = niceTicks(lo, hi, width < 480 ? 3 : 5).filter(t => t >= lo - 1e-12 && t <= hi + 1e-12)
  return (
    <div ref={box} className="rx-box">
      <Frame title={title} desc={desc} width={width} height={height}>
        {ticks.map(t => <g key={t}><line x1={x(t)} x2={x(t)} y1={top - 6} y2={height - 22} className="rx-gl" /><text x={x(t)} y={height - 6} className="rx-tick" textAnchor="middle">{tickFmt(fmt)(t)}</text></g>)}
        <text x={right} y={12} className="rx-unit" textAnchor="end">{unit}</text>
        {groups.map((g, i) => {
          const cy = top + i * rowH + rowH / 2 - 8
          const q1 = quantile(g.values, 0.25), q2 = quantile(g.values, 0.5), q3 = quantile(g.values, 0.75), m = mean(g.values)
          return (
            <g key={g.id} className={'rx-t-' + g.tone}>
              <Label x={8} y={cy - 6} cls="rx-label" text={g.label} n={lw / 8.4} />
              <text x={8} y={cy + 17} className="rx-tick" dominantBaseline="middle">n = {g.values.length}</text>
              {Number.isFinite(q1) && <rect x={x(q1)} y={cy - 13} width={Math.max(1, x(q3) - x(q1))} height={26} rx={4} className="rx-iqr"><title>{g.label}: Q1 {fmt(q1)}, Q3 {fmt(q3)}</title></rect>}
              {g.values.map((v, k) => <circle key={k} cx={x(v)} cy={cy + jitter(k) * 9} r={3.2} className="rx-dot"><title>{g.label}: {fmt(v)} {unit}</title></circle>)}
              {Number.isFinite(q2) && <line x1={x(q2)} x2={x(q2)} y1={cy - 16} y2={cy + 16} className="rx-median"><title>{g.label}: Me {fmt(q2)}</title></line>}
              {Number.isFinite(m) && <path d={`M${x(m)} ${cy - 25}l5 5-5 5-5-5z`} className="rx-mean"><title>{g.label}: M {fmt(m)}</title></path>}
              {g.marker && Number.isFinite(g.marker.value) && <g><circle cx={x(g.marker.value)} cy={cy} r={7} className="rx-marker" /><text x={x(g.marker.value)} y={cy + 27} className="rx-val small" textAnchor="middle">{g.marker.label}</text><title>{g.marker.label}: {fmt(g.marker.value)} {unit}</title></g>}
            </g>
          )
        })}
        {refs.map((r, k) => <g key={k} className={'rx-t-' + (r.tone ?? 'coral')}><line x1={x(r.value)} x2={x(r.value)} y1={top - 12} y2={height - 22} className="rx-ref" /><text x={x(r.value) + 4} y={top - 16} className="rx-reflabel">{r.label}</text></g>)}
      </Frame>
    </div>
  )
}

/** One line series: points in data units and an optional marker on every point. */
export interface LineSeries extends SeriesStyle { points: [number, number][]; markers?: boolean }
/** Free-standing point, e.g. a prediction or the truth at a horizon. */
export interface Mark { x: number; y: number; tone: Tone; shape: 'circle' | 'square' | 'diamond' | 'ring'; label: string }
/** Shaded interval along the x axis. */
export interface XBand { x0: number; x1: number; label: string; tone: Tone }

/**
 * Line chart with axes and units, vertical reference lines, shaded x bands, free markers
 * and a crosshair that reports the pointer position in data units through `onHover`.
 */
export function Lines({ title, desc, series, fmtX, fmtY, unitX, unitY, domainX, domainY, vlines = [], bands = [], marks = [], height = 260, hover, onHover, legend = true }: {
  title: string; desc: string; series: LineSeries[]; fmtX: Fmt; fmtY: Fmt; unitX: string; unitY: string
  domainX?: [number, number]; domainY?: [number, number]; vlines?: RefLine[]; bands?: XBand[]; marks?: Mark[]; height?: number
  hover?: number | null; onHover?: (x: number | null) => void; legend?: boolean
}) {
  const [box, width] = useWidth<HTMLDivElement>()
  const xs = series.flatMap(s => s.points.map(p => p[0])).concat(marks.map(m => m.x))
  const ys = series.flatMap(s => s.points.map(p => p[1])).concat(marks.map(m => m.y))
  const [x0, x1] = domainX ?? extent(xs)
  const [y0, y1] = domainY ?? (() => { const [a, b] = extent(ys); const pad = (b - a) * 0.08; return [a - pad, b + pad] as [number, number] })()
  const left = 52, right = width - 14, top = 28, bottom = height - 36
  const X = linear(x0, x1, left, right), Y = linear(y0, y1, bottom, top)
  const tx = niceTicks(x0, x1, width < 480 ? 4 : 8).filter(t => t >= x0 - 1e-9 && t <= x1 + 1e-9)
  const ty = niceTicks(y0, y1, 4).filter(t => t >= y0 - 1e-9 && t <= y1 + 1e-9)
  const move = (e: React.PointerEvent<SVGRectElement>) => {
    if (!onHover) return
    const r = (e.currentTarget.ownerSVGElement as SVGSVGElement).getBoundingClientRect()
    onHover(Math.max(x0, Math.min(x1, x0 + (e.clientX - r.left - left) / (right - left) * (x1 - x0))))
  }
  return (
    <div ref={box} className="rx-box">
      <Frame title={title} desc={desc} width={width} height={height}>
        {bands.map((b, k) => <g key={k} className={'rx-t-' + b.tone}><rect x={X(b.x0)} y={top} width={Math.max(0, X(b.x1) - X(b.x0))} height={bottom - top} className="rx-band" /><text x={(X(b.x0) + X(b.x1)) / 2} y={top - 8} className="rx-bandlabel" textAnchor="middle">{b.label}</text></g>)}
        {ty.map(t => <g key={'y' + t}><line x1={left} x2={right} y1={Y(t)} y2={Y(t)} className="rx-gl" /><text x={left - 6} y={Y(t)} className="rx-tick" textAnchor="end" dominantBaseline="middle">{tickFmt(fmtY)(t)}</text></g>)}
        {tx.map(t => <text key={'x' + t} x={X(t)} y={bottom + 17} className="rx-tick" textAnchor="middle">{tickFmt(fmtX)(t)}</text>)}
        <line x1={left} x2={right} y1={bottom} y2={bottom} className="rx-axis" />
        <text x={4} y={12} className="rx-unit">{unitY}</text>
        <text x={right} y={height - 3} className="rx-unit" textAnchor="end">{unitX}</text>
        {vlines.map((v, k) => <g key={k} className={'rx-t-' + (v.tone ?? 'soft')}><line x1={X(v.value)} x2={X(v.value)} y1={top - 4} y2={bottom} className="rx-ref" /><text x={X(v.value) + (X(v.value) > right - 70 ? -4 : 4)} y={top + 24} className="rx-reflabel" textAnchor={X(v.value) > right - 70 ? 'end' : 'start'}>{v.label}</text></g>)}
        {series.map((s, k) => (
          <g key={k} className={'rx-t-' + s.tone}>
            <path d={s.points.map((p, i) => (i ? 'L' : 'M') + X(p[0]).toFixed(1) + ' ' + Y(p[1]).toFixed(1)).join('')} className="rx-line" strokeDasharray={s.dash ? DASH[s.dash] : undefined} />
            {s.markers && s.points.map((p, i) => <circle key={i} cx={X(p[0])} cy={Y(p[1])} r={3.8} className="rx-pt"><title>{s.label}: {fmtX(p[0])} {unitX}, {fmtY(p[1])} {unitY}</title></circle>)}
          </g>
        ))}
        {marks.map((m, k) => <g key={'m' + k} className={'rx-t-' + m.tone}><MarkShape shape={m.shape} x={X(m.x)} y={Y(m.y)} /><title>{m.label}: {fmtY(m.y)} {unitY}</title></g>)}
        {hover != null && Number.isFinite(hover) && <line x1={X(hover)} x2={X(hover)} y1={top} y2={bottom} className="rx-cross" />}
        {hover != null && series.map((s, k) => { const p = nearest(s.points, hover); return p ? <circle key={'h' + k} cx={X(p[0])} cy={Y(p[1])} r={4.6} className={'rx-hpt rx-t-' + s.tone} /> : null })}
        {onHover && <rect x={left} y={top} width={Math.max(0, right - left)} height={Math.max(0, bottom - top)} className="rx-hitbox rx-crosshair" onPointerMove={move} onPointerDown={move} />}
      </Frame>
      {legend && <Legend series={series} />}
    </div>
  )
}

/** Marker shape for free points. */
function MarkShape({ shape, x, y }: { shape: Mark['shape']; x: number; y: number }) {
  if (shape === 'square') return <rect x={x - 5} y={y - 5} width={10} height={10} rx={1.5} className="rx-mk" />
  if (shape === 'diamond') return <path d={`M${x} ${y - 7}l7 7-7 7-7-7z`} className="rx-mk" />
  if (shape === 'ring') return <circle cx={x} cy={y} r={6.5} className="rx-mk rx-ring" />
  return <circle cx={x} cy={y} r={5.5} className="rx-mk" />
}

/** Point of a series nearest to x. */
export function nearest(points: [number, number][], x: number): [number, number] | null {
  let best: [number, number] | null = null, d = Infinity
  for (const p of points) { const e = Math.abs(p[0] - x); if (e < d) { d = e; best = p } }
  return best
}

/** One point of a scatter chart; `shape` adds a second encoding beside the tone. */
export interface ScatterPoint { id: string; x: number; y: number; tone: Tone; label: string; shape?: Mark['shape'] }

/**
 * Scatter chart. With `diagonal` both axes share one domain and the y = x line is drawn,
 * for two measures of the same unit; otherwise each axis has its own domain.
 */
export function Scatter({ title, desc, points, fmt, fmtY, unitX, unitY, domain, domainY, height = 300, selected, onSelect, diagonal = true }: {
  title: string; desc: string; points: ScatterPoint[]; fmt: Fmt; fmtY?: Fmt; unitX: string; unitY: string; domain?: [number, number]; domainY?: [number, number]
  height?: number; selected?: string; onSelect?: (id: string) => void; diagonal?: boolean
}) {
  const [box, width] = useWidth<HTMLDivElement>()
  const padded = (v: number[]): [number, number] => { const [a, b] = extent(v); const pad = (b - a) * 0.06; return [a - pad, b + pad] }
  const [lo, hi] = domain ?? padded(diagonal ? points.flatMap(p => [p.x, p.y]) : points.map(p => p.x))
  const [ylo, yhi] = diagonal ? [lo, hi] : domainY ?? padded(points.map(p => p.y))
  const fy = fmtY ?? fmt
  const size = diagonal ? Math.min(width, height + 70) : width
  const left = 52, right = size - 14, top = 22, bottom = height - 38
  const X = linear(lo, hi, left, right), Y = linear(ylo, yhi, bottom, top)
  const tx = niceTicks(lo, hi, width < 480 ? 3 : 5).filter(v => v >= lo - 1e-12 && v <= hi + 1e-12)
  const ty = niceTicks(ylo, yhi, 4).filter(v => v >= ylo - 1e-12 && v <= yhi + 1e-12)
  return (
    <div ref={box} className="rx-box">
      <Frame title={title} desc={desc} width={size} height={height}>
        {ty.map(v => <g key={'y' + v}><line x1={left} x2={right} y1={Y(v)} y2={Y(v)} className="rx-gl" /><text x={left - 6} y={Y(v)} className="rx-tick" textAnchor="end" dominantBaseline="middle">{tickFmt(fy)(v)}</text></g>)}
        {tx.map(v => <g key={'x' + v}><line x1={X(v)} x2={X(v)} y1={top} y2={bottom} className="rx-gl" /><text x={X(v)} y={bottom + 17} className="rx-tick" textAnchor="middle">{tickFmt(fmt)(v)}</text></g>)}
        {diagonal && <><line x1={X(lo)} y1={Y(lo)} x2={X(hi)} y2={Y(hi)} className="rx-diag" /><text x={X(hi) - 4} y={Y(hi) + 16} className="rx-reflabel" textAnchor="end">y = x</text></>}
        <text x={4} y={12} className="rx-unit">{unitY}</text>
        <text x={right} y={height - 3} className="rx-unit" textAnchor="end">{unitX}</text>
        {points.map(p => (
          <g key={p.id} className={'rx-t-' + p.tone + (onSelect ? ' rx-hit' : '')} role={onSelect ? 'button' : undefined} tabIndex={onSelect ? 0 : undefined} aria-label={onSelect ? p.label : undefined}
            aria-pressed={onSelect ? selected === p.id : undefined} onClick={onSelect ? () => onSelect(p.id) : undefined} onKeyDown={onSelect ? keyAct(() => onSelect(p.id)) : undefined}>
            <MarkShape shape={p.shape ?? 'circle'} x={X(p.x)} y={Y(p.y)} />
            {selected === p.id && <circle cx={X(p.x)} cy={Y(p.y)} r={11} className="rx-marker" />}
            <title>{p.label}: {fmt(p.x)} {unitX} / {fy(p.y)} {unitY}</title>
          </g>
        ))}
      </Frame>
    </div>
  )
}

/**
 * Matrix heat map with value labels. `diverging` centres the colour on zero with two tones;
 * otherwise the strength of one tone follows the value. Cells become buttons with `onCell`.
 */
export function Heatmap({ title, desc, values, rows, cols, fmt, tone = 'a', diverging = false, domain, selected, onCell, cellLabel, maxCell = 56 }: {
  title: string; desc: string; values: number[][]; rows: string[]; cols: string[]; fmt: Fmt; tone?: Tone; diverging?: boolean
  domain?: [number, number]; selected?: [number, number] | null; onCell?: (i: number, j: number) => void; cellLabel?: (i: number, j: number, v: number) => string
  maxCell?: number
}) {
  const [box, width] = useWidth<HTMLDivElement>()
  const flat = values.flat().filter(Number.isFinite)
  const [lo, hi] = domain ?? (diverging ? (() => { const m = Math.max(...flat.map(Math.abs), 1e-12); return [-m, m] as [number, number] })() : extent(flat))
  const lw = 52
  const top = 24, cell = Math.max(13, Math.min(maxCell, (width - lw - 8) / Math.max(1, cols.length)))
  const w = lw + cell * cols.length + 4, height = top + cell * rows.length + 4
  const showText = cell >= 30
  return (
    <div ref={box} className="rx-box">
      <Frame title={title} desc={desc} width={Math.min(width, w)} height={height}>
        {cols.map((c, j) => <text key={j} x={lw + cell * (j + 0.5)} y={top - 8} className="rx-tick" textAnchor="middle">{clip(c, Math.max(3, cell / 6.8))}<title>{c}</title></text>)}
        {rows.map((r, i) => <text key={i} x={lw - 6} y={top + cell * (i + 0.5)} className="rx-tick" textAnchor="end" dominantBaseline="middle">{clip(r, lw / 6.8)}<title>{r}</title></text>)}
        {values.map((row, i) => row.map((v, j) => {
          const span = diverging ? Math.max(Math.abs(lo), Math.abs(hi)) : (hi - lo) || 1
          const strength = diverging ? Math.min(1, Math.abs(v) / span) : (v - lo) / span
          const t = diverging ? (v >= 0 ? tone : 'coral') : tone
          const sel = !!selected && selected[0] === i && selected[1] === j
          const label = cellLabel ? cellLabel(i, j, v) : `${rows[i]} - ${cols[j]}: ${fmt(v)}`
          const content = (
            <>
              <rect x={lw + cell * j + 1} y={top + cell * i + 1} width={cell - 2} height={cell - 2} rx={Math.min(6, cell / 5)} className="rx-cell" style={{ fillOpacity: 0.1 + 0.85 * Math.max(0, Math.min(1, strength)) }} />
              {sel && <rect x={lw + cell * j + 2} y={top + cell * i + 2} width={cell - 4} height={cell - 4} rx={Math.min(6, cell / 5)} className="rx-cellsel" />}
              {showText && <text x={lw + cell * (j + 0.5)} y={top + cell * (i + 0.5)} className="rx-cellval" textAnchor="middle" dominantBaseline="middle">{fmt(v)}</text>}
              <title>{label}</title>
            </>
          )
          return onCell
            ? <g key={i + '-' + j} className={'rx-hit rx-t-' + t} role="button" tabIndex={0} aria-label={label} aria-pressed={sel} onClick={() => onCell(i, j)} onKeyDown={keyAct(() => onCell(i, j))}>{content}</g>
            : <g key={i + '-' + j} className={'rx-t-' + t}>{content}</g>
        }))}
      </Frame>
    </div>
  )
}

/** Histogram of values in equal bins with optional reference lines. */
export function Histogram({ title, desc, values, bins = 12, fmt, unit, countUnit, domain, refs = [], tone = 'a' }: {
  title: string; desc: string; values: number[]; bins?: number; fmt: Fmt; unit: string; countUnit: string; domain?: [number, number]; refs?: RefLine[]; tone?: Tone
}) {
  const [lo, hi] = domain ?? extent([...values, ...refs.map(r => r.value)])
  const step = (hi - lo) / bins
  const counts = Array.from({ length: bins }, () => 0)
  for (const v of values) if (Number.isFinite(v)) counts[Math.min(bins - 1, Math.max(0, Math.floor((v - lo) / step)))]++
  const [box, width] = useWidth<HTMLDivElement>()
  const height = 220, left = 44, right = width - 12, top = 26, bottom = height - 36
  const X = linear(lo, hi, left, right), Y = linear(0, Math.max(1, ...counts), bottom, top)
  const tx = niceTicks(lo, hi, width < 480 ? 3 : 6).filter(t => t >= lo - 1e-12 && t <= hi + 1e-12)
  const ty = niceTicks(0, Math.max(1, ...counts), 3).filter(t => Number.isInteger(t))
  return (
    <div ref={box} className="rx-box">
      <Frame title={title} desc={desc} width={width} height={height}>
        {ty.map(t => <g key={t}><line x1={left} x2={right} y1={Y(t)} y2={Y(t)} className="rx-gl" /><text x={left - 6} y={Y(t)} className="rx-tick" textAnchor="end" dominantBaseline="middle">{t}</text></g>)}
        {tx.map(t => <text key={t} x={X(t)} y={bottom + 17} className="rx-tick" textAnchor="middle">{tickFmt(fmt)(t)}</text>)}
        <text x={4} y={12} className="rx-unit">{countUnit}</text>
        <text x={right} y={height - 3} className="rx-unit" textAnchor="end">{unit}</text>
        {counts.map((c, k) => <g key={k} className={'rx-t-' + tone}><rect x={X(lo + k * step) + 1} y={Y(c)} width={Math.max(1, X(lo + (k + 1) * step) - X(lo + k * step) - 2)} height={Math.max(0, bottom - Y(c))} rx={2} className="rx-bar" /><title>{fmt(lo + k * step)} - {fmt(lo + (k + 1) * step)} {unit}: {c}</title></g>)}
        <line x1={left} x2={right} y1={bottom} y2={bottom} className="rx-axis" />
        {refs.map((r, k) => <g key={k} className={'rx-t-' + (r.tone ?? 'coral')}><line x1={X(r.value)} x2={X(r.value)} y1={top - 6} y2={bottom} className="rx-ref" /><text x={X(r.value) + 4} y={top - 10} className="rx-reflabel">{r.label}</text></g>)}
      </Frame>
    </div>
  )
}

/** Deterministic jitter in [-1, 1] for the k-th dot, so the layout is stable between renders. */
function jitter(k: number): number {
  const s = Math.sin((k + 1) * 12.9898) * 43758.5453
  return (s - Math.floor(s)) * 2 - 1
}

/** Split a label into at most two lines of about `n` characters at word boundaries; the second line is clipped. */
function wrap2(text: string, n: number): [string, string] {
  const max = Math.max(4, Math.floor(n))
  if (text.length <= max) return [text, '']
  const cut = text.lastIndexOf(' ', max)
  const at = cut > max * 0.4 ? cut : max
  return [text.slice(0, at).trim(), clip(text.slice(at).trim(), max)]
}

/** Two-line SVG label: the first line at y - 8 when wrapped, else centred on y. */
function Label({ x, y, text, n, cls, title }: { x: number; y: number; text: string; n: number; cls: string; title?: string }) {
  const [a, b] = wrap2(text, n)
  return (
    <text x={x} y={b ? y - 8 : y} className={cls} dominantBaseline="middle">
      {a}{b && <tspan x={x} dy={16}>{b}</tspan>}<title>{title ?? text}</title>
    </text>
  )
}

/** Shorten a label to about `n` characters, marking the cut with a trailing dot. */
function clip(text: string, n: number): string {
  const max = Math.max(3, Math.floor(n))
  return text.length > max ? text.slice(0, max - 1) + '.' : text
}

/**
 * Stacked multichannel traces of one window with channel labels, a time axis in seconds and an
 * amplitude scale bar; every channel keeps the same µV scale so amplitudes stay comparable.
 */
export function Traces({ title, desc, channels, data, fs, unit, unitX, fmt, scale, height }: {
  title: string; desc: string; channels: string[]; data: number[][]; fs: number; unit: string; unitX: string; fmt: Fmt; scale?: number; height?: number
}) {
  const [box, width] = useWidth<HTMLDivElement>()
  const n = data.length
  const len = Math.max(...data.map(r => r.length), 1)
  const amp = scale ?? Math.max(1e-9, ...data.flatMap(r => r.map(v => Math.abs(v))).filter(Number.isFinite))
  const left = 52, right = width - 12, top = 10, rowH = 26, bottom = top + n * rowH
  const h = height ?? bottom + 34
  const X = linear(0, (len - 1) / fs, left, right)
  const tx = niceTicks(0, (len - 1) / fs, width < 480 ? 3 : 6).filter(t => t <= (len - 1) / fs + 1e-9)
  return (
    <div ref={box} className="rx-box">
      <Frame title={title} desc={desc} width={width} height={h}>
        {tx.map(t => <g key={t}><line x1={X(t)} x2={X(t)} y1={top} y2={bottom} className="rx-gl" /><text x={X(t)} y={bottom + 16} className="rx-tick" textAnchor="middle">{tickFmt(fmt)(t)}</text></g>)}
        {data.map((row, k) => {
          const mid = top + rowH * (k + 0.5)
          const d = row.map((v, i) => (i ? 'L' : 'M') + X(i / fs).toFixed(1) + ' ' + (mid - (v / amp) * rowH * 0.9).toFixed(1)).join('')
          return <g key={k} className={'rx-t-' + (['a', 'b', 'sky', 'soft'] as const)[k % 4]}><text x={left - 8} y={mid} className="rx-tick" textAnchor="end" dominantBaseline="middle">{channels[k] ?? k + 1}</text><path d={d} className="rx-line thin" /></g>
        })}
        <g className="rx-t-fg"><line x1={right - 2} x2={right - 2} y1={top + rowH * 0.5 - rowH * 0.9} y2={top + rowH * 0.5} className="rx-scale" /><text x={right - 6} y={top + 8} className="rx-unit" textAnchor="end">{fmt(amp)} {unit}</text></g>
        <text x={right} y={h - 3} className="rx-unit" textAnchor="end">{unitX}</text>
      </Frame>
    </div>
  )
}
