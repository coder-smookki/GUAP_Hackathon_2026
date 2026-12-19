'use client'
/**
 * Building blocks shared by the analytics sections: the original switches, lists, notes and
 * confusion matrix (same classes and data attributes as research.js, so the stand CSS and the
 * browser checks keep working), plus the panels, badges and fallbacks of the detailed charts.
 */
import type { CSSProperties, ReactNode } from 'react'
import { fmtNum, useT, usePrefs } from '@/lib/i18n'
import { dict } from '@/lib/i18n/research'
import { Ic, Dots } from '@/lib/icons'
import { exportInfo, type Load } from '@/lib/research-data'
import type { ExportName, Split } from '@/lib/research-types'

/** Handler of a command button: command name and item index. */
export type Act = (cmd: string, i: number) => void

/** Translator bound to the analytics dictionary. */
export type T = ReturnType<typeof useT>

/** Translator of the analytics dictionary. */
export const useRT = () => useT(dict)

/** Language-aware number formatter with a fixed number of digits. */
export const useNum = () => {
  usePrefs(s => s.lang)
  return (n: number, d = 3) => fmtNum(n, d)
}

/** Localised name of a class id such as rest, focus or movie; unknown ids are shown as is. */
export function className(t: T, id: string): string {
  const s = t('class.' + id)
  return s === 'class.' + id ? id : s
}

/** Localised text by key with a fallback when the key is not in the dictionary. */
export function maybe(t: T, key: string, fallback: string): string {
  const s = t(key)
  return s === key ? fallback : s
}

/** Segmented switch with data-cmd/data-index buttons. */
export function Switches({ items, k, fn, act, label }: { items: string[]; k: number; fn: string; act: Act; label?: string }) {
  return (
    <div className={'switch ' + (items.length < 3 ? 'short' : '')} role="group" aria-label={label}>
      {items.map((n, j) => (
        <button key={j} data-cmd={fn} data-index={j} className={j === k ? 'on' : ''} aria-pressed={j === k} onClick={() => act(fn, j)}>{n}</button>
      ))}
    </div>
  )
}

/** Drop-down list whose value is the item index. */
export function Options({ items, k, fn, title, act }: { items: string[]; k: number; fn: string; title: string; act: Act }) {
  return (
    <select aria-label={title} data-cmd={fn} value={k} onChange={(e) => act(fn, +e.target.value)}>
      {items.map((n, j) => <option key={j} value={j}>{n}</option>)}
    </select>
  )
}

/** Accent button with an arrow icon. */
export function Call({ txt, fn, i = 0, act }: { txt: string; fn: string; i?: number; act: Act }) {
  return <button className="cta" data-cmd={fn} data-index={i} onClick={() => act(fn, i)}>{txt}<Ic name="arrowRight" /></button>
}

/** One labelled metric row. */
export function Metric({ name, value }: { name: string; value: string }) {
  return <div className="metric">{name}<b>{value}</b></div>
}

/** Highlighted explanation paragraph. */
export function Note({ children }: { children: ReactNode }) {
  return <p className="choice">{children}</p>
}

/** Item of a selectable method list. */
export interface Named { id: string; name: string; selected: boolean }

/** Selectable list of methods with a proportional bar for each value. */
export function List({ items, activeId, fn, values, digits = 3, act }: { items: Named[]; activeId: string | undefined; fn: string; values: number[]; digits?: number; act: Act }) {
  const t = useRT(), num = useNum()
  const max = Math.max(...values.filter(Number.isFinite), 1e-12)
  return (
    <div className="rows">
      {items.map((it, j) => (
        <button key={it.id} className={'model ' + (activeId === it.id ? 'active' : '')} aria-pressed={activeId === it.id} data-cmd={fn} data-index={j} data-id={it.id} onClick={() => act(fn, j)}>
          <div className="row">
            <span><Dots text={it.name} />{it.selected && <small className="pick">{t('pick')}</small>}</span>
            <b>{num(values[j], digits)}</b>
          </div>
          <div className="track"><div style={{ width: `${Math.max(0, 100 * values[j] / max)}%` }} /></div>
        </button>
      ))}
    </div>
  )
}

/** Number of correct answers on the diagonal of a confusion matrix. */
export const correct = (m: { matrix: number[][] }) => m.matrix.reduce((sum, r, i) => sum + (r[i] ?? 0), 0)

/** Total number of items in a confusion matrix. */
export const total = (m: { matrix: number[][] }) => m.matrix.reduce((s, r) => s + r.reduce((a, b) => a + b, 0), 0)

/** Confusion matrix; in selectable mode each cell is a button that opens its windows. */
export function Matrix({ model, classes, selectable, actual, guess, act }: { model: Pick<Split, 'matrix'>; classes: string[]; selectable: boolean; actual: number; guess: number; act: Act }) {
  const t = useRT()
  const labels = classes.map(c => className(t, c))
  const k = classes.length
  return (
    <div className="matrix" style={{ gridTemplateColumns: `1.35fr repeat(${k}, 1fr)` }}>
      <span className="axis"><i className="line">{t('fact')}<Ic name="arrowDown" /></i><i className="line">{t('forecastCol')}<Ic name="arrowRight" /></i></span>
      {labels.map((n) => <span key={n}>{n}</span>)}
      {model.matrix.map((row, i) => {
        const max = Math.max(...row, 1)
        return [
          <span key={'a' + i} className="axis">{labels[i]}</span>,
          ...row.map((n, j) => {
            const style = {
              '--tint': 'var(' + (i === j ? '--a' : '--coral') + ')',
              '--shade': 'color-mix(in srgb, var(' + (i === j ? '--a' : '--coral') + ') ' + Math.round(6 + 36 * n / max) + '%, transparent)',
            } as CSSProperties
            const cls = 'cell ' + (selectable && i === actual && j === guess ? 'chosen' : '')
            const label = t('cellAria', { a: labels[i], b: labels[j], n })
            return selectable
              ? <button key={i * k + j} className={cls} style={style} aria-label={label} aria-pressed={i === actual && j === guess} data-cmd="cell" data-index={i * k + j} onClick={() => act('cell', i * k + j)}>{n}</button>
              : <div key={i * k + j} className={cls} style={style} title={label}>{n}</div>
          }),
        ]
      })}
    </div>
  )
}

/** Label of the data layer: the handed-in competition result or a post-final experiment. */
export function Badge({ kind }: { kind: 'comp' | 'exp' }) {
  const t = useRT()
  return <span className={'rx-badge ' + kind}><Ic name={kind === 'exp' ? 'stars' : 'dot'} />{t(kind === 'exp' ? 'badge.exp' : 'badge.comp')}</span>
}

/** Card of the detailed charts with a title, a data-layer badge, a caption and an optional table. */
export function Panel({ title, kind, children, caption, table, wide = false, id }: {
  title: string; kind: 'comp' | 'exp'; children: ReactNode; caption?: ReactNode; table?: ReactNode; wide?: boolean; id?: string
}) {
  const t = useRT()
  return (
    <figure className={'rx-panel' + (wide ? ' wide' : '')} id={id} data-layer={kind}>
      <figcaption className="rx-head"><h3>{title}</h3><Badge kind={kind} /></figcaption>
      {children}
      {caption && <div className="rx-cap">{caption}</div>}
      {table && <details className="rx-details"><summary>{t('table')}</summary><div className="rx-scroll">{table}</div></details>}
    </figure>
  )
}

/** Message of a section whose experiment export is missing, still loading or unreadable. */
export function Fallback<X>({ load, name }: { load: Load<X>; name: ExportName }) {
  const t = useRT()
  if (load.status === 'ok') return null
  const text = load.status === 'loading' ? t('loading') : load.status === 'missing' ? t('missing') : t('broken', { e: load.error })
  return <p className={'rx-fallback ' + load.status} data-export={name} data-status={load.status} role="status">{text}<small> {t('fileName', { f: 'R/stand/' + name + '.json' })}</small></p>
}

/** Simple table from a header row and body rows. */
export function DataTable({ head, rows, num }: { head: string[]; rows: (string | number)[][]; num?: boolean[] }) {
  return (
    <table className="rx-table">
      <thead><tr>{head.map((h, k) => <th key={k} className={num?.[k] ? 'n' : ''}>{h}</th>)}</tr></thead>
      <tbody>{rows.map((r, i) => <tr key={i}>{r.map((c, k) => <td key={k} className={num?.[k] ? 'n' : ''}>{c}</td>)}</tr>)}</tbody>
    </table>
  )
}

/** Label "hypothesis" in front of a cause that was not tested directly. */
export function Hypothesis({ children }: { children: ReactNode }) {
  const t = useRT()
  return <p className="rx-hyp"><b>{t('hypothesis')}</b> {children}</p>
}

/** Small check or cross icon that accompanies a "hit"/"miss" text, so meaning never relies on colour. */
export function OkMark({ ok }: { ok: boolean }) {
  return <i className={'ic rx-ok ' + (ok ? 'good' : 'accent')} aria-hidden="true"><svg viewBox="0 0 24 24"><path d={ok ? 'M5 12.5l4.5 4.5L19 7' : 'M6.5 6.5l11 11m0-11l-11 11'} /></svg></i>
}

/** Provenance line of an experiment export: file, size, hash prefix and code version. */
export function Source({ name, code }: { name: ExportName; code?: string }) {
  const t = useRT()
  const info = exportInfo(name)
  if (!info) return null
  return <p className="rx-src">{t('provenance', { f: 'R/stand/' + name + '.json', b: info.bytes, h: info.sha256.slice(0, 12), c: code || '-' })}</p>
}
