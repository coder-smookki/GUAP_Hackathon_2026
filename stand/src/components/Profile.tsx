'use client'
/**
 * Profile without an account: what lives in this browser, the display preferences and the
 * optional session history (off by default). Summaries can be opened, compared in pairs,
 * saved, deleted one by one or all at once; turning the history off offers to delete them.
 * Re-listening needs the file chosen again, because a summary holds no signal and no sound.
 */
import { useEffect, useState } from 'react'
import { fmtDate, fmtNum, useT, usePrefs, type Lang } from '@/lib/i18n'
import { dict } from '@/lib/i18n/ui'
import {
  allSessions, clearHistory, compatible, deleteSession, disableHistory, enableHistory, expireNow, saveSession,
  useHistory, MAX_AGE_DAYS, MAX_AGE_MS, MAX_SESSIONS, type ListedSession, type SessionSummary,
} from '@/lib/history'
import { LangSwitch, LookOptions } from './ux/Look'
import { UxIcon, UxSvg } from './ux/icons'
import { setUx } from './ux/state'

type View = { kind: 'list' } | { kind: 'one'; id: string } | { kind: 'compare'; ids: [string, string] }
type Ask = null | 'on' | 'off' | 'clear'
type T = (key: string, vars?: Record<string, string | number>) => string

/** Two-digit pseudonym number. */
const pad = (n: number) => String(n).padStart(2, '0')

/** Seconds with one decimal unless whole. */
function secs(v: number, lang: Lang, t: T) {
  return fmtNum(v, Number.isInteger(v) ? 0 : 1, lang) + ' ' + t('unit.s')
}

/** Peak value and time as text. */
function peakText(p: { t: number; value: number }, lang: Lang, t: T) {
  return t('prof.peakAt', { value: fmtNum(p.value, 2, lang), t: fmtNum(p.t, 2, lang) })
}

/** Signed difference with a plain hyphen for negative values. */
function signed(v: number, digits: number, lang: Lang) {
  const s = fmtNum(Math.abs(v), digits, lang)
  return v > 0 ? '+' + s : v < 0 ? '-' + s : s
}

/** Privacy explanation shown at the top of the profile. */
function Privacy() {
  const t = useT(dict)
  return (
    <div className="privacy" id="privacy">
      <i className="ic" aria-hidden="true"><UxSvg name="shield" /></i>
      <div>
        <p className="lead">{t('prof.lead')}</p>
        <ul className="limits">
          <li>{t('prof.noCloud')}</li>
          <li>{t('prof.clearing')}</li>
          <li>{t('prof.shared')}</li>
        </ul>
      </div>
    </div>
  )
}

/** Status line of the storage with a data attribute for checks. */
function Status() {
  const t = useT(dict)
  const { mode, reason, ready, consent } = useHistory()
  const text = !ready && consent ? t('prof.status.wait')
    : mode === 'idb' ? t('prof.status.idb', { max: MAX_SESSIONS, days: MAX_AGE_DAYS })
      : mode === 'memory' ? t('prof.status.memory', { reason: t('reason.' + (reason || 'error')) })
        : t('prof.status.off')
  return <p id="profileStatus" className={'status ' + mode} data-mode={mode} data-reason={reason} role="status">{text}</p>
}

/** Time axis chart of the peaks of two sessions; lines differ by dash style and markers by shape. */
function CompareChart({ a, b, lang, t }: { a: SessionSummary; b: SessionSummary; lang: Lang; t: T }) {
  const W = 520, L = 96, R = 504, rows = [58, 112]
  const end = Math.max(a.durationS, b.durationS)
  const step = end > 60 ? 15 : end > 20 ? 5 : 2
  const X = (s: number) => L + (R - L) * s / end
  const ticks = Array.from({ length: Math.floor(end / step) + 1 }, (_, k) => k * step)
  return (
    <figure className="cmpChart">
      <figcaption>{t('prof.chartT')}</figcaption>
      <svg viewBox={`0 0 ${W} 150`} role="img" aria-label={t('prof.chartT') + '. ' + t('prof.chartNote')}>
        {ticks.map(s => (
          <g key={s} className="tick">
            <line x1={X(s)} x2={X(s)} y1={26} y2={128} />
            <text x={X(s)} y={144} textAnchor="middle">{fmtNum(s, 0, lang)} {t('unit.s')}</text>
          </g>
        ))}
        {[a, b].map((x, k) => {
          const y = rows[k]
          const ax = X(x.peaks.alpha.t), bx = X(x.peaks.beta.t)
          return (
            <g key={x.id} className={'run' + k}>
              <text className="rowLabel" x={8} y={y + 5}>{t('prof.session', { n: pad(x.n) })}</text>
              <line className="span" x1={X(0)} x2={X(x.durationS)} y1={y} y2={y} strokeDasharray={k ? '7 6' : undefined} />
              <circle className="mA" cx={ax} cy={y} r={7} />
              <text className="lblA" x={ax} y={y - 13} textAnchor="middle">α {fmtNum(x.peaks.alpha.t, 1, lang)}</text>
              <path className="mB" d={`M${bx} ${y - 8}L${bx + 8} ${y}L${bx} ${y + 8}L${bx - 8} ${y}Z`} />
              <text className="lblB" x={bx} y={y + 24} textAnchor="middle">β {fmtNum(x.peaks.beta.t, 1, lang)}</text>
            </g>
          )
        })}
      </svg>
      <small>{t('prof.chartNote')}</small>
    </figure>
  )
}

/** Side-by-side table and chart of two compatible sessions. */
function Compare({ a, b, onBack }: { a: SessionSummary; b: SessionSummary; onBack: () => void }) {
  const t = useT(dict)
  const lang = usePrefs(s => s.lang)
  const rows: [string, string, string, string][] = [
    [t('prof.date'), fmtDate(a.createdAt, lang), fmtDate(b.createdAt, lang), ''],
    [t('prof.duration'), secs(a.durationS, lang, t), secs(b.durationS, lang, t), signed(b.durationS - a.durationS, 1, lang) + ' ' + t('unit.s')],
    [t('prof.version'), a.version, b.version, ''],
    [t('prof.channels'), String(a.channels), String(b.channels), ''],
    [t('prof.peakA'), peakText(a.peaks.alpha, lang, t), peakText(b.peaks.alpha, lang, t), signed(b.peaks.alpha.value - a.peaks.alpha.value, 2, lang) + ' ' + t('unit.uv') + '²'],
    [t('prof.peakB'), peakText(a.peaks.beta, lang, t), peakText(b.peaks.beta, lang, t), signed(b.peaks.beta.value - a.peaks.beta.value, 2, lang) + ' ' + t('unit.uv') + '²'],
  ]
  return (
    <section id="compareView" className="sessionView">
      <div className="row"><h3>{t('prof.compareT')}</h3><button type="button" className="ghost" id="profileBack" onClick={onBack}><UxIcon name="left" />{t('prof.back')}</button></div>
      <table className="cmpTable">
        <thead><tr><th /><th>{t('prof.session', { n: pad(a.n) })}</th><th>{t('prof.session', { n: pad(b.n) })}</th><th>{t('prof.diff')}</th></tr></thead>
        <tbody>{rows.map(r => <tr key={r[0]}><th scope="row">{r[0]}</th><td>{r[1]}</td><td>{r[2]}</td><td>{r[3]}</td></tr>)}</tbody>
      </table>
      <CompareChart a={a} b={b} lang={lang} t={t} />
    </section>
  )
}

/** One opened summary with the re-listen hint. */
function Summary({ x, onBack }: { x: ListedSession; onBack: () => void }) {
  const t = useT(dict)
  const lang = usePrefs(s => s.lang)
  const pick = () => {
    setUx({ panel: null })
    window.dispatchEvent(new CustomEvent('priliv:pick'))
  }
  return (
    <section id="summary" className="sessionView" data-id={x.id}>
      <div className="row"><h3>{t('prof.session', { n: pad(x.n) })}</h3><button type="button" className="ghost" id="profileBack" onClick={onBack}><UxIcon name="left" />{t('prof.back')}</button></div>
      <dl className="facts">
        <div><dt>{t('prof.date')}</dt><dd>{fmtDate(x.createdAt, lang)}</dd></div>
        <div><dt>{t('prof.duration')}</dt><dd>{secs(x.durationS, lang, t)}</dd></div>
        <div><dt>{t('prof.version')}</dt><dd>{x.version}</dd></div>
        <div><dt>{t('prof.channels')}</dt><dd>{x.channels}</dd></div>
        <div><dt><i className="ic band a" aria-hidden="true">α</i>{t('prof.peakA')}</dt><dd>{peakText(x.peaks.alpha, lang, t)}</dd></div>
        <div><dt><i className="ic band b" aria-hidden="true">β</i>{t('prof.peakB')}</dt><dd>{peakText(x.peaks.beta, lang, t)}</dd></div>
        <div><dt>{t('prof.where')}</dt><dd>{x.saved ? t('prof.savedTag') + '. ' + t('prof.days', { date: fmtDate(x.createdAt + MAX_AGE_MS, lang) }) : t('prof.memoryTag')}</dd></div>
      </dl>
      <div className="relisten">
        <b>{t('prof.relistenT')}</b>
        <p>{t('prof.relisten')}</p>
        <button type="button" className="cta" id="pickFile" onClick={pick}><UxIcon name="file" />{t('prof.pickFile')}</button>
      </div>
    </section>
  )
}

/** Consent, turn-off and clear confirmations shown inline. */
function Confirm({ ask, setAsk, count }: { ask: Ask; setAsk: (a: Ask) => void; count: number }) {
  const t = useT(dict)
  const [erase, setErase] = useState(true)
  if (ask === 'on') return (
    <div className="confirm" id="consentBox" role="group" aria-labelledby="consentTitle">
      <b id="consentTitle">{t('prof.consentT')}</b>
      <p>{t('prof.consentYes')}</p>
      <p>{t('prof.consentNo')}</p>
      <p>{t('prof.consentLimit', { max: MAX_SESSIONS, days: MAX_AGE_DAYS })}</p>
      <div className="row">
        <button type="button" className="cta" id="consentOk" onClick={() => { setAsk(null); void enableHistory() }}><UxIcon name="check" />{t('prof.consentOk')}</button>
        <button type="button" className="ghost" id="consentCancel" onClick={() => setAsk(null)}>{t('prof.cancel')}</button>
      </div>
    </div>
  )
  if (ask === 'off') return (
    <div className="confirm" id="offBox" role="group" aria-labelledby="offTitle">
      <b id="offTitle">{t('prof.offT')}</b>
      <label className="check"><input type="checkbox" id="eraseBox" checked={erase} onChange={e => setErase(e.currentTarget.checked)} />{t('prof.offErase', { n: count })}</label>
      {!erase && <p>{t('prof.offKeep')}</p>}
      <div className="row">
        <button type="button" className="cta" id="offOk" onClick={() => { setAsk(null); void disableHistory(erase) }}>{t('prof.offOk')}</button>
        <button type="button" className="ghost" onClick={() => setAsk(null)}>{t('prof.cancel')}</button>
      </div>
    </div>
  )
  if (ask === 'clear') return (
    <div className="confirm" id="clearBox" role="group">
      <b>{t('prof.clearAsk')}</b>
      <div className="row">
        <button type="button" className="cta danger" id="clearOk" onClick={() => { setAsk(null); void clearHistory() }}><UxIcon name="trash" />{t('prof.clearOk')}</button>
        <button type="button" className="ghost" onClick={() => setAsk(null)}>{t('prof.cancel')}</button>
      </div>
    </div>
  )
  return null
}

/** One session row with selection for comparison and its actions. */
function Row({ x, picked, toggle, open, canSave }: { x: ListedSession; picked: boolean; toggle: () => void; open: () => void; canSave: boolean }) {
  const t = useT(dict)
  const lang = usePrefs(s => s.lang)
  const name = t('prof.session', { n: pad(x.n) })
  return (
    <li className="sessionRow" data-id={x.id} data-saved={x.saved ? '1' : '0'}>
      <label className="pick"><input type="checkbox" checked={picked} onChange={toggle} aria-label={t('prof.pick', { name })} /></label>
      <span className="who"><b>{name}</b><small>{secs(x.durationS, lang, t)} <span aria-hidden="true">·</span> {fmtDate(x.createdAt, lang)}</small></span>
      <span className={'tag ' + (x.saved ? 'saved' : 'memory')}>{x.saved ? t('prof.savedTag') : t('prof.memoryTag')}</span>
      <span className="acts">
        <button type="button" className="ghost open" onClick={open}><UxIcon name="open" />{t('prof.open')}</button>
        {canSave && <button type="button" className="ghost save" onClick={() => void saveSession(x.id)}><UxIcon name="save" />{t('prof.save')}</button>}
        <button type="button" className="ghost del" aria-label={t('prof.deleteOne', { name })} title={t('prof.deleteOne', { name })} onClick={() => void deleteSession(x.id)}><UxIcon name="trash" /><span>{t('prof.delete')}</span></button>
      </span>
    </li>
  )
}

/** Profile panel rendered inside the shared dialog. */
export default function Profile() {
  const t = useT(dict)
  const h = useHistory()
  const [view, setView] = useState<View>({ kind: 'list' })
  const [ask, setAsk] = useState<Ask>(null)
  const [picked, setPicked] = useState<string[]>([])
  useEffect(() => { void expireNow() }, [])
  useEffect(() => {
    if (view.kind !== 'list') document.getElementById(view.kind === 'one' ? 'summary' : 'compareView')?.scrollIntoView({ block: 'start' })
  }, [view])
  const list = allSessions(h)
  const byId = (id: string) => list.find(x => x.id === id)
  const live = picked.filter(id => byId(id))
  const pair = live.length === 2 ? [byId(live[0])!, byId(live[1])!].sort((p, q) => p.createdAt - q.createdAt) : null
  const okPair = !!pair && compatible(pair[0], pair[1])
  const toggle = (id: string) => setPicked(p => p.includes(id) ? p.filter(z => z !== id) : [...p.filter(z => byId(z)).slice(-1), id])
  const back = () => setView({ kind: 'list' })

  let body: React.ReactNode
  if (view.kind === 'one') {
    const x = byId(view.id)
    body = x ? <Summary x={x} onBack={back} /> : <p className="status" id="summaryGone">{t('prof.nothing')}</p>
  } else if (view.kind === 'compare') {
    const a = byId(view.ids[0]), b = byId(view.ids[1])
    body = a && b ? <Compare a={a} b={b} onBack={back} /> : <p className="status" id="summaryGone">{t('prof.nothing')}</p>
  } else {
    body = (
      <>
        {list.length === 0
          ? <p className="empty" id="sessionsEmpty">{t('prof.empty')}</p>
          : <ul className="sessions" id="sessions">{list.map(x => (
            <Row key={x.id} x={x} picked={live.includes(x.id)} toggle={() => toggle(x.id)} open={() => setView({ kind: 'one', id: x.id })}
              canSave={!x.saved && h.consent && h.mode === 'idb'} />
          ))}</ul>}
        {list.length > 0 && (
          <div className="row listActs">
            <button type="button" className="ghost" id="compareBtn" disabled={!okPair} onClick={() => pair && setView({ kind: 'compare', ids: [pair[0].id, pair[1].id] })}><UxIcon name="chart" />{t('prof.compare')}</button>
            <button type="button" className="ghost" id="clearBtn" onClick={() => setAsk('clear')}><UxIcon name="trash" />{t('prof.clear')}</button>
          </div>
        )}
        {list.length > 0 && <small className="hint" id="compareHint">{pair && !okPair ? t('prof.incompatible') : t('prof.compareHint')}</small>}
      </>
    )
  }

  return (
    <div id="profile">
      <Privacy />
      <h3>{t('prof.prefsT')}</h3>
      <div className="prefsRow"><LangSwitch /><LookOptions name="themeProfile" /></div>
      <h3><i className="ic" aria-hidden="true"><UxSvg name="history" /></i>{t('prof.historyT')}</h3>
      <Status />
      <div className="row histActs">
        {h.consent
          ? <button type="button" className="ghost" id="historyToggle" aria-pressed="true" onClick={() => setAsk('off')}>{t('prof.disable')}</button>
          : <button type="button" className="cta" id="historyToggle" aria-pressed="false" onClick={() => setAsk('on')}>{t('prof.enable')}</button>}
      </div>
      <Confirm ask={ask} setAsk={setAsk} count={h.stored.length} />
      {body}
    </div>
  )
}
