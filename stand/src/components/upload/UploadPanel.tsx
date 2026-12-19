'use client'
/**
 * "Мой файл" panel: choose or drop a CSV/NPZ, watch the stages check, compute, ready, cancel or
 * retry, read errors with the row, the column and the fix, download the sample CSV and export the
 * result. The panel opens over the scene on request; the analysed record plays in the same scene.
 */
import { useEffect, useRef } from 'react'
import { useShallow } from 'zustand/react/shallow'
import { engine } from '@/lib/engine'
import { fmtNum, usePrefs, useT } from '@/lib/i18n'
import { dict } from '@/lib/i18n/lab'
import { setStand, useStand } from '@/lib/store'
import { curvesCsv, download, sampleCsv } from '@/lib/upload/exporters'
import { cancel, currentUpload, openFile, prepare, retry } from '@/lib/upload/session'
import type { UploadIssue } from '@/lib/upload/spec'
import { UpIcon } from './UploadIcons'
import './upload.css'

/** Open the system file chooser of the hidden input. */
export function pickFile() {
  const el = document.getElementById('uploadInput') as HTMLInputElement | null
  el?.click()
}

/** Text of an issue: what is wrong, where, and how to fix it. */
function useIssueText() {
  const t = useT(dict)
  const lang = usePrefs(st => st.lang)
  return (issue: UploadIssue) => {
    const vars: Record<string, string | number> = { column: issue.column ?? '', index: issue.columnIndex ?? '', row: issue.row ?? '' }
    for (const [k, v] of Object.entries(issue.params ?? {})) vars[k] = typeof v === 'number' && lang === 'ru' ? String(v).replace('.', ',') : v
    const where = issue.row && issue.column ? t('up.where', vars) : issue.row ? t('up.whereRow', vars) : issue.column ? t('up.whereCol', vars) : ''
    return { what: t('err.' + issue.code, vars), where, fix: t('fix.' + issue.code, vars) }
  }
}

/** Hidden file input shared by every "choose file" control; its value is reset so the same file can be chosen again. */
export function UploadInput() {
  return (
    <input id="uploadInput" type="file" accept=".csv,.npz,text/csv" hidden tabIndex={-1}
      onChange={e => { const f = e.currentTarget.files?.[0]; e.currentTarget.value = ''; if (f) openFile(f) }} />
  )
}

/** Three stages with their state; bad marks the stage that failed. */
function Steps({ phase, bad }: { phase: string; bad: number }) {
  const t = useT(dict)
  const at = phase === 'checking' ? 0 : phase === 'computing' ? 1 : phase === 'ready' ? 3 : -1
  const names = ['up.step.check', 'up.step.compute', 'up.step.ready']
  return (
    <ol className="upSteps" aria-label={names.map(n => t(n)).join(', ')}>
      {names.map((n, k) => {
        const state = phase === 'error' && k === bad ? 'bad' : at > k ? 'done' : at === k ? 'now' : 'todo'
        return <li key={n} className={state} aria-current={state === 'now' ? 'step' : undefined}>
          {state === 'done' ? <UpIcon name="check" /> : state === 'bad' ? <UpIcon name="cross" /> : <span className="dot" />}{t(n)}
          {k < 2 && <UpIcon name="step" />}
        </li>
      })}
    </ol>
  )
}

/** The panel itself; rendered only while open. */
export default function UploadPanel() {
  const t = useT(dict)
  const issueText = useIssueText()
  const { open, up } = useStand(useShallow(st => ({ open: st.uploadOpen, up: st.upload })))
  const closeRef = useRef<HTMLButtonElement>(null)
  useEffect(() => { if (open) { prepare(); closeRef.current?.focus() } }, [open])
  useEffect(() => {
    const onPick = () => {
      engine.navigate(0)
      setStand({ uploadOpen: true })
      pickFile()
    }
    window.addEventListener('priliv:pick', onPick)
    return () => window.removeEventListener('priliv:pick', onPick)
  }, [])
  if (!open) return null
  const busy = up.phase === 'checking' || up.phase === 'computing'
  const issue = up.phase === 'error' && up.issue ? issueText(up.issue) : null
  const sample = () => { const r = engine.real(); if (r) download(new Blob([sampleCsv(r)], { type: 'text/csv' }), 'priliv-sample-304d4d18aa91.csv') }
  const exportCsv = () => { const c = currentUpload(); if (c) download(new Blob([curvesCsv(c.signal)], { type: 'text/csv' }), 'priliv-curves.csv') }
  const exportWav = () => { const c = currentUpload(); if (c) download(c.blobs[0], 'priliv-mix.wav') }
  return (
    <section id="uploadPanel" aria-labelledby="uploadTitle" onKeyDown={e => { if (e.key === 'Escape') { e.stopPropagation(); setStand({ uploadOpen: false }) } }}>
      <div className="upHead">
        <h2 id="uploadTitle"><UpIcon name="file" />{t('up.title')}</h2>
        <button ref={closeRef} className="upClose" aria-label={t('up.close')} title={t('up.close')} onClick={() => setStand({ uploadOpen: false })}><UpIcon name="cross" /></button>
      </div>
      <Steps phase={up.phase} bad={up.issue?.code === 'internal' || up.issue?.code === 'flatPower' ? 1 : 0} />
      {busy && (
        <div className="upBusy" role="status">
          <span className="spinner" aria-hidden="true" />
          <span>{t(up.phase === 'checking' ? 'up.step.check' : 'up.step.compute')}</span>
          <button id="uploadCancel" className="upSecondary" onClick={() => cancel()}>{t('up.cancel')}</button>
        </div>
      )}
      {issue && (
        <div className="upError" role="alert">
          <p className="what"><UpIcon name="alert" />{issue.what}</p>
          {issue.where && <p className="where">{issue.where}</p>}
          <p className="fix"><b>{t('up.fixLabel')}:</b> {issue.fix}</p>
          <div className="upRow">
            <button id="uploadRetry" className="upSecondary" onClick={() => retry()}>{t('up.retry')}</button>
            <button className="upPrimary" onClick={pickFile}><UpIcon name="upload" />{t('up.another')}</button>
          </div>
        </div>
      )}
      {up.phase === 'cancelled' && <p className="upNote" role="status">{t('up.cancelled')}</p>}
      {up.phase === 'ready' && up.peaks && (
        <div className="upReady" role="status">
          <p className="upSummary"><UpIcon name="check" />{t('up.ready')} · {t('up.summary', { a: fmtNum(up.peaks.alpha.t, 2), b: fmtNum(up.peaks.beta.t, 2) })}</p>
          <p className="upMeta">{t('up.chip')} · {(up.format ?? '').toUpperCase()} · {t('up.local')} · {t('up.timing', { ms: up.ms })}</p>
          {up.warnings.map((w, k) => <p key={k} className="upWarn"><UpIcon name="alert" />{t('warn.' + w.code, w.params)}</p>)}
          <div className="upRow">
            <button id="uploadListen" className="upPrimary" disabled={!up.audioReady} onClick={() => { engine.changeSource(2); engine.start() }}>{up.audioReady ? t('up.listen') : t('msg.audioPending')}</button>
            <button id="uploadChoose" className="upSecondary" onClick={pickFile}><UpIcon name="upload" />{t('up.another')}</button>
          </div>
          <div className="upRow">
            <span className="upExport">{t('up.export')}:</span>
            <button id="exportCsv" className="upSecondary" title={t('up.csv')} onClick={exportCsv}><UpIcon name="download" />CSV</button>
            <button id="exportWav" className="upSecondary" title={t('up.wav')} onClick={exportWav}><UpIcon name="download" />WAV</button>
          </div>
        </div>
      )}
      {(up.phase === 'idle' || up.phase === 'cancelled') && (
        <>
          <div id="dropZone" className="upDrop">
            <UpIcon name="upload" />
            <span>{t('up.drop')}</span>
            <span className="upOr">{t('up.or')}</span>
            <button id="uploadChoose" className="upPrimary" onClick={pickFile}>{t('up.choose')}</button>
          </div>
          <p className="upFormat">{t('up.short')}</p>
        </>
      )}
      <div className="upRow">
        <button id="sampleCsv" className="upLink" onClick={sample}><UpIcon name="download" />{t('up.sample')}</button>
      </div>
      <p className="upPrivacy"><UpIcon name="lock" />{t('up.privacy')}</p>
      <details className="upDetails">
        <summary>{t('up.more')}</summary>
        <p>{t('up.format')}</p>
        <p>{t('up.npz')}</p>
        <p>{t('up.prep')}</p>
        <p>{t('up.scope')}</p>
        <p>{t('up.sampleNote')}</p>
      </details>
    </section>
  )
}

