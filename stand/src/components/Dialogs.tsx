'use client'
/**
 * The shared modal dialog: the bilingual help with the sources and licences, the ten-channel
 * view and the device profile. One `<dialog id="dialog">` keeps the keyboard handling of the
 * engine (it ignores keys while this dialog is open) and the original browser checks.
 */
import { useEffect, useRef } from 'react'
import { useShallow } from 'zustand/react/shallow'
import { engine } from '@/lib/engine'
import { useT } from '@/lib/i18n'
import { dict } from '@/lib/i18n/ui'
import { Ic, Icon, Sep, Svg } from '@/lib/icons'
import { setStand, useStand } from '@/lib/store'
import Profile from './Profile'
import Credits from './ux/Credits'
import { setUx, useUx } from './ux/state'

type T = (key: string, vars?: Record<string, string | number>) => string

/** One "how to watch" card. */
function Step({ icon, title, text }: { icon: string; title: string; text: string }) {
  return <li><Ic name={icon} /><div><b>{title}</b><span>{text}</span></div></li>
}

/** Card of one band: what grows with its power. */
function BandCard({ cls, name, range, grows, items }: { cls: string; name: string; range: string; grows: string; items: [string, string][] }) {
  return (
    <div className={'bandCard ' + cls}>
      <div className="cardHead"><Ic name={cls} cls="glyph" /><b>{name}</b><small>{range}</small></div>
      <p>{grows}</p>
      <ul>{items.map(([icon, text]) => <li key={icon + text}><Ic name={icon} />{text}</li>)}</ul>
    </div>
  )
}

/** One row of the "where the numbers come from" table. */
function Fact({ title, icon, children }: { title: string; icon?: string; children: React.ReactNode }) {
  return <div><dt>{icon && <Ic name={icon} />}{title}</dt><dd>{children}</dd></div>
}

/** Keyboard key. */
const Key = ({ children }: { children: React.ReactNode }) => <kbd>{children}</kbd>
/** Left and right arrow keys. */
const Arrows = () => <><Key><Svg name="arrowLeft" /></Key><Key><Svg name="arrowRight" /></Key></>

/** Help: how to read the installation, split into sections, with sources and licences at the end. */
function About({ t }: { t: T }) {
  return (
    <>
      <p className="lead">{t('about.lead')}</p>
      <h3>{t('about.how')}</h3>
      <ol className="steps">
        <Step icon="play" title={t('about.s1t')} text={t('about.s1')} />
        <Step icon="pulse" title={t('about.s2t')} text={t('about.s2')} />
        <Step icon="cursor" title={t('about.s3t')} text={t('about.s3')} />
        <Step icon="drag" title={t('about.s4t')} text={t('about.s4')} />
      </ol>
      <h3>{t('about.drive')}</h3>
      <div className="bands">
        <BandCard cls="alpha" name={t('about.alpha')} range={t('about.rangeA')} grows={t('about.grows')} items={[['expand', t('about.a1')], ['note', t('about.a2')]]} />
        <BandCard cls="beta" name={t('about.beta')} range={t('about.rangeB')} grows={t('about.grows')} items={[['sun', t('about.b1')], ['note', t('about.b2')]]} />
      </div>
      <div className="pair">
        <div><b>{t('about.peakT')}</b><span>{t('about.peak')}</span></div>
        <div><b><Ic name="headphone" />{t('about.soloT')}</b><span>{t('about.solo')}</span></div>
      </div>
      <h3>{t('about.numbers')}</h3>
      <dl className="facts">
        <Fact title={t('about.powerT')}>{t('about.power')}</Fact>
        <Fact title={t('about.scaleT')}>{t('about.scale')} {t('unit.uv')}<sup>2</sup>.</Fact>
        <Fact title={t('about.realT')} icon="pulse">{t('about.real')}</Fact>
        <Fact title={t('about.synthT')} icon="stars">{t('about.synth')}</Fact>
        <Fact title={t('about.fileT')}>{t('about.file')}</Fact>
      </dl>
      <h3>{t('about.limits')}</h3>
      <ul className="limits">
        <li>{t('about.l1')}</li>
        <li>{t('about.l2')}</li>
        <li>{t('about.l3')}</li>
      </ul>
      <h3>{t('about.keys')}</h3>
      <div className="keys">
        <span><Key>{t('key.space')}</Key>{t('key.play')}</span>
        <span><Arrows />{t('key.step1')}</span>
        <span><Key>Shift</Key>+<Arrows />{t('key.step40')}</span>
        <span><Key>1</Key><Key>2</Key><Key>3</Key>{t('key.pages')}</span>
        <span><Key>Esc</Key>{t('key.esc')}</span>
      </div>
      <p className="settingsNote">{t('about.settings')}</p>
      <Credits />
    </>
  )
}

/** Translated name of the active source; unknown kinds keep the label from the data. */
function sourceName(kind: string | undefined, label: string, t: T) {
  if (kind === 'real') return t('src.real')
  if (kind === 'synthetic') return t('src.synth')
  if (kind === 'upload') return t('src.upload')
  return label
}

/** All ten channels of the current source with play and step buttons. */
function Channels({ kind, label, peak, fs, t }: { kind?: string; label: string; peak: number; fs: number; t: T }) {
  return (
    <>
      <p>{sourceName(kind, label, t)}<Sep />{fs} {t('unit.hz')}<Sep />{t('ch.window')}<Sep />{t('ch.row', { peak })}</p>
      <canvas id="allGraph" className="allGraph" />
      <div className="row">
        <button id="modalPlay" onClick={() => engine.toggle()}>{t('ch.play')}</button>
        <button id="back" onClick={() => engine.step(-1)}>{t('ch.back')}</button>
        <button id="next" onClick={() => engine.step(1)}>{t('ch.next')}</button>
      </div>
    </>
  )
}

/** Modal dialog for the help, the ten-channel view and the profile. */
export default function Dialogs() {
  const t = useT(dict)
  const ref = useRef<HTMLDialogElement>(null)
  const { dialog, scene, data, source, kind: sourceKind, label, scale } = useStand(useShallow(st => ({
    dialog: st.dialog, scene: st.scene, data: st.data, source: st.source, kind: st.sourceKind, label: st.sourceLabel, scale: st.traceScale })))
  const panel = useUx(s => s.panel)
  const kind = panel ?? dialog
  useEffect(() => {
    const el = ref.current
    if (!el) return
    if (kind && !el.open) el.showModal()
    if (!kind && el.open) el.close()
    if (kind === 'channels') engine.render(true)
  }, [kind])
  const title = kind === 'about' ? t('dlg.about') : kind === 'channels' ? t('dlg.channels') : kind === 'profile' ? t('dlg.profile') : ''
  const signal = (scene ?? data)?.signals[Number(source)]
  return (
    <dialog id="dialog" ref={ref} className={kind ? 'kind-' + kind : ''} aria-labelledby="dialogTitle" onClose={e => { if (!e.currentTarget.open) { setStand({ dialog: null }); setUx({ panel: null }) } }}
      onClick={e => { const el = e.currentTarget; if (e.target === el && e.clientX < el.getBoundingClientRect().left) el.close() }}>
      <div className="row"><h2 id="dialogTitle">{title}</h2><button id="closeDialog" aria-label={t('dlg.close')} title={t('dlg.close')} onClick={() => ref.current?.close()}><Icon name="close" /></button></div>
      <div id="modalbody">
        {kind === 'about' && <About t={t} />}
        {kind === 'channels' && <Channels kind={sourceKind} label={label || signal?.label || ''} peak={scale} fs={signal?.fs || 125} t={t} />}
        {kind === 'profile' && <Profile />}
      </div>
    </dialog>
  )
}
