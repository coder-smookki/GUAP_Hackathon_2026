'use client'
/**
 * Installation page: the scene with the source switch (recording, synthesis, my file) and the
 * scene switch, the EEG panel, two bands with what each changes right now in the picture and the
 * sound, and the transport bar. The "Мой файл" panel opens over the scene on request; files can
 * also be dropped anywhere on the scene.
 */
import { useState } from 'react'
import { useShallow } from 'zustand/react/shallow'
import { engine } from '@/lib/engine'
import { clock, fmt } from '@/lib/format'
import { useT } from '@/lib/i18n'
import { dict } from '@/lib/i18n/lab'
import { Icon, Sep } from '@/lib/icons'
import { setStand, useStand } from '@/lib/store'
import { openFile } from '@/lib/upload/session'
import UploadPanel, { UploadInput } from './upload/UploadPanel'
import { UpIcon } from './upload/UploadIcons'

const scenes: [string, string][] = [['jelly', 'scene.jelly'], ['wave', 'scene.wave'], ['orbit', 'scene.orbit']]
const effects = ['effect.jelly', 'effect.wave', 'effect.orbit']
const shortEffects = ['eff.jelly', 'eff.wave', 'eff.orbit']

/** Peak and solo buttons of one band: 1 alpha, 2 beta. */
function BandTools({ band, solo }: { band: number; solo: number }) {
  const t = useT(dict)
  const name = t(band === 1 ? 'band.alphaName' : 'band.betaName')
  const title = t(band === 1 ? 'solo.alpha' : 'solo.beta')
  return (
    <div className="bandTools">
      <button className="peak" title={t('peak.title', { band: name })} aria-label={t('peak.aria', { band: name })} onClick={() => engine.peak(band - 1)}>{t('peak')}</button>
      <button className={'solo' + (solo === band ? ' on' : '')} data-channel={band} title={title} aria-label={title} aria-pressed={solo === band} onClick={() => engine.isolate(band)}><Icon name="headphone" /><span>{t('solo')}</span></button>
    </div>
  )
}

/** Band power curve; pressing or dragging on it moves the time. */
function BandPlot({ id, label }: { id: string; label: string }) {
  return (
    <canvas id={id} className="graph bandPlot" aria-label={label}
      onPointerDown={e => { e.currentTarget.setPointerCapture(e.pointerId); engine.seekOnPlot(e.currentTarget, e.clientX) }}
      onPointerMove={e => { if (e.currentTarget.hasPointerCapture(e.pointerId)) engine.seekOnPlot(e.currentTarget, e.clientX) }} />
  )
}

/** Installation page. */
export default function Lab() {
  const t = useT(dict)
  const { scene, source, kind, mode, solo, page, wide, playing, muted, uploadReady, uploadOpen } = useStand(useShallow(st => ({
    scene: st.scene, source: st.source, kind: st.sourceKind, mode: st.mode, solo: st.solo, page: st.page, wide: st.wide,
    playing: st.playing, muted: st.muted, uploadReady: st.upload.available, uploadOpen: st.uploadOpen })))
  const [dragging, setDragging] = useState(false)
  const signal = scene?.signals[source]
  const duration = signal?.duration ?? 30
  const marks = engine.marksOf(signal, kind)
  const mine = () => {
    if (!uploadReady) setStand({ uploadOpen: true })
    else if (kind !== 'upload') engine.changeSource(2)
    else setStand({ uploadOpen: !uploadOpen })
  }
  const origin = t(kind === 'synthetic' ? 'src.synthetic' : kind === 'upload' ? 'src.upload' : 'src.real')
  return (
    <main id="lab" hidden={page !== 0}>
      <div id="stage">
        <div id="art" className={dragging ? 'dropping' : undefined}
          onDragOver={e => { if ([...e.dataTransfer.types].includes('Files')) { e.preventDefault(); e.dataTransfer.dropEffect = 'copy'; setDragging(true) } }}
          onDragLeave={e => { if (e.currentTarget === e.target) setDragging(false) }}
          onDrop={e => { e.preventDefault(); setDragging(false); const f = e.dataTransfer.files[0]; if (f) openFile(f) }}>
          <canvas id="glow" />
          <canvas id="sea" aria-label={t('stage.label')} tabIndex={0}
            onPointerDown={e => engine.dragBegin(e)} onPointerMove={e => engine.dragMove(e)} onDoubleClick={() => engine.dragReset()} />
          <div className="stageTop">
            <div className="switch sources">
              <div id="source">
                {(['pulse', 'stars'] as const).map((icon, k) => <button key={k} className={source === k ? 'on' : ''} aria-pressed={source === k} disabled={!scene?.signals[k]}
                  onClick={() => { if (k !== source) engine.changeSource(k) }}><Icon name={icon} />{t(k ? 'src.synthetic' : 'src.real')}</button>)}
              </div>
              <button id="mine" className={kind === 'upload' ? 'on' : ''} aria-pressed={kind === 'upload'} aria-expanded={uploadOpen} title={t('up.open')} onClick={mine}>
                <UpIcon name="file" />{t('src.upload')}
              </button>
            </div>
            <button id="focusMode" aria-label={t(wide ? 'graphs.show' : 'graphs.hide')} title={t(wide ? 'graphs.show' : 'graphs.hide')} onClick={() => engine.focused()}><Icon name={wide ? 'inward' : 'focus'} /></button>
          </div>
          <div className="stageBottom">
            <div id="scenes" className="switch">
              {scenes.map(([icon, name], k) => <button key={k} className={mode === k ? 'on' : ''} aria-pressed={mode === k} onClick={() => engine.chooseMode(k)}><Icon name={icon} />{t(name)}</button>)}
            </div>
            <span id="hint"><Icon name="drag" />{t('hint.drag')}</span>
          </div>
          <div id="dreamTag" hidden={kind !== 'synthetic'}>{t('src.syntheticLong')} <span id="stateLabel" /></div>
          <div id="uploadTag" hidden={kind !== 'upload' || uploadOpen}><UpIcon name="file" />{t('src.uploadLong')}<Sep />{t('up.local')}</div>
          <UploadPanel />
          {dragging && <div id="dropVeil" aria-hidden="true"><UpIcon name="upload" />{t('up.drop')}</div>}
          <UploadInput />
        </div>
        <aside>
          <div className="raw block">
            <div className="row"><h2>{t('raw.title')}</h2><button className="plain" id="allChannels" title={t('raw.all')} onClick={() => setStand({ dialog: 'channels' })}><span>{t('raw.count')}</span> <Icon name="expand" /></button></div>
            <div className="row small"><span id="origin">{origin}<Sep />125 {t('hz')}</span><span id="rawScale" /></div>
            <canvas id="traces" className="graph" aria-label={t('raw.aria')} />
          </div>
          <div className="block band alpha">
            <div className="row"><h2><b><Icon name="alpha" /></b> {t('band.alpha')} <small>{t('band.alphaRange')}</small></h2><BandTools band={1} solo={solo} /></div>
            <div className="reading"><strong id="alpha" /> {t('uv2')}</div>
            <BandPlot id="alphaGraph" label={t('band.alphaAria')} />
            <div className="row effects"><span title={t(effects[mode])}><Icon name="expand" /><span id="alphaEffect">{t(shortEffects[mode])}</span><b id="alphaShape" /></span><span title={t('effect.chord')}><Icon name="note" />{t('eff.chord')}<b id="alphaLevel" /></span></div>
          </div>
          <div className="block band beta">
            <div className="row"><h2><b><Icon name="beta" /></b> {t('band.beta')} <small>{t('band.betaRange')}</small></h2><BandTools band={2} solo={solo} /></div>
            <div className="reading"><strong id="beta" /> {t('uv2')}</div>
            <BandPlot id="betaGraph" label={t('band.betaAria')} />
            <div className="row effects"><span title={t('effect.glow')}><Icon name="sun" />{t('eff.glow')}<b id="betaGlow" /></span><span title={t('effect.harmonic')}><Icon name="note" />{t('eff.harmonic')}<b id="betaLevel" /></span></div>
          </div>
        </aside>
      </div>
      <footer>
        <div id="transport">
          <button id="play" aria-label={t(playing ? 'pause' : 'play')} title={t(playing ? 'pause.title' : 'play.title')} onClick={() => engine.toggle()}><Icon name={playing ? 'pause' : 'play'} /></button>
          <button id="reset" title={t('reset.title')} aria-label={t('reset')} onClick={() => engine.seek(0)}><Icon name="reset" /></button>
        </div>
        <span id="time" />
        <div id="timeline">
          <canvas id="bars" />
          <input id="seek" type="range" min="0" max={duration} step="0.04" defaultValue="0" aria-label={t('seek')} onInput={e => engine.seek(+e.currentTarget.value)} />
          <div id="marks" className={kind === 'synthetic' ? 'many' : ''}>
            {marks.map(([at, label], k) => <button key={kind + '-' + k} title={t('goto', { t: fmt(at, 1) })} style={{ left: at / duration * 100 + '%' }} data-t={at} onClick={() => engine.seek(at)}>{label}</button>)}
          </div>
        </div>
        <span id="endtime">{clock(duration)}</span>
        <div className="volume">
          <button id="sound" title={t('sound')} aria-label={t(muted ? 'sound.on' : 'sound.off')} onClick={() => engine.toggleSound()}><Icon name={muted ? 'mute' : 'sound'} /></button>
          <input id="gain" aria-label={t('gain')} type="range" min="0" max="100" defaultValue="62" onInput={() => engine.volume()} />
        </div>
      </footer>
    </main>
  )
}

