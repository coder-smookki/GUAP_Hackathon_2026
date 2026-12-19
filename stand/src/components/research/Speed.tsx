'use client'
/**
 * «Звук и скорость» (tasks 1.1 and 1.2): speed and memory of the m1 pipeline before and after,
 * PCM parity, flash-to-tone shifts per event, correlations after decoding, the comparison with
 * other teams (our measurement apart from team reports) and the loudness-matched variation.
 * Every value comes from m1.json; without it the section shows that the data was not collected.
 */
import { BarsH, BarsV, Lines, Strip } from '@/lib/charts'
import { useExport } from '@/lib/research-data'
import { parseM1 } from '@/lib/research-parse'
import { Badge, DataTable, Fallback, OkMark, Panel, Source, useNum, useRT } from './common'

/** Pairs of table and measured curves shown for one record. */
const CURVES: [string, string, string][] = [['width', 'width_px', 'spd.c.width'], ['contrast', 'contrast_px', 'spd.c.contrast'], ['chord', 'chord_wav', 'spd.c.chord'], ['brightness', 'brightness_wav', 'spd.c.brightness']]

/** Speed and synchronisation section of the m1 experiment. */
export function SpeedMain() {
  const t = useRT(), num = useNum()
  const exp = useExport('m1', parseM1)
  if (exp.status !== 'ok') return <div className="rx-solo"><div className="rx-head"><h2>{t('spd.title')}</h2><Badge kind="exp" /></div><Fallback load={exp} name="m1" /></div>
  const e = exp.data
  const sp = e.speed, pa = e.parity, sy = e.sync, co = e.corr, va = e.variation
  const sci = (v: number) => (v === 0 ? '0' : v.toExponential(1).replace('.', t('dec')))
  return (
    <div className="rx-grid">
      <div className="rx-panel wide rx-kpis-row">
        <div className="rx-head"><h3>{t('spd.title')}</h3><Badge kind="exp" /></div>
        <div className="rx-kpis">
          {sp && <div className="rx-kpi"><small>{t('spd.k.speed')}</small><b>{num(sp.speedupMedian, 2)}x</b><span>{num(sp.before.median_ms, 1)} - {num(sp.after.median_ms, 1)} {t('unit.ms')}</span></div>}
          {sp && <div className="rx-kpi"><small>{t('spd.k.p95')}</small><b>{num(sp.speedupP95, 2)}x</b><span>{num(sp.before.p95_ms, 1)} - {num(sp.after.p95_ms, 1)} {t('unit.ms')}</span></div>}
          {sp && <div className="rx-kpi"><small>{t('spd.k.mem')}</small><b>{num(sp.memoryPct, 1)} %</b><span>{num(sp.before.peak_mib, 1)} - {num(sp.after.peak_mib, 1)} MiB</span></div>}
          {pa && <div className="rx-kpi"><small>PCM16</small><b className={pa.pcmDiffs === 0 ? 'good' : 'accent'}>{pa.pcmDiffs}</b><span>{t('spd.k.pcm', { n: num(pa.samples, 0) })}</span></div>}
          {sy && <div className="rx-kpi"><small>{t('spd.k.shift')}</small><b className={sy.maxShift === 0 ? 'good' : 'accent'}>{num(sy.maxShift, 2)} {t('unit.ms')}</b><span>FFmpeg {sy.ffmpeg}</span></div>}
        </div>
        <p className="rx-cap"><OkMark ok={e.accepted === true} />{e.accepted ? t('spd.accepted', { d: e.defaultMethod }) : t('spd.rejected', { d: e.defaultMethod })} {sp?.device && t('spd.device', { d: sp.device, r: sp.record, n: sp.pairs })}</p>
        {e.criterion && <details className="rx-crit"><summary>{t('criterion')}</summary><p>{e.criterion}</p></details>}
      </div>
      {sp && <Panel title={t('spd.p.time')} kind="exp" caption={t('spd.scope')}
        table={<DataTable head={[t('spd.metric'), t('spd.before'), t('spd.after')]} num={[false, true, true]} rows={Object.keys(sp.before).filter(k => k !== 'n').map(k => [k, num(sp.before[k], 2), num(sp.after[k] ?? NaN, 2)])} />}>
        <BarsH title={t('spd.p.time')} desc={t('spd.p.timeDesc')} unit={t('unit.ms')} fmt={v => num(v, 1)}
          rows={[{ id: 'med', label: t('spd.median'), values: [sp.before.median_ms, sp.after.median_ms] }, { id: 'p95', label: 'p95', values: [sp.before.p95_ms, sp.after.p95_ms] }]}
          series={[{ label: t('spd.before'), tone: 'soft', fill: 'hatch' }, { label: t('spd.after'), tone: 'a' }]} />
        <Strip title={t('spd.p.runs', { n: sp.runsBefore.length })} desc={t('spd.p.runsDesc')} unit={t('unit.ms')} fmt={v => num(v, 0)}
          groups={[{ id: 'b', label: t('spd.before'), values: sp.runsBefore, tone: 'soft' }, { id: 'a', label: t('spd.after'), values: sp.runsAfter, tone: 'a' }]} />
      </Panel>}
      {sp && <Panel title={t('spd.p.stages')} kind="exp" caption={t('spd.p.stagesCap')}
        table={<DataTable head={[t('spd.stage'), t('spd.before'), t('spd.after')]} num={[false, true, true]} rows={Object.keys(sp.stagesBefore).map(k => [k, num(sp.stagesBefore[k], 3), num(sp.stagesAfter[k] ?? NaN, 3)])} />}>
        <BarsH title={t('spd.p.stages')} desc={t('spd.p.stagesDesc')} unit={t('unit.ms')} fmt={v => num(v, 1)}
          rows={Object.keys(sp.stagesBefore).map(k => ({ id: k, label: t('spd.st.' + k) === 'spd.st.' + k ? k : t('spd.st.' + k), values: [sp.stagesBefore[k], sp.stagesAfter[k] ?? null] }))}
          series={[{ label: t('spd.before'), tone: 'soft', fill: 'hatch' }, { label: t('spd.after'), tone: 'a' }]} />
        <BarsH title={t('spd.p.mem')} desc={t('spd.p.memDesc')} unit="MiB" fmt={v => num(v, 1)}
          rows={[{ id: 'mem', label: t('spd.peak'), values: [sp.before.peak_mib, sp.after.peak_mib] }]}
          series={[{ label: t('spd.before'), tone: 'soft', fill: 'hatch' }, { label: t('spd.after'), tone: 'a' }]} />
      </Panel>}
      {sy && <Panel title={t('spd.p.sync')} kind="exp" caption={t('spd.p.syncCap', { f: sy.ffmpeg, u: num(sy.uncertainty, 3), e: sy.events.map(v => num(v, 0)).join(', ') })}
        table={<DataTable head={[t('spd.event'), t('spd.withEdit'), t('spd.noEdit'), t('spd.wavVideo'), t('spd.records')]} num={[true, true, true, true, true]}
          rows={sy.perEvent.map(r => [num(r.event, 0) + ' ' + t('unit.s'), num(r.shift, 3), num(r.noEdit, 3), num(r.wav, 3), r.records])} />}>
        <BarsV title={t('spd.p.sync')} desc={t('spd.p.syncDesc')} unit={t('spd.shiftUnit')} fmt={v => num(v, 2)}
          cols={sy.perEvent.map(r => ({ id: 'e' + r.event, label: num(r.event, 0) + ' ' + t('unit.s'), values: [r.shift, r.noEdit, r.wav] }))}
          series={[{ label: t('spd.withEdit'), tone: 'a' }, { label: t('spd.noEdit'), tone: 'b', fill: 'hatch' }, { label: t('spd.wavVideo'), tone: 'sky', fill: 'dots' }]} />
      </Panel>}
      {(co || pa) && <Panel title={t('spd.p.corr')} kind="exp" caption={t('spd.p.corrCap')}>
        <DataTable head={[t('spd.metric'), t('spd.value')]} num={[false, true]} rows={[
          ...(co ? [[t('spd.r.video'), num(co.videoR, 6)], [t('spd.r.audio'), num(co.audioR, 6)], ['D', num(co.d, 3)], [t('spd.r.videoDec'), num(co.videoDecodedMin, 4)],
            [t('spd.r.wav'), num(co.audioWavMin, 4)], [t('spd.r.aac'), num(co.audioAacMin, 4)], [t('spd.clipped'), co.clipped], [t('spd.wavPeak'), num(co.peak, 3)]] : []),
          ...(pa ? [[t('spd.maxPower'), sci(pa.maxPowerDiff)], [t('spd.maxAudio'), sci(pa.maxAudioDiff)], [t('spd.warnings'), pa.warnings]] : []),
        ]} />
      </Panel>}
      {e.teams.length > 0 && <Panel title={t('spd.p.teams')} kind="exp" wide caption={t('spd.p.teamsCap')}
        table={<DataTable head={[t('spd.team'), t('spd.source'), t('spd.note')]} rows={e.teams.map(r => [r.team, t('spd.src.' + r.source) === 'spd.src.' + r.source ? r.source : t('spd.src.' + r.source), r.note])} />}>
        <div className="rx-scroll"><DataTable head={[t('spd.team'), t('spd.source'), 'r 1.1', 'r 1.2', 'D 1.1', 'D 1.2', t('spd.shiftCol'), t('spd.noEdit')]} num={[false, false, true, true, true, true, true, true]}
          rows={e.teams.map(r => [r.team, t('spd.src.' + r.source) === 'spd.src.' + r.source ? r.source : t('spd.src.' + r.source), r.rVideo == null ? '-' : num(r.rVideo, 4), r.rAudio == null ? '-' : num(r.rAudio, 4),
            r.dVideo == null ? '-' : num(r.dVideo, 2), r.dAudio == null ? '-' : num(r.dAudio, 2), r.shift == null ? '-' : num(r.shift, 2), r.shiftNoEdit == null ? '-' : num(r.shiftNoEdit, 2)])} /></div>
        <BarsH title={t('spd.p.teamsR')} desc={t('spd.p.teamsDesc')} unit="r 1.2" fmt={v => num(v, 4)}
          rows={e.teams.map((r, i) => ({ id: 'tm' + i, label: r.team + ' (' + (t('spd.src.' + r.source) === 'spd.src.' + r.source ? r.source : t('spd.src.' + r.source)) + ')', values: [r.rVideo, r.rAudio] }))}
          series={[{ label: 'r 1.1', tone: 'a' }, { label: 'r 1.2', tone: 'b', fill: 'hatch' }]} />
      </Panel>}
      {e.curves && <Panel title={t('spd.p.curves', { r: e.curves.record })} kind="exp" wide caption={t('spd.p.curvesCap')}>
        <div className="rx-pair">
          {CURVES.filter(([a, b]) => e.curves!.series[a] && e.curves!.series[b]).map(([a, b, k]) => (
            <Lines key={a} title={t(k)} desc={t('spd.p.curvesDesc')} unitX={t('unit.s')} unitY={t(k)} fmtX={v => num(v, 0)} fmtY={v => num(v, Math.abs(e.curves!.series[a][0] ?? 0) < 2 ? 2 : 0)} height={200}
              series={[{ label: t('spd.table'), tone: 'a', points: e.curves!.series[a].map((v, i) => [e.curves!.t[i], v] as [number, number]) },
                { label: t('spd.measured'), tone: 'b', dash: 'dash', points: e.curves!.series[b].map((v, i) => [e.curves!.t[i], v] as [number, number]) }]} />
          ))}
        </div>
      </Panel>}
      {va && <Panel title={t('spd.p.var')} kind="exp" caption={va.criterion}>
        <p className="rx-verdict"><OkMark ok={va.accepted === true} />{va.accepted ? t('spd.varOk') : t('spd.varNo')}</p>
        <DataTable head={[t('spd.metric'), t('spd.value')]} num={[false, true]} rows={[
          ['ΔRMS, dB', num(va.deltaRmsDb, 2)], ['ΔLUFS', num(va.deltaLufs, 2)], ['LUFS', num(va.lufs, 1)], [t('spd.varPeak'), num(va.peak, 3) + ' / ' + num(va.peakOriginal, 3)],
          ['r ' + t('spd.c.chord'), num(va.rChord, 4)], ['r ' + t('spd.c.brightness'), num(va.rBrightness, 4)]]} />
      </Panel>}
      {Object.keys(e.versions).length > 0 && <p className="rx-src">{Object.entries(e.versions).map(([k, v]) => k + ' ' + v).join(' · ')}</p>}
      <Source name="m1" code={e.code} />
    </div>
  )
}
