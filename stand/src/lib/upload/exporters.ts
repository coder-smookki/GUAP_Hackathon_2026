'use client'
/**
 * Files the visitor can download, all produced locally from data already in the page:
 * the sample CSV (the open real record 304d4d18aa91 that the stand ships), the curves of the
 * uploaded record in the column format of visual_params.csv/audio_params.csv, and the WAV mix.
 */
import type { Signal } from '@/lib/types'
import { FS } from './spec'

/** Save a Blob under a generic file name through a temporary link; the URL is revoked afterwards. */
export function download(blob: Blob, name: string) {
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url; a.download = name; a.rel = 'noopener'; a.style.display = 'none'
  document.body.appendChild(a)
  a.click()
  a.remove()
  setTimeout(() => URL.revokeObjectURL(url), 4000)
}

/** CSV v1 text of a record: header t,<channels>, time with 3 decimals, values as shipped. */
export function sampleCsv(r: Signal): string {
  const lines = ['t,' + r.channels.join(',')]
  const n = r.raw[0].length
  for (let i = 0; i < n; i++) {
    let line = (i / FS).toFixed(3)
    for (let c = 0; c < r.channels.length; c++) line += ',' + r.raw[c][i]
    lines.push(line)
  }
  return lines.join('\n') + '\n'
}

/** Curves of a record: time, both band powers and the four parameters of make_params. */
export function curvesCsv(r: Signal): string {
  const lines = ['time_s,alpha_uV2,beta_uV2,width,contrast,chord,brightness']
  for (let i = 0; i < r.alpha.length; i++) {
    lines.push([(i / 25).toFixed(2), r.alpha[i], r.beta[i], r.width[i].toFixed(6), r.contrast[i].toFixed(6), r.chord[i].toFixed(6), r.brightness[i].toFixed(6)].join(','))
  }
  return lines.join('\n') + '\n'
}
