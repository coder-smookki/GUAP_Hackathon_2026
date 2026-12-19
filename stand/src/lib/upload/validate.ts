/**
 * Checks shared by CSV and NPZ input after the values are read: finiteness is checked by the
 * readers; here the amplitude checks run on the complete record. Nothing is scaled or converted:
 * a record that does not look like microvolts is rejected with a hint, never rescaled.
 */
import { ARTEFACT_UV, ART_CHANNELS, FLAT_UV, RANGE_MAX_UV, UNITS_MIN_UV, fail, type UploadWarning } from './spec'

/** Mean of one channel. */
function mean(v: Float64Array): number {
  let s = 0
  for (let i = 0; i < v.length; i++) s += v[i]
  return s / v.length
}

/**
 * Validate amplitudes of ten channels in canonical order.
 * Order of checks: exactly constant channel, scale that cannot be uV, impossible values,
 * flat channel, then artefact warnings. rowOf maps a sample index to a file line number
 * (CSV) or returns undefined (NPZ).
 */
export function checkAmplitudes(x: Float64Array[], rowOf: (i: number) => number | undefined): UploadWarning[] {
  const means = x.map(mean)
  const ptp = x.map(v => { let lo = Infinity, hi = -Infinity; for (let i = 0; i < v.length; i++) { if (v[i] < lo) lo = v[i]; if (v[i] > hi) hi = v[i] } return hi - lo })
  ptp.forEach((p, c) => { if (p === 0) fail('flat', { column: ART_CHANNELS[c], columnIndex: c + 2, params: { ptp: 0 } }) })
  const dev = new Float64Array(x.length * x[0].length)
  let k = 0
  for (let c = 0; c < x.length; c++) for (let i = 0; i < x[c].length; i++) dev[k++] = Math.abs(x[c][i] - means[c])
  const sorted = dev.slice().sort()
  const p99 = sorted[Math.min(sorted.length - 1, Math.floor(0.99 * (sorted.length - 1)))]
  if (p99 < UNITS_MIN_UV) fail('units', { params: { p99: +p99.toPrecision(3) } })
  for (let c = 0; c < x.length; c++) {
    for (let i = 0; i < x[c].length; i++) {
      if (Math.abs(x[c][i] - means[c]) > RANGE_MAX_UV) fail('range', { row: rowOf(i), column: ART_CHANNELS[c], columnIndex: c + 2, params: { value: +x[c][i].toPrecision(6) } })
    }
  }
  ptp.forEach((p, c) => { if (p < FLAT_UV) fail('flat', { column: ART_CHANNELS[c], columnIndex: c + 2, params: { ptp: +p.toPrecision(3) } }) })
  const warnings: UploadWarning[] = []
  let count = 0
  const names: string[] = []
  for (let c = 0; c < x.length; c++) {
    let n = 0
    for (let i = 0; i < x[c].length; i++) if (Math.abs(x[c][i] - means[c]) > ARTEFACT_UV) n++
    if (n) { count += n; names.push(ART_CHANNELS[c]) }
  }
  if (count) warnings.push({ code: 'artefact', params: { count, channels: names.join(', '), limit: ARTEFACT_UV } })
  return warnings
}
