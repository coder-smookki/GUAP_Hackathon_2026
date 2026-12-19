/**
 * Reader of the CSV format v1 of "Мой файл": UTF-8, comma separator, dot decimals, a header with
 * t (seconds) and the ten art channels Fz,F3,F4,C3,C4,P3,P4,O1,O2,Oz in uV, 125 Hz, 30 s,
 * exactly 3750 data rows. Columns may come in any order and are matched by name
 * (case-insensitive). Every problem stops the reading with the file line, the column and a code;
 * nothing partially read leaves this module.
 */
import { checkAmplitudes } from './validate'
import { ART_CHANNELS, DRIFT_TOLERANCE_S, FS, SAMPLES, STEP_TOLERANCE, fail, type Recording, type UploadWarning } from './spec'

const NUMBER = /^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/
const NOT_FINITE = /^[+-]?(nan|inf|infinity)$/i

/** Remove spaces and one pair of surrounding double quotes. */
function cell(s: string): string {
  s = s.trim()
  return s.length >= 2 && s[0] === '"' && s[s.length - 1] === '"' ? s.slice(1, -1).trim() : s
}

/** Decode strict UTF-8; the byte order mark is dropped by TextDecoder. */
export function decodeUtf8(bytes: Uint8Array): string {
  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(bytes)
  } catch {
    return fail('encoding')
  }
}

/** Parse and validate a CSV file given as bytes. */
export function parseCsv(bytes: Uint8Array): Recording {
  if (!bytes.length) fail('empty')
  const text = decodeUtf8(bytes)
  if (text.includes('\u0000')) fail('format')
  const lines = text.split('\n')
  for (let i = 0; i < lines.length; i++) if (lines[i].endsWith('\r')) lines[i] = lines[i].slice(0, -1)
  while (lines.length && !lines[lines.length - 1].trim()) lines.pop()
  if (!lines.length) fail('empty')
  const header = lines[0]
  if (!header.includes(',')) {
    const sep = header.includes(';') ? ';' : header.includes('\t') ? 'TAB' : ''
    if (sep) fail('separator', { row: 1, params: { found: sep } })
  }
  const names = header.split(',').map(cell)
  const index = new Map<string, number>()
  const canon = new Map(ART_CHANNELS.map(c => [c.toLowerCase(), c]))
  let timeCol = -1
  names.forEach((raw, j) => {
    const low = raw.toLowerCase()
    const name = low === 't' ? 't' : canon.get(low)
    if (!name) fail('unknownColumn', { row: 1, column: raw.slice(0, 40), columnIndex: j + 1 })
    if (name === 't') {
      if (timeCol >= 0) fail('duplicate', { row: 1, column: 't', columnIndex: j + 1, params: { first: timeCol + 1 } })
      timeCol = j
      return
    }
    if (index.has(name)) fail('duplicate', { row: 1, column: name, columnIndex: j + 1, params: { first: index.get(name)! + 1 } })
    index.set(name, j)
  })
  if (timeCol < 0) fail('missingTime', { row: 1 })
  const missing = ART_CHANNELS.filter(c => !index.has(c))
  if (missing.length) fail('missingChannel', { row: 1, params: { names: missing.join(', '), count: missing.length } })
  const rows = lines.length - 1
  if (rows < SAMPLES) fail('rowsFew', { params: { got: rows, need: SAMPLES } })
  if (rows > SAMPLES) fail('rowsMany', { row: SAMPLES + 2, params: { got: rows, need: SAMPLES } })
  const width = names.length
  const t = new Float64Array(SAMPLES)
  const x = ART_CHANNELS.map(() => new Float64Array(SAMPLES))
  const target = names.map((name, j) => j === timeCol ? -1 : ART_CHANNELS.indexOf(canon.get(name.toLowerCase())!))
  for (let i = 0; i < SAMPLES; i++) {
    const line = lines[i + 1], row = i + 2
    if (!line.trim()) fail('columns', { row, params: { got: 0, need: width } })
    const fields = line.split(',')
    if (fields.length !== width) {
      if (line.includes(';')) fail('separator', { row, params: { found: ';' } })
      fail(fields.length > width ? 'decimalComma' : 'columns', { row, params: { got: fields.length, need: width } })
    }
    for (let j = 0; j < width; j++) {
      const s = cell(fields[j])
      const column = j === timeCol ? 't' : ART_CHANNELS[target[j]]
      if (!NUMBER.test(s)) {
        if (NOT_FINITE.test(s)) fail('nonFinite', { row, column, columnIndex: j + 1, params: { text: s } })
        fail('value', { row, column, columnIndex: j + 1, params: { text: s.slice(0, 24) } })
      }
      const v = Number(s)
      if (!Number.isFinite(v)) fail('nonFinite', { row, column, columnIndex: j + 1, params: { text: s.slice(0, 24) } })
      if (j === timeCol) t[i] = v
      else x[target[j]][i] = v
    }
  }
  const dt = 1 / FS
  for (let i = 1; i < SAMPLES; i++) {
    const d = t[i] - t[i - 1], row = i + 2
    if (!(d > 0)) fail('timeOrder', { row, column: 't', columnIndex: timeCol + 1, params: { prev: t[i - 1], value: t[i] } })
    if (d > 1.5 * dt) fail('gap', { row, column: 't', columnIndex: timeCol + 1, params: { dt: +(d * 1000).toFixed(3), missing: Math.round(d / dt) - 1 } })
    if (Math.abs(d - dt) > STEP_TOLERANCE * dt) fail('timeStep', { row, column: 't', columnIndex: timeCol + 1, params: { dt: +(d * 1000).toFixed(4) } })
  }
  const span = t[SAMPLES - 1] - t[0], expected = (SAMPLES - 1) * dt
  if (Math.abs(span - expected) > DRIFT_TOLERANCE_S) fail('drift', { column: 't', columnIndex: timeCol + 1, params: { span: +span.toFixed(4), expected: +expected.toFixed(3) } })
  const warnings: UploadWarning[] = checkAmplitudes(x, i => i + 2)
  if (t[0] !== 0) warnings.push({ code: 'offset', params: { t0: +t[0].toFixed(4) } })
  return { format: 'csv', x, t0: t[0], warnings }
}
