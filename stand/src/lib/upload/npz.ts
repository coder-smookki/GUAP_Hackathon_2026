/**
 * Safe reader of the numeric NPZ of the art module (np.savez of x, fs, channels, units).
 * The ZIP container is parsed here without third-party code: sizes, member count and names are
 * checked from the central directory before any buffer is allocated; only stored and deflate
 * members are accepted; deflate is undone by the browser DecompressionStream('deflate-raw')
 * with a hard output limit; CRC-32 is verified. The .npy headers are parsed as plain text with
 * an allowlist of dtypes and shapes; object arrays, pickles, nested archives and unknown members
 * are rejected. Nothing from the file is ever executed.
 */
import { checkAmplitudes } from './validate'
import { ART_CHANNELS, FS, MAX_BYTES, SAMPLES, fail, type Recording } from './spec'

/** Members of the art schema and their largest accepted uncompressed size in bytes. */
const MEMBERS: Record<string, number> = { 'x.npy': 4096 + 10 * SAMPLES * 8, 'fs.npy': 4096, 'channels.npy': 4096, 'units.npy': 4096 }
const MAX_ENTRIES = 16
const MAX_TOTAL = 1024 * 1024

/** Decompressor of raw deflate data with a known output size. */
export type Inflate = (data: Uint8Array, size: number) => Promise<Uint8Array>

/** One member as listed in the central directory. */
interface Entry { name: string; method: number; flags: number; crc: number; csize: number; usize: number; offset: number }

/** Parsed .npy header and payload. */
interface Npy { descr: string; fortran: boolean; shape: number[]; data: Uint8Array }

let crcTable: Uint32Array | null = null

/** CRC-32 (IEEE 802.3) of a byte array. */
export function crc32(b: Uint8Array): number {
  if (!crcTable) {
    crcTable = new Uint32Array(256)
    for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; crcTable[n] = c >>> 0 }
  }
  let c = 0xffffffff
  for (let i = 0; i < b.length; i++) c = crcTable[(c ^ b[i]) & 0xff] ^ (c >>> 8)
  return (c ^ 0xffffffff) >>> 0
}

/** Inflate raw deflate data with the browser stream API, stopping as soon as the output exceeds size. */
export const browserInflate: Inflate = async (data, size) => {
  let ds: DecompressionStream
  try {
    ds = new DecompressionStream('deflate-raw' as CompressionFormat)
  } catch {
    return fail('inflate', { params: { reason: 'unsupported' } })
  }
  const reader = new Blob([data as BlobPart]).stream().pipeThrough(ds).getReader()
  const out = new Uint8Array(size)
  let off = 0
  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      if (off + value.length > size) { await reader.cancel().catch(() => undefined); fail('zipSize', { params: { limit: size } }) }
      out.set(value, off)
      off += value.length
    }
  } catch (e) {
    if (e && typeof e === 'object' && 'issue' in e) throw e
    fail('inflate', { params: { reason: 'corrupt' } })
  }
  if (off !== size) fail('zipSize', { params: { limit: size, got: off } })
  return out
}

/** Read the central directory and check every limit before touching member data. */
function directory(b: Uint8Array): Entry[] {
  const v = new DataView(b.buffer, b.byteOffset, b.byteLength)
  let eocd = -1
  for (let i = b.length - 22; i >= Math.max(0, b.length - 22 - 65535); i--) {
    if (v.getUint32(i, true) === 0x06054b50) { eocd = i; break }
  }
  if (eocd < 0) fail('zip', { params: { reason: 'eocd' } })
  const disk = v.getUint16(eocd + 4, true), cdDisk = v.getUint16(eocd + 6, true)
  const count = v.getUint16(eocd + 10, true), cdSize = v.getUint32(eocd + 12, true), cdOffset = v.getUint32(eocd + 16, true)
  if (disk || cdDisk || count === 0xffff || cdSize === 0xffffffff || cdOffset === 0xffffffff) fail('zip', { params: { reason: 'zip64' } })
  if (count > MAX_ENTRIES) fail('zipMember', { params: { count } })
  if (cdOffset + cdSize > eocd) fail('zip', { params: { reason: 'directory' } })
  const entries: Entry[] = []
  let p = cdOffset, total = 0
  for (let k = 0; k < count; k++) {
    if (p + 46 > eocd || v.getUint32(p, true) !== 0x02014b50) fail('zip', { params: { reason: 'directory' } })
    const flags = v.getUint16(p + 8, true), method = v.getUint16(p + 10, true), crc = v.getUint32(p + 16, true)
    const csize = v.getUint32(p + 20, true), usize = v.getUint32(p + 24, true)
    const nlen = v.getUint16(p + 28, true), xlen = v.getUint16(p + 30, true), clen = v.getUint16(p + 32, true), offset = v.getUint32(p + 42, true)
    if (p + 46 + nlen > eocd) fail('zip', { params: { reason: 'directory' } })
    const name = new TextDecoder('utf-8', { fatal: false }).decode(b.subarray(p + 46, p + 46 + nlen))
    p += 46 + nlen + xlen + clen
    const shown = name.slice(0, 60)
    if (/\.(npz|zip|gz|bz2|xz|tar|7z|rar)$/i.test(name)) fail('zipNested', { column: shown })
    if (name.includes('/') || name.includes('\\') || name.includes('..') || !(name in MEMBERS)) fail('zipMember', { column: shown })
    if (entries.some(e => e.name === name)) fail('zipMember', { column: shown, params: { duplicate: 1 } })
    if (flags & 1) fail('zipMethod', { column: shown, params: { method: 'encrypted' } })
    if (method !== 0 && method !== 8) fail('zipMethod', { column: shown, params: { method } })
    if (csize === 0xffffffff || usize === 0xffffffff) fail('zip', { params: { reason: 'zip64' } })
    if (usize > MEMBERS[name]) fail('zipSize', { column: shown, params: { limit: MEMBERS[name], got: usize } })
    if (method === 0 && csize !== usize) fail('zip', { column: shown, params: { reason: 'stored size' } })
    if (method === 8 && csize > usize + 1024) fail('zipSize', { column: shown, params: { limit: usize + 1024, got: csize } })
    total += usize
    if (total > MAX_TOTAL) fail('zipSize', { params: { limit: MAX_TOTAL, got: total } })
    entries.push({ name, method, flags, crc, csize, usize, offset })
  }
  for (const need of Object.keys(MEMBERS)) if (!entries.some(e => e.name === need)) fail('zipMember', { column: need, params: { missing: 1 } })
  return entries
}

/** Bytes of one member after the local header, decompressed and CRC-checked. */
async function member(b: Uint8Array, e: Entry, inflate: Inflate): Promise<Uint8Array> {
  const v = new DataView(b.buffer, b.byteOffset, b.byteLength)
  if (e.offset + 30 > b.length || v.getUint32(e.offset, true) !== 0x04034b50) fail('zip', { column: e.name, params: { reason: 'local header' } })
  const nlen = v.getUint16(e.offset + 26, true), xlen = v.getUint16(e.offset + 28, true)
  const local = new TextDecoder().decode(b.subarray(e.offset + 30, e.offset + 30 + nlen))
  if (local !== e.name) fail('zip', { column: e.name, params: { reason: 'name mismatch' } })
  const start = e.offset + 30 + nlen + xlen
  if (start + e.csize > b.length) fail('zip', { column: e.name, params: { reason: 'truncated' } })
  const raw = b.subarray(start, start + e.csize)
  const data = e.method === 0 ? raw.slice() : await inflate(raw, e.usize)
  if (crc32(data) !== e.crc) fail('zipCrc', { column: e.name })
  if (data.length >= 4 && data[0] === 0x50 && data[1] === 0x4b && data[2] === 3 && data[3] === 4) fail('zipNested', { column: e.name })
  return data
}

/** Parse a .npy payload: magic, version, a literal header dict with descr, fortran_order and shape. */
function npy(name: string, d: Uint8Array): Npy {
  if (d.length && d[0] === 0x80) fail('pickle', { column: name })
  const magic = [0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59]
  if (d.length < 10 || magic.some((m, i) => d[i] !== m)) fail('npy', { column: name, params: { reason: 'magic' } })
  const major = d[6], v = new DataView(d.buffer, d.byteOffset, d.byteLength)
  if (major < 1 || major > 3) fail('npy', { column: name, params: { reason: 'version' } })
  const hlen = major === 1 ? v.getUint16(8, true) : v.getUint32(8, true), hstart = major === 1 ? 10 : 12
  if (hlen > 4096 || hstart + hlen > d.length) fail('npy', { column: name, params: { reason: 'header' } })
  const header = new TextDecoder(major === 3 ? 'utf-8' : 'latin1').decode(d.subarray(hstart, hstart + hlen)).trim()
  const m = /^\{\s*'descr'\s*:\s*'([^']{1,16})'\s*,\s*'fortran_order'\s*:\s*(True|False)\s*,\s*'shape'\s*:\s*\(([0-9,\s]*)\)\s*,?\s*\}$/.exec(header)
  if (!m) {
    if (/'descr'\s*:\s*'\|?O/.test(header) || /'descr'\s*:\s*\[/.test(header)) fail('dtype', { column: name, params: { descr: 'object/structured' } })
    fail('npy', { column: name, params: { reason: 'header' } })
  }
  const descr = m[1]
  if (/O/.test(descr)) fail('dtype', { column: name, params: { descr } })
  const shape = m[3].split(',').map(s => s.trim()).filter(Boolean).map(Number)
  if (shape.some(n => !Number.isInteger(n) || n < 0 || n > 1e6)) fail('shape', { column: name })
  return { descr, fortran: m[2] === 'True', shape, data: d.subarray(hstart + hlen) }
}

/** Decode a fixed-width string array (<U or |S) of a given element count. */
function strings(a: Npy, count: number, name: string): string[] {
  const u = /^<U(\d{1,2})$/.exec(a.descr), s = /^\|S(\d{1,2})$/.exec(a.descr)
  if (!u && !s) fail(a.descr.startsWith('>') ? 'endian' : 'dtype', { column: name, params: { descr: a.descr } })
  const width = +(u ?? s)![1], size = u ? 4 * width : width
  if (a.data.length !== size * count) fail('shape', { column: name })
  const out: string[] = []
  const v = new DataView(a.data.buffer, a.data.byteOffset, a.data.byteLength)
  for (let i = 0; i < count; i++) {
    let str = ''
    for (let k = 0; k < width; k++) {
      const code = u ? v.getUint32(i * size + 4 * k, true) : a.data[i * size + k]
      if (code === 0) break
      if (code > 0x10ffff) fail('npy', { column: name, params: { reason: 'text' } })
      str += String.fromCodePoint(code)
    }
    out.push(str)
  }
  return out
}

/** Parse and validate an NPZ file of the art schema. */
export async function parseNpz(b: Uint8Array, inflate: Inflate = browserInflate): Promise<Recording> {
  if (b.length > MAX_BYTES) fail('tooBig', { params: { size: b.length, limit: MAX_BYTES } })
  const entries = directory(b)
  const arrays: Record<string, Npy> = {}
  for (const e of entries) arrays[e.name] = npy(e.name, await member(b, e, inflate))
  const fsA = arrays['fs.npy']
  if (fsA.shape.length !== 0) fail('shape', { column: 'fs.npy' })
  const fv = new DataView(fsA.data.buffer, fsA.data.byteOffset, fsA.data.byteLength)
  const readers: Record<string, [number, () => number]> = {
    '<i8': [8, () => Number(fv.getBigInt64(0, true))], '<i4': [4, () => fv.getInt32(0, true)], '<i2': [2, () => fv.getInt16(0, true)],
    '<u2': [2, () => fv.getUint16(0, true)], '<f8': [8, () => fv.getFloat64(0, true)], '<f4': [4, () => fv.getFloat32(0, true)],
  }
  const reader = readers[fsA.descr]
  if (!reader) fail(fsA.descr.startsWith('>') ? 'endian' : 'dtype', { column: 'fs.npy', params: { descr: fsA.descr } })
  if (fsA.data.length !== reader[0]) fail('shape', { column: 'fs.npy' })
  const fs = reader[1]()
  if (fs !== FS) fail('fs', { column: 'fs.npy', params: { value: Number.isFinite(fs) ? fs : String(fs) } })
  const unitsA = arrays['units.npy']
  if (unitsA.shape.length !== 0) fail('shape', { column: 'units.npy' })
  const units = strings(unitsA, 1, 'units.npy')[0]
  if (!['uV', '\u00b5V', '\u03bcV'].includes(units)) fail('npzUnits', { column: 'units.npy', params: { value: units.slice(0, 12) } })
  const chA = arrays['channels.npy']
  if (chA.shape.length !== 1 || chA.shape[0] !== 10) fail('npzChannels', { column: 'channels.npy', params: { count: chA.shape.join('x') || '0' } })
  const names = strings(chA, 10, 'channels.npy')
  const order = names.map(n => ART_CHANNELS.indexOf(n))
  const missing = ART_CHANNELS.filter(c => !names.includes(c))
  if (order.some(o => o < 0) || new Set(order).size !== 10) fail('npzChannels', { column: 'channels.npy', params: { missing: missing.join(', ') || '-' } })
  const xA = arrays['x.npy']
  const item = xA.descr === '<f4' ? 4 : xA.descr === '<f8' ? 8 : 0
  if (!item) fail(/^>[fi]/.test(xA.descr) ? 'endian' : 'dtype', { column: 'x.npy', params: { descr: xA.descr } })
  if (xA.shape.length !== 2 || xA.shape[0] !== 10 || xA.shape[1] !== SAMPLES) fail('shape', { column: 'x.npy', params: { shape: xA.shape.join('x') } })
  if (xA.data.length !== 10 * SAMPLES * item) fail('shape', { column: 'x.npy', params: { shape: xA.shape.join('x') } })
  const xv = new DataView(xA.data.buffer, xA.data.byteOffset, xA.data.byteLength)
  const x = ART_CHANNELS.map(() => new Float64Array(SAMPLES))
  for (let c = 0; c < 10; c++) {
    const dst = x[order[c]]
    for (let i = 0; i < SAMPLES; i++) {
      const at = (xA.fortran ? i * 10 + c : c * SAMPLES + i) * item
      const val = item === 4 ? xv.getFloat32(at, true) : xv.getFloat64(at, true)
      if (!Number.isFinite(val)) fail('nonFinite', { column: names[c], columnIndex: c + 1, params: { sample: i } })
      dst[i] = val
    }
  }
  const warnings = checkAmplitudes(x, () => undefined)
  return { format: 'npz', x, t0: 0, warnings }
}
