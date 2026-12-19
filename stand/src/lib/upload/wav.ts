/** Mono PCM16 WAV files at 24 kHz, the format of the stand tracks. */
import { SR } from './spec'

/** A complete RIFF/WAVE file of one PCM16 channel. */
export function wavFile(pcm: Int16Array, rate = SR): ArrayBuffer {
  const buf = new ArrayBuffer(44 + pcm.length * 2), v = new DataView(buf)
  const text = (at: number, s: string) => { for (let i = 0; i < s.length; i++) v.setUint8(at + i, s.charCodeAt(i)) }
  text(0, 'RIFF'); v.setUint32(4, 36 + pcm.length * 2, true); text(8, 'WAVE')
  text(12, 'fmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true)
  v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true)
  text(36, 'data'); v.setUint32(40, pcm.length * 2, true)
  new Int16Array(buf, 44).set(pcm)
  return buf
}

/** PCM samples of a WAV produced by wavFile. */
export function wavSamples(buf: ArrayBuffer): Int16Array {
  return new Int16Array(buf, 44, (buf.byteLength - 44) / 2)
}
