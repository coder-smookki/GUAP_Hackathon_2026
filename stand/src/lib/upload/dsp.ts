/**
 * The m1 reference computation (neuroart/m1_av.py) in float64 for the browser.
 *
 * band_reference: windows of 250 samples with step 5, mean removed, periodic Hann window
 * (np.hanning(251)[:-1]), one-sided PSD density |X|^2 / (fs * sum w^2) doubled outside DC and
 * Nyquist, band sums over bins 16..25 (alpha, 8 <= f < 13 Hz) and 26..60 (beta, 13 <= f <= 30 Hz)
 * times 0.5 Hz, mean over the ten channels, then np.interp from window centres (start + 125
 * samples) onto the 25 fps grid with constant ends. make_params: positive linear scaling over the
 * whole record. synth_audio without marker tones: 24 kHz, chord 110/165/220 Hz at the chord level
 * and 880 Hz at the brightness level, both levels interpolated linearly between frames.
 *
 * bandPower evaluates the same Hann-windowed DFT through two exact identities: the periodic Hann
 * window equals 0.5 - 0.25 e^{+i2pi n/N} - 0.25 e^{-i2pi n/N}, so X_hann[k] = 0.5 X[k] - 0.25 X[k-1]
 * - 0.25 X[k+1]; and the rectangular sums X[k] of every window are differences of prefix sums of
 * the modulated signal. Removing the mean changes only bins 0 and 1, outside both bands.
 * bandPowerDirect is the literal per-window transcription kept for the parity check.
 */
import {
  ALPHA_BINS, BETA_BINS, BRIGHT_RANGE, CARRIER_PERIOD, CENTRE, CHORD_HZ, CHORD_PEAK, CHORD_RANGE, C_RANGE, FPS, FS,
  HARMONIC_HZ, HEADROOM, SR, STEP, WIN, W_RANGE, fail,
} from './spec'

/** Periodic Hann window of np.hanning(WIN + 1)[:-1]. */
export function hann(): Float64Array {
  const w = new Float64Array(WIN)
  for (let n = 0; n < WIN; n++) w[n] = 0.5 - 0.5 * Math.cos(2 * Math.PI * n / WIN)
  return w
}

/** PSD scale 2 / (fs * sum w^2) of a one-sided bin outside DC and Nyquist. */
function psdScale(w: Float64Array): number {
  let s = 0
  for (let n = 0; n < WIN; n++) s += w[n] * w[n]
  return 2 / (FS * s)
}

/** Window starts 0, 5, ..., n - 250. */
export function windowStarts(n: number): Int32Array {
  const count = Math.floor((n - WIN) / STEP) + 1
  const s = new Int32Array(count)
  for (let q = 0; q < count; q++) s[q] = q * STEP
  return s
}

/** Alpha and beta power of every window (uV^2), averaged over channels, by the prefix-sum identity. */
export function bandPower(x: Float64Array[]): { alpha: Float64Array; beta: Float64Array } {
  const n = x[0].length, starts = windowStarts(n), nw = starts.length
  const k0 = ALPHA_BINS[0] - 1, k1 = BETA_BINS[1], nk = k1 - k0 + 1
  const scale = psdScale(hann())
  const cos = new Float64Array(WIN), sin = new Float64Array(WIN)
  for (let m = 0; m < WIN; m++) { cos[m] = Math.cos(2 * Math.PI * m / WIN); sin[m] = Math.sin(2 * Math.PI * m / WIN) }
  const alpha = new Float64Array(nw), beta = new Float64Array(nw)
  const pr = new Float64Array(nk * (n + 1)), pi = new Float64Array(nk * (n + 1))
  const dr = new Float64Array(nk), di = new Float64Array(nk)
  for (const xc of x) {
    let mean = 0
    for (let i = 0; i < n; i++) mean += xc[i]
    mean /= n
    for (let b = 0; b < nk; b++) {
      const k = k0 + b, base = b * (n + 1)
      let sr = 0, si = 0, phase = 0
      pr[base] = 0; pi[base] = 0
      for (let m = 0; m < n; m++) {
        const v = xc[m] - mean
        sr += v * cos[phase]; si -= v * sin[phase]
        pr[base + m + 1] = sr; pi[base + m + 1] = si
        phase += k; if (phase >= WIN) phase -= WIN
      }
    }
    for (let q = 0; q < nw; q++) {
      const s = starts[q]
      for (let b = 0; b < nk; b++) {
        const k = k0 + b, base = b * (n + 1)
        const ar = pr[base + s + WIN] - pr[base + s], ai = pi[base + s + WIN] - pi[base + s]
        const ph = (k * s) % WIN, c = cos[ph], sn = sin[ph]
        dr[b] = ar * c - ai * sn
        di[b] = ar * sn + ai * c
      }
      let sa = 0, sb = 0
      for (let b = 1; b < nk - 1; b++) {
        const k = k0 + b
        const re = 0.5 * dr[b] - 0.25 * dr[b - 1] - 0.25 * dr[b + 1]
        const im = 0.5 * di[b] - 0.25 * di[b - 1] - 0.25 * di[b + 1]
        const p = (re * re + im * im) * scale
        if (k < ALPHA_BINS[1]) sa += p
        else if (k < BETA_BINS[1]) sb += p
      }
      alpha[q] += sa * 0.5
      beta[q] += sb * 0.5
    }
  }
  for (let q = 0; q < nw; q++) { alpha[q] /= x.length; beta[q] /= x.length }
  return { alpha, beta }
}

/** Literal per-window computation (mean, Hann, DFT of bins 16..60); slow, used only by checks. */
export function bandPowerDirect(x: Float64Array[]): { alpha: Float64Array; beta: Float64Array } {
  const n = x[0].length, starts = windowStarts(n), w = hann(), scale = psdScale(w)
  const alpha = new Float64Array(starts.length), beta = new Float64Array(starts.length), seg = new Float64Array(WIN)
  starts.forEach((s, q) => {
    let sa = 0, sb = 0
    for (const xc of x) {
      let mean = 0
      for (let i = 0; i < WIN; i++) mean += xc[s + i]
      mean /= WIN
      for (let i = 0; i < WIN; i++) seg[i] = (xc[s + i] - mean) * w[i]
      let ca = 0, cb = 0
      for (let k = ALPHA_BINS[0]; k < BETA_BINS[1]; k++) {
        let re = 0, im = 0
        for (let i = 0; i < WIN; i++) { const ph = 2 * Math.PI * ((k * i) % WIN) / WIN; re += seg[i] * Math.cos(ph); im -= seg[i] * Math.sin(ph) }
        const p = (re * re + im * im) * scale
        if (k < ALPHA_BINS[1]) ca += p; else cb += p
      }
      sa += ca * 0.5; sb += cb * 0.5
    }
    alpha[q] = sa / x.length; beta[q] = sb / x.length
  })
  return { alpha, beta }
}

/** np.interp(x, xp, fp) with constant ends, using numpy's slope formula. */
export function interp(xs: ArrayLike<number>, xp: ArrayLike<number>, fp: ArrayLike<number>): Float64Array {
  const out = new Float64Array(xs.length), last = xp.length - 1
  let j = 0
  for (let i = 0; i < xs.length; i++) {
    const v = xs[i]
    if (v < xp[0]) { out[i] = fp[0]; continue }
    if (v > xp[last]) { out[i] = fp[last]; continue }
    if (v === xp[last]) { out[i] = fp[last]; continue }
    if (v < xp[j]) j = 0
    while (j < last - 1 && xp[j + 1] <= v) j++
    if (xp[j] === v) { out[i] = fp[j]; continue }
    const slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j])
    out[i] = slope * (v - xp[j]) + fp[j]
  }
  return out
}

/** Frame grid 0, 0.04, ... for a signal of n samples. */
export function frameGrid(n: number): Float64Array {
  const count = Math.round(n / FS * FPS), g = new Float64Array(count)
  for (let i = 0; i < count; i++) g[i] = i / FPS
  return g
}

/** band_reference: window powers interpolated onto the frame grid. */
export function bandsOnGrid(x: Float64Array[], direct = false): { alpha: Float64Array; beta: Float64Array; windows: { alpha: Float64Array; beta: Float64Array } } {
  const win = direct ? bandPowerDirect(x) : bandPower(x)
  const starts = windowStarts(x[0].length), centres = new Float64Array(starts.length)
  for (let q = 0; q < starts.length; q++) centres[q] = (starts[q] + CENTRE) / FS
  const g = frameGrid(x[0].length)
  return { alpha: interp(g, centres, win.alpha), beta: interp(g, centres, win.beta), windows: win }
}

/** scale_positive: map onto [0, 1] by the record's own minimum and maximum. */
export function scalePositive(v: Float64Array, band: 'alpha' | 'beta'): Float64Array {
  let lo = Infinity, hi = -Infinity
  for (let i = 0; i < v.length; i++) { if (!Number.isFinite(v[i])) fail('internal', { params: { reason: band } }); if (v[i] < lo) lo = v[i]; if (v[i] > hi) hi = v[i] }
  if (hi - lo <= 1e-12 * Math.max(1, Math.abs(hi))) fail('flatPower', { params: { band } })
  const out = new Float64Array(v.length)
  for (let i = 0; i < v.length; i++) out[i] = (v[i] - lo) / (hi - lo)
  return out
}

/** _lin: map [0, 1] onto a range. */
function lin(u: Float64Array, r: readonly [number, number]): Float64Array {
  const out = new Float64Array(u.length)
  for (let i = 0; i < u.length; i++) out[i] = r[0] + (r[1] - r[0]) * u[i]
  return out
}

/** make_params: width and chord from alpha, contrast and brightness from beta. */
export function makeParams(alpha: Float64Array, beta: Float64Array) {
  const a = scalePositive(alpha, 'alpha'), b = scalePositive(beta, 'beta')
  return { width: lin(a, W_RANGE), contrast: lin(b, C_RANGE), chord: lin(a, CHORD_RANGE), brightness: lin(b, BRIGHT_RANGE) }
}

/** np.round (half to even) of a finite value. */
export function roundHalfEven(v: number): number {
  const f = Math.floor(v), d = v - f
  if (d < 0.5) return f
  if (d > 0.5) return f + 1
  return f % 2 === 0 ? f : f + 1
}

/** Max |pcm| / 32768 over blocks of 960 samples (one frame), rounded to 5 digits, as Stand/Source/build.py. */
export function envelope(pcm: Int16Array): Float32Array {
  const step = SR / FPS, out = new Float32Array(Math.ceil(pcm.length / step))
  for (let b = 0; b < out.length; b++) {
    let m = 0
    for (let i = b * step, e = Math.min(pcm.length, i + step); i < e; i++) { const a = Math.abs(pcm[i]); if (a > m) m = a }
    out[b] = Math.round(m / 32768 * 1e5) / 1e5
  }
  return out
}

/**
 * synth_audio(params, markers=False) and its two stems as PCM16 (np.round(y * 32767)).
 * Stem a is the chord alone (brightness muted), stem b the 880 Hz harmonic alone (chord muted);
 * the mix is a + b exactly as y = env_c * chord + env_b * sin(880). Carriers come from one
 * 4800-sample period table (0.2 s holds whole cycles of 110, 165, 220 and 880 Hz). Sample i lies
 * in frame floor(i / 960) exactly as np.interp finds it, because i / 24000 and j / 25 are correctly
 * rounded values of the same rationals; the level is slope * (t - t_j) + v_j with numpy's slope.
 * PCM16 uses round half to even like np.round.
 */
export function synthAudio(chord: Float64Array, brightness: Float64Array): { mix: Int16Array; a: Int16Array; b: Int16Array; peak: number } {
  const nf = chord.length, n = Math.round(nf * SR / FPS)
  const tc = new Float64Array(CARRIER_PERIOD), th = new Float64Array(CARRIER_PERIOD)
  const w = CHORD_HZ.map(f => 2 * Math.PI * f), wh = 2 * Math.PI * HARMONIC_HZ
  for (let i = 0; i < CARRIER_PERIOD; i++) {
    const t = i / SR
    let s = 0
    for (const f of w) s += Math.sin(f * t)
    tc[i] = s / CHORD_PEAK
    th[i] = Math.sin(wh * t)
  }
  const ft = new Float64Array(nf)
  for (let k = 0; k < nf; k++) ft[k] = k / FPS
  const mix = new Int16Array(n), a = new Int16Array(n), b = new Int16Array(n), per = SR / FPS
  let peak = 0, p = 0
  for (let j = 0; j < nf; j++) {
    const first = j * per, stop = j === nf - 1 ? n : Math.min(n, first + per), x0 = ft[j], c0 = chord[j], b0 = brightness[j]
    const sc = j < nf - 1 ? (chord[j + 1] - c0) / (ft[j + 1] - x0) : 0, sb = j < nf - 1 ? (brightness[j + 1] - b0) / (ft[j + 1] - x0) : 0
    for (let i = first; i < stop; i++) {
      let ec = c0, eb = b0
      if (j < nf - 1) { const dx = i / SR - x0; ec = sc * dx + c0; eb = sb * dx + b0 }
      const av = ec * tc[p], bv = eb * th[p], y = av + bv
      const ay = y < 0 ? -y : y
      if (ay > peak) peak = ay
      let v = y * 32767, r = Math.round(v)
      if (r - v === 0.5 && (r & 1) !== 0) r--
      mix[i] = r
      v = av * 32767; r = Math.round(v)
      if (r - v === 0.5 && (r & 1) !== 0) r--
      a[i] = r
      v = bv * 32767; r = Math.round(v)
      if (r - v === 0.5 && (r & 1) !== 0) r--
      b[i] = r
      if (++p === CARRIER_PERIOD) p = 0
    }
  }
  if (!Number.isFinite(peak) || peak > HEADROOM) fail('internal', { params: { reason: 'audio peak' } })
  return { mix, a, b, peak }
}

/** Frame index of the first maximum. */
export function argmax(v: ArrayLike<number>): number {
  let k = 0
  for (let i = 1; i < v.length; i++) if (v[i] > v[k]) k = i
  return k
}
