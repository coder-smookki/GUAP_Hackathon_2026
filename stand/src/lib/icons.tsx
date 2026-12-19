/** SVG icons of the stand: one path set, a React component and a string form for imperative drawing code. */
export const PATHS: Record<string, string> = {
  question: 'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0 M9 9a3 3 0 1 1 4.3 2.7Q12 12 12 14M12 17v.2',
  full: 'M3 9V3h6M15 3h6v6M21 15v6h-6M9 21H3v-6', close: 'M5 5l14 14m0-14L5 19',
  focus: 'M4 10V4h6M20 14v6h-6M4 4l6 6M20 20l-6-6',
  inward: 'M10 4v6H4M14 20v-6h6M4 4l6 6M20 20l-6-6',
  pulse: 'M1 12h5l3-9 5 18 3-9h6',
  stars: 'M10 4Q10 13 1 13Q10 13 10 22Q10 13 19 13Q10 13 10 4ZM19 2v6m-3-3h6',
  jelly: 'M3 12a9 9 0 0 1 18 0Q12 15 3 12ZM6 14q2 2-1 6M12 14q-1 2 0 4t-1 4M17 14q-1 2 1 4t-1 3M9 12Q8 8 12 4',
  wave: 'M2 7q3-4 10 0t10 0M2 12q3-4 10 0t10 0M2 17q3-4 10 0t10 0',
  orbit: 'M20 12a8 8 0 1 1-16 0 8 8 0 1 1 16 0M5 11C-9 30 35 1 19 7',
  drag: 'M12 2V22M2 12H22M8 6l4-4 4 4M8 18l4 4 4-4M6 8l-4 4 4 4M18 8l4 4-4 4',
  expand: 'M14 4h6v6M10 20H4v-6M4 20L20 4',
  headphone: 'M3 16v-4a9 9 0 0 1 18 0v4M3 14h4v7H5a2 2 0 0 1-2-2ZM21 14h-4v7h2a2 2 0 0 0 2-2Z',
  note: 'M9 17V6L20 3v12M9 18a3 2.6 0 1 1-6 0 3 2.6 0 1 1 6 0M20 15a3 2.6 0 1 1-6 0 3 2.6 0 1 1 6 0',
  sun: 'M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0M12 1v2m0 18v2M1 12h2m18 0h2M4 4l1.5 1.5m13 13L20 20M4 20l1.5-1.5m13-13L20 4',
  play: 'M7 4L20 12 7 20Z', pause: 'M6 5h3v14H6ZM15 5h3v14h-3Z', reset: 'M4 11a8 8 0 1 1 1 5M4 4v7h7',
  sound: 'M3 9H7L12 5V19L7 15H3ZM16 8Q20 12 16 16M19 5Q25 12 19 19', mute: 'M3 9H7L12 5V19L7 15H3ZM16 9l6 6m0-6-6 6',
  arrowRight: 'M5 12h14M13 6l6 6-6 6', arrowLeft: 'M19 12H5M11 6l-6 6 6 6', arrowUp: 'M12 19V5M6 11l6-6 6 6', arrowDown: 'M12 5v14M6 13l6 6 6-6',
  chevronLeft: 'M15 5l-7 7 7 7', chevronRight: 'M9 5l7 7-7 7', dot: 'M12 12h.01', cursor: 'M12 3v18M9 3h6M9 21h6',
  alpha: 'M19.5 7C18.6 11.6 16.9 15.8 14.3 17.8 13.2 18.6 12 19 10.6 19 7.4 19 5 16.5 5 13 5 9.5 7.4 7 10.4 7 13.4 7 15 9.6 15.9 13 16.7 16.1 17.6 18.4 19.5 19',
  beta: 'M7 21V7.6C7 4.9 8.9 3 11.4 3 13.8 3 15.6 4.6 15.6 6.9 15.6 9.1 13.9 10.7 11.5 10.9 14.6 11 16.8 12.9 16.8 15.6 16.8 18.3 14.6 20.3 11.7 20.3 9.6 20.3 8 19.4 7 18',
}

/** Bare SVG of one icon. */
export function Svg({ name }: { name: string }) {
  return <svg aria-hidden="true" viewBox="0 0 24 24"><path d={PATHS[name]} /></svg>
}

/** Block icon used by buttons and labels (sized by the stand CSS for `i svg`). */
export function Icon({ name }: { name: string }) {
  return <i><Svg name={name} /></i>
}

/** Inline icon that follows the text size. */
export function Ic({ name, cls = '' }: { name: string; cls?: string }) {
  return <i className={'ic ' + cls} aria-hidden="true"><Svg name={name} /></i>
}

/** Dot separator between short facts. */
export function Sep() {
  return <Ic name="dot" cls="sep" />
}

/** Text with every " · " replaced by the dot separator. */
export function Dots({ text }: { text: string }) {
  const parts = text.split(' · ')
  return <>{parts.map((p, k) => <span key={k}>{k > 0 && <Sep />}{p}</span>)}</>
}

/** String form of an inline icon for code that writes HTML directly. */
export const icHtml = (name: string, cls = '') =>
  '<i class="ic ' + cls + '" aria-hidden="true"><svg aria-hidden="true" viewBox="0 0 24 24"><path d="' + PATHS[name] + '"/></svg></i>'
