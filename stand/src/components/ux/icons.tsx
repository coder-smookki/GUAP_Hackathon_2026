/** Extra stroke icons of the header tools, profile and tour, drawn like the stand icons in src/lib/icons.tsx. */
const PATHS: Record<string, string> = {
  user: 'M12 12a4 4 0 1 0 0-8 4 4 0 0 0 0 8ZM4 21a8 8 0 0 1 16 0',
  palette: 'M12 3a9 9 0 1 0 0 18c1.2 0 1.8-.8 1.8-1.7 0-1.3-1.1-1.6-1.1-2.6 0-.9.7-1.4 1.6-1.4H17a4 4 0 0 0 4-4c0-4.6-4-8.3-9-8.3ZM7.5 11.5h.01M10 7.5h.01M15 7.5h.01',
  tour: 'M3 4h18M5 4v10h14V4M12 14v4M8 21l4-3 4 3M9 8l3 2-3 2Z',
  trash: 'M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3',
  chart: 'M4 20V10M10 20V5M16 20v-7M2 20h20',
  shield: 'M12 3l8 3v6c0 4.5-3.4 8.3-8 9-4.6-.7-8-4.5-8-9V6Z',
  check: 'M5 12l5 5 9-10',
  file: 'M6 3h8l5 5v13H6ZM14 3v5h5',
  history: 'M3 12a9 9 0 1 0 3-6.7M3 4v5h5M12 7v5l3 2',
  book: 'M4 19V5a2 2 0 0 1 2-2h14v14H6a2 2 0 0 0-2 2Zm0 0a2 2 0 0 0 2 2h14',
  link: 'M14 4h6v6M20 4l-9 9M18 14v6H4V6h6',
  minus: 'M5 12h14',
  plus: 'M12 5v14M5 12h14',
  save: 'M5 3h11l3 3v15H5ZM8 3v6h8V3M8 21v-7h8v7',
  open: 'M3 12s3.5-7 9-7 9 7 9 7-3.5 7-9 7-9-7-9-7ZM15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
  close: 'M5 5l14 14m0-14L5 19',
  left: 'M15 5l-7 7 7 7',
  right: 'M9 5l7 7-7 7',
  motion: 'M3 12h4l2-5 4 10 2-5h6',
}

/** Bare SVG of one extra icon. */
export function UxSvg({ name }: { name: string }) {
  return <svg aria-hidden="true" viewBox="0 0 24 24"><path d={PATHS[name]} /></svg>
}

/** Block icon sized by the stand CSS (`i svg`). */
export function UxIcon({ name }: { name: string }) {
  return <i><UxSvg name={name} /></i>
}
