/** Icons of the "Мой файл" controls, drawn like the stand icons (24 px grid, stroke only). */
const PATHS: Record<string, string> = {
  file: 'M6 2h8l5 5v15H6Z M14 2v5h5 M9 13h7M9 17h7',
  upload: 'M12 16V4M7 9l5-5 5 5 M4 15v5h16v-5',
  download: 'M12 4v12M7 11l5 5 5-5 M4 20h16',
  check: 'M5 12.5l4.5 4.5L19 7',
  cross: 'M6 6l12 12M18 6 6 18',
  alert: 'M12 3 2 21h20Z M12 10v5M12 18v.2',
  lock: 'M6 11h12v10H6Z M8.5 11V8a3.5 3.5 0 0 1 7 0v3',
  step: 'M9 6l6 6-6 6',
}

/** One icon inside the stand's i wrapper. */
export function UpIcon({ name }: { name: string }) {
  return <i aria-hidden="true"><svg aria-hidden="true" viewBox="0 0 24 24"><path d={PATHS[name]} /></svg></i>
}
