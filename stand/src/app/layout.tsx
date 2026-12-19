import type { Metadata, Viewport } from 'next'
import './globals.css'

const icon = "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 48 42' fill='none' stroke='%2366f3de' stroke-width='3' stroke-linecap='round'%3E%3Cpath d='M2 25Q9 25 15 13T28 9T45 17M6 34Q14 34 21 23T34 19T45 27'/%3E%3C/svg%3E"

/**
 * Applies the stored language, palette and motion preference to the root element before the
 * first paint, so the page does not flash in the default palette; mirrors readPrefs in lib/i18n.
 */
const prefsScript = "(function(){var d=document.documentElement,p=null;try{p=JSON.parse(localStorage.getItem('priliv.prefs')||'null')}catch(e){}var m=false;try{m=matchMedia('(prefers-reduced-motion: reduce)').matches}catch(e){}p=p||{};d.lang=p.lang==='en'?'en':'ru';d.setAttribute('data-theme',p.theme==='iris'||p.theme==='contrast'?p.theme:'mint');d.setAttribute('data-motion',(typeof p.reducedMotion==='boolean'?p.reducedMotion:m)?'reduce':'full')})()"

export const metadata: Metadata = {
  title: 'Прилив - Нейроарт',
  description: 'Интерактивная инсталляция: ЭЭГ управляет светом и звуком',
  robots: { index: false, follow: false },
  icons: { icon },
}

export const viewport: Viewport = { width: 'device-width', initialScale: 1, themeColor: '#060a11' }

/** Root document of the static stand. */
export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="ru" data-theme="mint" data-motion="full" suppressHydrationWarning>
      <head><script dangerouslySetInnerHTML={{ __html: prefsScript }} /></head>
      <body>{children}</body>
    </html>
  )
}
