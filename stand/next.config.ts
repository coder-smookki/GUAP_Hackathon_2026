import type { NextConfig } from 'next'

/** Static export: the stand is plain files served by Caddy, no Node server at runtime. */
const nextConfig: NextConfig = {
  output: 'export',
  reactStrictMode: true,
  poweredByHeader: false,
  images: { unoptimized: true },
}

export default nextConfig
