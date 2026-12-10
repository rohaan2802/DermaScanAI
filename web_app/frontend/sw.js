/* Offline shell only. The page, styles, scripts and icons are cached so the app opens
   without a network; screening always needs the server, and /api/ responses are never
   cached (no results or photos are stored by the service worker). */
const CACHE = 'dermascanai-shell-v2'; // bump on every frontend change: old caches are deleted on activate
const V = '?v=20261020b';
const SHELL = [
  '/',
  '/static/style.css' + V,
  '/static/i18n.js' + V,
  '/static/camera.js' + V,
  '/static/crop.js' + V,
  '/static/store.js' + V,
  '/static/pdf.js' + V,
  '/static/app.js' + V,
  '/manifest.webmanifest',
  '/static/icons/icon-192.png',
  '/static/icons/icon-512.png',
];

self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL)).then(() => self.skipWaiting()));
});

self.addEventListener('activate', (e) => {
  e.waitUntil(caches.keys()
    .then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
    .then(() => self.clients.claim()));
});

self.addEventListener('fetch', (e) => {
  const url = new URL(e.request.url);
  if (e.request.method !== 'GET' || url.origin !== self.location.origin || url.pathname.startsWith('/api/')) return;
  // network first, so a new version is used as soon as it is online; cache as the offline fallback
  e.respondWith(fetch(e.request, { cache: 'no-store' }).then((r) => {
    if (r.ok && SHELL.some((p) => p.split('?')[0] === url.pathname)) {
      const copy = r.clone();
      caches.open(CACHE).then((c) => c.put(e.request, copy));
    }
    return r;
  }).catch(() => caches.match(e.request, { ignoreSearch: true }).then((m) => m || (e.request.mode === 'navigate' ? caches.match('/') : Response.error()))));
});
