// Uygulama dosyalarını önbelleğe alır: ilk açılıştan sonra internet olmadan da çalışır.
const AD = "plaka-mobil-v3";
const DOSYALAR = ["./", "index.html", "app.css", "app.js", "manifest.webmanifest", "ikon.svg",
  "ocr.js", "model/plaka.onnx", "model/ocr_rec.onnx", "ort/ort.wasm.min.js", "ort/ort-wasm-simd-threaded.mjs", "ort/ort-wasm-simd-threaded.wasm"];
self.addEventListener("install", (e) => { e.waitUntil(caches.open(AD).then((c) => c.addAll(DOSYALAR))); self.skipWaiting(); });
self.addEventListener("activate", (e) => e.waitUntil(clients.claim()));
self.addEventListener("fetch", (e) => {
  if (e.request.method !== "GET") return;
  // Ağ öncelikli (güncel sürüm), ağ yoksa önbellek. Model dosyası da ilk indirmede önbelleğe girer.
  e.respondWith(fetch(e.request).then((y) => {
    if (y.ok) { const k = y.clone(); caches.open(AD).then((c) => c.put(e.request, k)); }
    return y;
  }).catch(() => caches.match(e.request)));
});
