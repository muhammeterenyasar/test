// Plaka Mobil için küçük statik sunucu. Bağımlılık yok: `node sunucu.js`
// Model telefonda çalışır; bu sunucu sadece uygulama dosyalarını telefona verir.
const http = require("http"), fs = require("fs"), path = require("path"), os = require("os");
const KOK = path.join(__dirname, "public"), PORT = +process.env.PORT || 8090;
const TUR = { ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css",
  ".wasm": "application/wasm", ".onnx": "application/octet-stream", ".json": "application/json",
  ".webmanifest": "application/manifest+json", ".svg": "image/svg+xml", ".png": "image/png" };

http.createServer((req, res) => {
  let yol = decodeURIComponent(new URL(req.url, "http://x").pathname);
  if (yol.endsWith("/")) yol += "index.html";
  const dosya = path.join(KOK, path.normalize(yol));
  if (!dosya.startsWith(KOK)) { res.writeHead(403); return res.end(); }
  fs.stat(dosya, (h, st) => {
    if (h || !st.isFile()) { res.writeHead(404); return res.end("Bulunamadı"); }
    res.writeHead(200, {
      "Content-Type": TUR[path.extname(dosya)] || "application/octet-stream",
      "Content-Length": st.size,
      // Çok iş parçacıklı WASM için (daha hızlı çıkarım)
      "Cross-Origin-Opener-Policy": "same-origin",
      "Cross-Origin-Embedder-Policy": "require-corp",
      "Cache-Control": "no-cache",
    });
    fs.createReadStream(dosya).pipe(res);
  });
}).listen(PORT, "0.0.0.0", () => {
  const ipler = Object.values(os.networkInterfaces()).flat().filter((a) => a && a.family === "IPv4" && !a.internal).map((a) => a.address);
  console.log(`Plaka Mobil hazır\n  Bu bilgisayarda: http://localhost:${PORT}`);
  for (const ip of ipler) console.log(`  Aynı Wi-Fi'deki telefondan: http://${ip}:${PORT}`);
});
