// Plaka Mobil — EVREN'de eğitilen plaka modelini (ONNX) tamamen telefonda çalıştırır.
// Desteklenen çıktı biçimleri:
//   [1,N,6]          uçtan uca (YOLO26 / YOLOv10): x1,y1,x2,y2,güven,sınıf  (giriş pikseli)
//   [1,4+S,A]        ham YOLO (v8 / v9 / 11): cx,cy,w,h + S sınıf skoru  -> NMS burada
//   [1,N,4+S]        RT-DETR: cx,cy,w,h (0-1) + S sınıf skoru
//   [1,N,4]+[1,N,S]  RF-DETR: kutular (0-1) + sınıf logitleri
"use strict";

const MODEL_URL = "model/plaka.onnx";
const SINIF_ADLARI = ["Plaka"];
const IOU = 0.45;
const $ = (id) => document.getElementById(id);

ort.env.wasm.wasmPaths = new URL("ort/", location.href).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;

let oturum = null, girisAdi = "", S = 640, mesgul = false, canliAkis = null;

/* ---------- Model saklama (IndexedDB): seçilen model internet olmadan da açılır ---------- */
function idb(islem, deger) {
  return new Promise((coz, red) => {
    const r = indexedDB.open("plaka-mobil", 1);
    r.onupgradeneeded = () => r.result.createObjectStore("model");
    r.onerror = () => red(r.error);
    r.onsuccess = () => {
      const tx = r.result.transaction("model", islem === "al" ? "readonly" : "readwrite");
      const st = tx.objectStore("model");
      const q = islem === "al" ? st.get("onnx") : st.put(deger, "onnx");
      q.onsuccess = () => coz(q.result);
      q.onerror = () => red(q.error);
    };
  });
}

function rozet(metin, tur = "") { const r = $("rozet"); r.textContent = metin; r.className = "rozet " + tur; }
const mb = (n) => (n / 1048576).toFixed(1) + " MB";

async function modelYukle(kaynak, ad) {
  rozet("Model yükleniyor…");
  const t0 = performance.now();
  try {
    let veri = kaynak;
    if (!veri) {
      const kayitli = await idb("al").catch(() => null);
      if (kayitli) { veri = kayitli.veri; ad = kayitli.ad + " (cihazda kayıtlı)"; }
    }
    if (!veri) {
      const y = await fetch(MODEL_URL);
      if (!y.ok) throw new Error(MODEL_URL + " bulunamadı — Model menüsünden .onnx yükleyin.");
      veri = await y.arrayBuffer(); ad = MODEL_URL;
    }
    oturum = await ort.InferenceSession.create(veri, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    girisAdi = oturum.inputNames[0];
    const meta = oturum.inputMetadata?.[0];
    const boyut = meta?.shape?.[2];
    S = typeof boyut === "number" && boyut > 0 ? boyut : 640;
    $("modelBilgi").textContent =
      `${ad} · ${mb(veri.byteLength)} · giriş ${S}×${S} · çıkış: ${oturum.outputNames.join(", ")} · ` +
      `${ort.env.wasm.numThreads} iş parçacığı · açılış ${Math.round(performance.now() - t0)} ms`;
    rozet("Hazır · cihazda", "hazir");
    return true;
  } catch (e) {
    console.error(e);
    oturum = null;
    rozet("Model yok", "hata");
    $("modelBilgi").textContent = String(e.message || e);
    return false;
  }
}

/* ---------- Ön işleme: letterbox -> RGB / 255 -> NCHW ---------- */
const isTuval = document.createElement("canvas");
function onIsle(kaynak, w, h) {
  const olcek = Math.min(S / w, S / h);
  const nw = Math.round(w * olcek), nh = Math.round(h * olcek);
  const px = Math.floor((S - nw) / 2), py = Math.floor((S - nh) / 2);
  isTuval.width = S; isTuval.height = S;
  const c = isTuval.getContext("2d", { willReadFrequently: true });
  c.fillStyle = "rgb(114,114,114)"; c.fillRect(0, 0, S, S);
  c.drawImage(kaynak, px, py, nw, nh);
  const d = c.getImageData(0, 0, S, S).data, alan = S * S;
  const f = new Float32Array(3 * alan);
  for (let i = 0, j = 0; i < alan; i++, j += 4) {
    f[i] = d[j] / 255; f[i + alan] = d[j + 1] / 255; f[i + 2 * alan] = d[j + 2] / 255;
  }
  return { tensor: new ort.Tensor("float32", f, [1, 3, S, S]), olcek, px, py };
}

/* ---------- Son işleme ---------- */
const sigmoid = (x) => 1 / (1 + Math.exp(-x));
function iou(a, b) {
  const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]), x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]);
  const k = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  return k / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - k + 1e-9);
}
function nms(kutular) {
  kutular.sort((a, b) => b.guven - a.guven);
  const kalan = [];
  for (const k of kutular) if (kalan.every((m) => m.sinif !== k.sinif || iou(m.kutu, k.kutu) < IOU)) kalan.push(k);
  return kalan.slice(0, 100);
}
function enIyi(dizi, bas, adim, adet) {
  let s = -Infinity, c = 0;
  for (let k = 0; k < adet; k++) { const v = dizi[bas + k * adim]; if (v > s) { s = v; c = k; } }
  return [s, c];
}

function coz(ciktilar, esik) {
  const adlar = oturum.outputNames;
  const o0 = ciktilar[adlar[0]], d = o0.data, [, a, b] = o0.dims;
  const cxcywh = (cx, cy, w, h, n) => [(cx - w / 2) * n, (cy - h / 2) * n, (cx + w / 2) * n, (cy + h / 2) * n];
  const sonuc = [];

  if (adlar.length >= 2 && o0.dims[2] === 4) {                        // RF-DETR
    const l = ciktilar[adlar[1]], nc = l.dims[2];
    for (let i = 0; i < a; i++) {
      const [s, c] = enIyi(l.data, i * nc, 1, nc), g = sigmoid(s);
      if (g >= esik) sonuc.push({ kutu: cxcywh(d[i * 4], d[i * 4 + 1], d[i * 4 + 2], d[i * 4 + 3], S), guven: g, sinif: c });
    }
    return nms(sonuc);
  }
  if (b === 6 || b === 7) {                                            // uçtan uca (NMS gerekmez)
    for (let i = 0; i < a; i++) {
      const r = i * b;
      if (d[r + 4] >= esik) sonuc.push({ kutu: [d[r], d[r + 1], d[r + 2], d[r + 3]], guven: d[r + 4], sinif: Math.round(d[r + 5]) });
    }
    return sonuc;
  }
  if (a < b) {                                                         // ham YOLO: [1, 4+S, A]
    const nc = a - 4;
    for (let i = 0; i < b; i++) {
      const [s, c] = enIyi(d, 4 * b + i, b, nc);
      if (s >= esik) sonuc.push({ kutu: cxcywh(d[i], d[b + i], d[2 * b + i], d[3 * b + i], 1), guven: s, sinif: c });
    }
    return nms(sonuc);
  }
  { // RT-DETR: [1, N, 4+S], koordinatlar 0-1
    const nc = b - 4;
    for (let i = 0; i < a; i++) {
      const r = i * b, [s, c] = enIyi(d, r + 4, 1, nc);
      if (s >= esik) sonuc.push({ kutu: cxcywh(d[r], d[r + 1], d[r + 2], d[r + 3], S), guven: s, sinif: c });
    }
    return nms(sonuc);
  }
}

async function tahmin(kaynak, w, h) {
  const t0 = performance.now();
  const { tensor, olcek, px, py } = onIsle(kaynak, w, h);
  const ciktilar = await oturum.run({ [girisAdi]: tensor });
  const ham = coz(ciktilar, +$("guven").value);
  const tespitler = ham.map((t) => {
    const k = [(t.kutu[0] - px) / olcek, (t.kutu[1] - py) / olcek, (t.kutu[2] - px) / olcek, (t.kutu[3] - py) / olcek];
    return { ...t, kutu: [Math.max(0, k[0]), Math.max(0, k[1]), Math.min(w, k[2]), Math.min(h, k[3])] };
  }).filter((t) => t.kutu[2] - t.kutu[0] > 2 && t.kutu[3] - t.kutu[1] > 2);
  const tespitMs = Math.round(performance.now() - t0);
  // Okuma: fotoğrafta her plaka, canlı modda yalnızca en güvenilir plaka
  if (OCR.hazir) {
    const sirali = [...tespitler].sort((a, b) => b.guven - a.guven).slice(0, okumaSiniri);
    for (const t of sirali) t.okuma = await OCR.oku(kaynak, t.kutu).catch((e) => (console.warn(e), null));
  }
  return { tespitler, ms: Math.round(performance.now() - t0), tespitMs };
}
let okumaSiniri = 10;

/* ---------- Çizim ---------- */
function ciz(c, kaynak, w, h, tespitler) {
  c.canvas.width = w; c.canvas.height = h;
  c.drawImage(kaynak, 0, 0, w, h);
  const kalin = Math.max(2, Math.round(Math.min(w, h) / 220)), yazi = Math.max(14, Math.round(Math.min(w, h) / 28));
  c.font = `600 ${yazi}px Segoe UI, system-ui, sans-serif`;
  for (const t of tespitler) {
    const [x1, y1, x2, y2] = t.kutu;
    c.lineWidth = kalin; c.strokeStyle = "#E2AE4A"; c.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const etiket = t.okuma?.metin ? t.okuma.metin : `${sinifAdi(t.sinif)} ${(t.guven * 100).toFixed(0)}%`;
    const tw = c.measureText(etiket).width + yazi * 0.6, ty = y1 > yazi * 1.5 ? y1 - yazi * 1.4 : y2;
    c.fillStyle = "#E2AE4A"; c.fillRect(x1 - kalin / 2, ty, tw, yazi * 1.4);
    c.fillStyle = "#1A1305"; c.fillText(etiket, x1 + yazi * 0.3, ty + yazi * 1.08);
  }
}

const sinifAdi = (s) => SINIF_ADLARI[s] || "Sınıf " + s;
const kacis = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function sonucGoster(kaynak, tespitler, ms, tespitMs) {
  $("sonuc").hidden = false;
  $("adet").textContent = tespitler.length ? `${tespitler.length} plaka bulundu` : "Plaka bulunamadı";
  $("sure").textContent = OCR.hazir && tespitMs != null ? `tespit ${tespitMs} ms · okuma ${ms - tespitMs} ms` : `${ms} ms · cihazda`;
  const liste = $("kirpimlar"); liste.innerHTML = "";
  for (const t of tespitler) {
    const [x1, y1, x2, y2] = t.kutu, kw = x2 - x1, kh = y2 - y1;
    const kc = document.createElement("canvas"); kc.width = Math.round(kw); kc.height = Math.round(kh);
    kc.getContext("2d").drawImage(kaynak, x1, y1, kw, kh, 0, 0, kc.width, kc.height);
    const satir = document.createElement("div"); satir.className = "kirpim";
    const o = t.okuma;
    const okumaHtml = o
      ? `<div class="plakaMetin ${o.gecerli ? "" : "supheli"}">${kacis(o.metin || "—")}</div>
         <div class="sinif">${o.gecerli ? "TR biçimine uygun" : "Biçim tutmadı"} · okuma %${(o.guven * 100).toFixed(0)}${o.duzeltme ? ` · ${o.duzeltme} karakter düzeltildi` : ""}</div>`
      : "";
    const tespitHtml = t.tamKare
      ? `<div class="sinif">Plaka kareyi dolduruyor; tüm kare okundu</div>`
      : `<div class="sinif">Tespit <span class="guv">%${(t.guven * 100).toFixed(1)}</span> · ${kacis(sinifAdi(t.sinif))}</div>`;
    satir.innerHTML = `<div class="bilgi">${okumaHtml}${tespitHtml}</div>`;
    satir.prepend(kc); liste.append(satir);
  }
}

/* ---------- Fotoğraf ---------- */
let sonGorsel = null;
const AZAMI_KENAR = 2560;   // 50 MP'lik fotoğraflar bellek/tuval sınırını aşmasın
async function kucult(bmp) {
  const b = Math.max(bmp.width, bmp.height);
  if (b <= AZAMI_KENAR) return bmp;
  const o = AZAMI_KENAR / b;
  const k = await createImageBitmap(bmp, { resizeWidth: Math.round(bmp.width * o), resizeHeight: Math.round(bmp.height * o), resizeQuality: "high" });
  bmp.close?.();
  return k;
}
async function gorselIsle(dosya) {
  if (!dosya) return;
  if (!oturum) { rozet("Önce model yükleyin", "hata"); return; }
  canliDurdur(); kameraKapat();
  rozet("Fotoğraf hazırlanıyor…");
  try {
    const bmp = await kucult(await createImageBitmap(dosya, { imageOrientation: "from-image" }));
    sonGorsel = bmp;
    await calistir(bmp);
  } catch (e) { console.error(e); rozet("Fotoğraf açılamadı", "hata"); }
}

/* ---------- Uygulama içi fotoğraf kamerası ----------
   Telefonun kendi kamera uygulamasına geçilmez: Android o sırada bu uygulamayı bellekten atabiliyor
   ve fotoğraf geri dönmüyordu. Yakınlaştırma: cihaz destekliyorsa kameranın kendi zoom'u, değilse dijital kırpma. */
let kamAkis = null, kamIz = null, dogalZoom = false, zoomDeger = 1;
async function kameraAc() {
  if (!oturum) return rozet("Önce model yükleyin", "hata");
  if (!navigator.mediaDevices?.getUserMedia) return $("galeri").click();
  canliDurdur();
  try {
    kamAkis = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" }, width: { ideal: 3840 }, height: { ideal: 2160 } }, audio: false });
  } catch (e) { console.warn(e); return rozet("Kamera izni yok", "hata"); }
  kamIz = kamAkis.getVideoTracks()[0];
  const yet = kamIz.getCapabilities?.() || {};
  dogalZoom = !!yet.zoom && yet.zoom.max > 1;
  const z = $("zoom");
  if (dogalZoom) { z.min = yet.zoom.min; z.max = Math.min(yet.zoom.max, 10); z.step = yet.zoom.step || 0.1; z.value = kamIz.getSettings().zoom || yet.zoom.min; }
  else { z.min = 1; z.max = 5; z.step = 0.1; z.value = 1; }
  if (yet.focusMode?.includes("continuous")) kamIz.applyConstraints({ advanced: [{ focusMode: "continuous" }] }).catch(() => {});
  const v = $("video"); v.srcObject = kamAkis; v.hidden = false; await v.play();
  $("sahne").classList.add("onizleme"); $("sahne").classList.remove("bos");
  $("kameraKatman").hidden = false; $("ipucu").hidden = true;
  zoomUygula(+z.value);
  $("kameraAc").textContent = "Çek";
  rozet(dogalZoom ? "Kamera · yakınlaştırma destekli" : "Kamera", "hazir");
}
function zoomUygula(d) {
  const z = $("zoom");
  d = Math.min(+z.max, Math.max(+z.min, d)); zoomDeger = d; z.value = d;
  $("zoomDeger").textContent = d.toFixed(1) + "×";
  if (dogalZoom) kamIz?.applyConstraints({ advanced: [{ zoom: d }] }).catch(() => {});
  else $("video").style.transform = `scale(${d})`;
}
function kameraKapat() {
  if (!kamAkis) return;
  kamAkis.getTracks().forEach((t) => t.stop()); kamAkis = null; kamIz = null;
  const v = $("video"); v.srcObject = null; v.hidden = true; v.style.transform = "";
  $("sahne").classList.remove("onizleme"); $("kameraKatman").hidden = true;
  $("kameraAc").textContent = "Fotoğraf çek";
  if (!sonGorsel) { $("ipucu").hidden = false; $("sahne").classList.add("bos"); }
}
async function cek() {
  if (!kamAkis) return;
  const v = $("video"), d = $("deklansor"); d.disabled = true;
  rozet("Çekiliyor…");
  try {
    let kare = null;
    // Önce tam çözünürlüklü fotoğraf (Chrome/Android), olmazsa önizleme karesi
    if (self.ImageCapture && kamIz) {
      try { kare = await createImageBitmap(await new ImageCapture(kamIz).takePhoto()); } catch (e) { console.warn("takePhoto", e); }
    }
    if (!kare) kare = await createImageBitmap(v);
    if (!dogalZoom && zoomDeger > 1.01) {           // dijital yakınlaştırma: ortadaki bölgeyi kırp
      const w = kare.width / zoomDeger, h = kare.height / zoomDeger;
      const k = await createImageBitmap(kare, (kare.width - w) / 2, (kare.height - h) / 2, w, h); kare.close?.(); kare = k;
    }
    kare = await kucult(kare);
    kameraKapat();
    sonGorsel = kare;
    await calistir(kare);
  } catch (e) { console.error(e); rozet("Çekilemedi: " + (e.message || e), "hata"); }
  d.disabled = false;
}
// İki parmakla yakınlaştırma
(() => {
  let bas = 0, basZoom = 1;
  const mesafe = (t) => Math.hypot(t[0].clientX - t[1].clientX, t[0].clientY - t[1].clientY);
  const s = $("sahne");
  s.addEventListener("touchstart", (e) => { if (kamAkis && e.touches.length === 2) { bas = mesafe(e.touches); basZoom = zoomDeger; } }, { passive: true });
  s.addEventListener("touchmove", (e) => { if (kamAkis && e.touches.length === 2 && bas) zoomUygula(basZoom * mesafe(e.touches) / bas); }, { passive: true });
  s.addEventListener("touchend", () => { bas = 0; }, { passive: true });
})();
/* Yakın çekim kurtarma: model, kareyi dolduran plakayı (genişliğin ~%70'i ve üstü) bulamıyor.
   Hiç tespit yoksa fotoğrafı küçültüp gri boşluğun ortasına koyarak tekrar dener (plaka "uzaklaşır");
   o da olmazsa kareyi bütünüyle plaka sayıp okumayı dener. */
async function yakinCekimKurtar(bmp) {
  const w = bmp.width, h = bmp.height;
  const pad = document.createElement("canvas"); pad.width = w; pad.height = h;
  const px = pad.getContext("2d");
  for (const s of [0.5, 0.33]) {
    const ox = (w * (1 - s)) / 2, oy = (h * (1 - s)) / 2;
    px.fillStyle = "rgb(114,114,114)"; px.fillRect(0, 0, w, h);
    px.drawImage(bmp, ox, oy, w * s, h * s);
    const eski = okumaSiniri; okumaSiniri = 0;              // okumayı asıl fotoğrafta yapacağız
    const r = await tahmin(pad, w, h);
    okumaSiniri = eski;
    if (!r.tespitler.length) continue;
    for (const t of r.tespitler) {
      const k = t.kutu;
      t.kutu = [(k[0] - ox) / s, (k[1] - oy) / s, (k[2] - ox) / s, (k[3] - oy) / s].map((v, i) => Math.max(0, Math.min(i % 2 ? h : w, v)));
      if (OCR.hazir) t.okuma = await OCR.oku(bmp, t.kutu).catch(() => null);
    }
    return r.tespitler;
  }
  if (OCR.hazir) {
    const o = await OCR.oku(bmp, [0, 0, w, h]).catch(() => null);
    if (o?.gecerli) return [{ kutu: [0, 0, w, h], guven: 0, sinif: -1, okuma: o, tamKare: true }];
  }
  return [];
}

async function calistir(bmp) {
  if (mesgul) return; mesgul = true;
  rozet("Çalışıyor…");
  try {
    okumaSiniri = 10;
    let { tespitler, ms, tespitMs } = await tahmin(bmp, bmp.width, bmp.height);
    if (!tespitler.length) {
      rozet("Yakın çekim deneniyor…");
      const t0 = performance.now();
      tespitler = await yakinCekimKurtar(bmp);
      ms += Math.round(performance.now() - t0);
    }
    $("ipucu").hidden = true; $("tuval").hidden = false; $("sahne").classList.remove("bos");
    ciz($("tuval").getContext("2d"), bmp, bmp.width, bmp.height, tespitler);
    sonucGoster(bmp, tespitler, ms, tespitMs);
    rozet("Hazır · cihazda", "hazir");
  } catch (e) { console.error(e); rozet("Hata: " + (e.message || e), "hata"); }
  mesgul = false;
}

/* ---------- Canlı kamera (HTTPS ya da localhost gerekir) ---------- */
async function canliBaslat() {
  if (!oturum) return rozet("Önce model yükleyin", "hata");
  if (!navigator.mediaDevices?.getUserMedia) return rozet("Canlı mod HTTPS ister", "hata");
  kameraKapat();
  try {
    canliAkis = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment", width: { ideal: 1280 } }, audio: false });
  } catch (e) { return rozet("Kamera izni yok", "hata"); }
  const v = $("video"); v.srcObject = canliAkis; v.hidden = false; await v.play();
  $("canli").classList.add("aktif"); $("canli").textContent = "Durdur";
  $("ipucu").hidden = true; $("tuval").hidden = false; $("sahne").classList.remove("bos");
  const c = $("tuval").getContext("2d");
  const dongu = async () => {
    if (!canliAkis) return;
    const w = v.videoWidth, h = v.videoHeight;
    if (w && h) {
      okumaSiniri = 1;
      const { tespitler, ms, tespitMs } = await tahmin(v, w, h);
      if (!canliAkis) return;
      ciz(c, v, w, h, tespitler);
      rozet(`Canlı · ${ms} ms · ${(1000 / Math.max(ms, 1)).toFixed(1)} fps`, "hazir");
      if (tespitler.some((t) => t.okuma?.gecerli) || (tespitler.length && !OCR.hazir)) sonucGoster(c.canvas, tespitler, ms, tespitMs);
    }
    requestAnimationFrame(dongu);
  };
  dongu();
}
function canliDurdur() {
  if (!canliAkis) return;
  canliAkis.getTracks().forEach((t) => t.stop()); canliAkis = null;
  $("video").hidden = true; $("canli").classList.remove("aktif"); $("canli").textContent = "Canlı";
  rozet("Hazır · cihazda", "hazir");
}

/* ---------- Olaylar ---------- */
$("kameraAc").onclick = () => (kamAkis ? cek() : kameraAc());
$("deklansor").onclick = cek;
$("kameraKapat").onclick = kameraKapat;
$("zoom").oninput = (e) => zoomUygula(+e.target.value);
$("galeri").onchange = (e) => { gorselIsle(e.target.files[0]); e.target.value = ""; };
$("canli").onclick = () => (canliAkis ? canliDurdur() : canliBaslat());
$("guven").oninput = (e) => { $("guvenDeger").textContent = (+e.target.value).toFixed(2); };
$("guven").onchange = () => { if (sonGorsel && !canliAkis) calistir(sonGorsel); };
$("modelSec").onchange = async (e) => {
  const f = e.target.files[0]; if (!f) return;
  const veri = await f.arrayBuffer();
  if (await modelYukle(veri, f.name)) await idb("koy", { ad: f.name, veri }).catch(() => {});
  e.target.value = "";
};

if ("serviceWorker" in navigator && !window.Capacitor && location.protocol !== "file:") navigator.serviceWorker.register("sw.js").catch(() => {});
modelYukle().then(async () => {
  try {
    const t0 = performance.now();
    await OCR.yukle();
    $("modelBilgi").textContent += ` · OCR: en_PP-OCRv3_rec (${Math.round(performance.now() - t0)} ms)`;
  } catch (e) {
    console.warn("OCR yüklenemedi", e);
    $("modelBilgi").textContent += " · OCR yüklenemedi, yalnızca tespit";
  }
});
