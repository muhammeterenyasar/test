// Gömülü plaka okuma (OCR) — PaddleOCR en_PP-OCRv3 tanıma modeli (RapidOCR ONNX), telefonda çalışır.
// Giriş [1,3,48,W] (−1..1), çıkış [1,T,97] (CTC: 0 = boş, 1..95 = sözlük, 96 = boşluk).
"use strict";

const OCR = (() => {
  const SOZLUK = ["", ..."0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~!\"#$%&'()*+,-./ ", " "];
  const Y = 48, AZAMI_G = 480;
  let oturum = null;

  async function yukle(url = "model/ocr_rec.onnx") {
    oturum = await ort.InferenceSession.create(url, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    return oturum;
  }

  // Kırpılmış plakayı 48 px yüksekliğe getirir, en-boy oranını korur.
  function hazirla(kaynak, sx, sy, sw, sh) {
    const g = Math.max(Y, Math.min(AZAMI_G, Math.ceil((Y * sw) / sh / 8) * 8));
    const c = document.createElement("canvas"); c.width = g; c.height = Y;
    const x = c.getContext("2d", { willReadFrequently: true });
    x.drawImage(kaynak, sx, sy, sw, sh, 0, 0, g, Y);
    const d = x.getImageData(0, 0, g, Y).data, alan = g * Y, f = new Float32Array(3 * alan);
    // PaddleOCR BGR sırası bekler
    for (let i = 0, j = 0; i < alan; i++, j += 4) {
      f[i] = d[j + 2] / 127.5 - 1; f[i + alan] = d[j + 1] / 127.5 - 1; f[i + 2 * alan] = d[j] / 127.5 - 1;
    }
    return new ort.Tensor("float32", f, [1, 3, Y, g]);
  }

  function ctc(cikti) {
    const [, T, C] = cikti.dims, p = cikti.data;
    let metin = "", onceki = -1, top = 0, n = 0;
    for (let t = 0; t < T; t++) {
      let en = 0, s = -1;
      for (let k = 0; k < C; k++) if (p[t * C + k] > s) { s = p[t * C + k]; en = k; }
      if (en !== 0 && en !== onceki) { metin += SOZLUK[en] ?? ""; top += s; n++; }
      onceki = en;
    }
    return { metin, guven: n ? top / n : 0 };
  }

  /* ---- Türk plaka biçimi: İL(01-81) HARF(1-3) RAKAM(2-4) ---- */
  const HARFE = { 0: "O", 1: "I", 2: "Z", 4: "A", 5: "S", 6: "G", 7: "T", 8: "B" };
  const RAKAMA = { O: "0", Q: "0", D: "0", U: "0", I: "1", L: "1", T: "1", Z: "2", A: "4", S: "5", G: "6", B: "8" };
  const rakam = (c) => (/\d/.test(c) ? c : RAKAMA[c] ?? null);
  const harf = (c) => (/[A-Z]/.test(c) ? c : HARFE[c] ?? null);

  function bicimle(ham) {
    const s0 = ham.toUpperCase().replace(/[^A-Z0-9]/g, "");
    // Soldaki mavi şerit "TR", "T" ya da "I" diye okunabilir: kırpılmış adayları da dene, en az düzeltme isteyen kazanır.
    const adaylar = [s0];
    if (/^TR/.test(s0)) adaylar.push(s0.slice(2));
    if (/^[TRI]/.test(s0)) adaylar.push(s0.slice(1));
    let enIyi = null;
    for (const s of adaylar)
    for (let h = 1; h <= 3; h++) {
      for (let r = 2; r <= 4; r++) {
        if (2 + h + r !== s.length) continue;
        const parca = [s.slice(0, 2), s.slice(2, 2 + h), s.slice(2 + h)];
        const il = [...parca[0]].map(rakam), hf = [...parca[1]].map(harf), rk = [...parca[2]].map(rakam);
        if ([...il, ...hf, ...rk].includes(null)) continue;
        const ilNo = +il.join("");
        if (ilNo < 1 || ilNo > 81) continue;
        const degisen = [...parca.join("")].filter((c, i) => c !== [...il, ...hf, ...rk][i]).length;
        if (!enIyi || degisen < enIyi.degisen) enIyi = { metin: `${il.join("")} ${hf.join("")} ${rk.join("")}`, degisen };
      }
    }
    return enIyi ? { metin: enIyi.metin, gecerli: true, duzeltme: enIyi.degisen } : { metin: s0, gecerli: false, duzeltme: 0 };
  }

  async function oku(kaynak, kutu) {
    if (!oturum) return null;
    const [x1, y1, x2, y2] = kutu, w = x2 - x1, h = y2 - y1;
    // Kutuyu biraz genişlet: kenardaki karakterler kesilmesin
    const px = w * 0.04, py = h * 0.12;
    const sx = Math.max(0, x1 - px), sy = Math.max(0, y1 - py);
    const sw = Math.min((kaynak.width || kaynak.videoWidth) - sx, w + 2 * px);
    const sh = Math.min((kaynak.height || kaynak.videoHeight) - sy, h + 2 * py);
    const t0 = performance.now();
    const gec = async (kx, kw) => {
      const out = await oturum.run({ [oturum.inputNames[0]]: hazirla(kaynak, kx, sy, kw, sh) });
      const { metin, guven } = ctc(out[oturum.outputNames[0]]);
      return { ham: metin, guven, ...bicimle(metin) };
    };
    let sonuc = await gec(sx, sw);
    // Soldaki mavi "TR" şeridi ilk rakama karışabiliyor: biçim tutmadıysa ya da şerit okunduysa şeridi kesip tekrar oku.
    if (!sonuc.gecerli || sonuc.duzeltme > 0 || /^[TRI]/i.test(sonuc.ham)) {
      const kes = w * 0.085;
      const ikinci = await gec(sx + kes, sw - kes);
      const puan = (r) => (r.gecerli ? r.duzeltme : 99);
      if (puan(ikinci) <= puan(sonuc)) sonuc = ikinci;
    }
    return { ...sonuc, ms: Math.round(performance.now() - t0) };
  }

  return { yukle, oku, bicimle, get hazir() { return !!oturum; } };
})();
