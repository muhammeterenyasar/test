# EVREN Plaka · mobil

Plakayı **bulur ve okur**, hepsi telefonda: API anahtarı, kredi ya da internet gerekmez; fotoğraf hiçbir yere gönderilmez.

| Adım | Model | Boyut |
|---|---|---|
| Tespit | EVREN'de eğitilen YOLO26n (`public/model/plaka.onnx`) | 10,5 MB |
| Okuma | PaddleOCR en_PP-OCRv3 tanıma, RapidOCR ONNX (`public/model/ocr_rec.onnx`) | 9,0 MB |

Okunan metin Türk plaka biçimine (il 01–81, 1–3 harf, 2–4 rakam) göre düzeltilir: harf olması gereken yerdeki `0` → `O`, rakam olması gereken yerdeki `O` → `0` gibi. Soldaki mavi TR şeridi okumaya karışırsa şerit kesilip tekrar okunur.

## Android uygulaması (APK)
`main` dalına her gönderimde GitHub Actions APK'yı derler (`.github/workflows/android.yml`). Actions sekmesinde çalışmayı aç, **evren-plaka-apk** dosyasını indir ve telefona kur (bilinmeyen kaynaklara izin vermek gerekir).

Yerelde Android Studio ile derlemek istersen: `npm ci` → `npx cap sync android` → `npx cap open android`.

## Tarayıcıda deneme
1. Sunucuyu başlat: `node sunucu.js`
2. Telefon bilgisayarla aynı Wi-Fi'de olsun. Sunucunun yazdığı `http://192.168.x.x:8090` adresini telefonda aç.
3. Tarayıcı menüsünden **Ana ekrana ekle** dersen uygulama gibi açılır. İlk açılıştan sonra internet olmadan da çalışır.

Başka bir modeli denemek için uygulamada **Model → Başka .onnx yükle** de. Seçilen dosya telefonda saklanır.

## Notlar
- **Canlı kamera** APK'da çalışmalı (henüz gerçek telefonda denenmedi). Tarayıcıda ise yalnızca HTTPS ya da localhost'ta çalışır; Wi-Fi üzerinden düz http ile açınca "Canlı" düğmesi çalışmaz. Canlı modda yalnızca en güvenilir plaka okunur.
- **Desteklenen çıktı biçimleri:**
  - YOLO26 / v10 (uçtan uca, `[1,N,6]`)
  - YOLO v8 / v9 / 11 (ham çıktı, `[1,4+S,A]`; NMS uygulama içinde yapılır)
  - RT-DETR
  - RF-DETR
- **Model boyutu:** telefonda hızlı çalışması için modelin küçük olması gerekir. YOLO **n/s** boyutu genelde 5–20 MB'tır. 200 MB'lık bir model çalışır ama yüklenmesi ve her tahmin yavaş olur.
