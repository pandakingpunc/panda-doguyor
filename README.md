# Panda doğuyor

Tarayıcıda çalışan, sıfırdan eğitilmiş küçük bir Türkçe dil modeli. Adı **Panda**.
Hazır model yok, hazır kütüphane yok, internet yok: her şey tek bir `index.html` dosyasının içinde.

`index.html`'i çift tıkla, Panda açılsın. Ona yaz, cevap versin. Beynini de 3 boyutlu izle:
nöronlar, sinapslar (en güçlü ağırlıklar), harf takımyıldızı ve dikkat yayları, hepsi modelin gerçek değerleri.

## Ne var içinde

- **Model:** karakter düzeyinde, decoder-only Transformer. 4 katman, 6 dikkat başı, 192 boyut, 128 harflik bağlam,
  **1,82 milyon parametre**. 24.000 adım eğitildi.
- **Eğitilmiş ağırlıklar sayfaya gömülü** (float16). Her açılışta aynı, eğitilmiş Panda yüklenir; sıfırlanmaz.
- **Konuşma** işlemcide (saf JavaScript, KV önbellekli), **3B beyin** ham WebGL2 ile çiziliyor. WebGL2 yoksa beyin
  olmadan da sohbet çalışır.
- **Eğitim verisi** tamamen bu projede yazılmış Türkçe metin (`src/corpus/`) ve dilbilgisi kurallarıyla çalışan bir
  Türkçe cümle üreteci (`src/gen.js`).

## Telefonda

Telefon boyu ekranda Panda kendiliğinden **telefon moduna** geçer: tek ekran, altta üç sekme.

- **Sohbet:** tam ekran sohbet; beyin arkada soluk döner. Klavye açılınca sohbet görünür alana sığar.
- **Beyin:** tam ekran 3B beyin; tek parmakla döndür, iki parmakla yakınlaştır. Sıcaklık ayarı da burada.
- **Ne diyor?:** Panda'nın kendi kendine konuşması ve Türkçe skoru.

Beyin sekmesindeyken cevap gelirse Sohbet sekmesinde nokta yanar. Telefonda beyin daha düşük çözünürlükte
çizilir, paneller bulanıklık efekti kullanmaz (pil ve ısı için). `?mobil=1` telefon modunu masaüstünde açar,
`?mobil=0` telefonda kapatır. GitHub Pages'ten açınca tarayıcının "Ana ekrana ekle" seçeneğiyle uygulama gibi
kurulabilir (`manifest.webmanifest`, `icon-*.png`).

Küçük bir model: bildiği konularda (kendisi, selamlaşma, bilmece, basit bilgiler) iyi konuşur, hiç görmediği
sorularda saçmalayabilir.

## Sayfayı yeniden üretmek

Node 18+ yeter, `npm install` yok.

```bash
node build.mjs
```

`src/*` + korpus + `src/weights/panda.bin` → tek dosya `index.html`. Ağırlıkların vocab'ı korpusla uyuşmazsa
(korpusu değiştirdiysen) build uyarır; `--strict` ile reddeder. O zaman modeli yeniden eğitmek gerekir.

## Modeli yeniden eğitmek

Eğitim bir kez, gerçek GPU'da yapılır: Node, headless Chrome'u açar ve projenin kendi WebGL2 eğitim motorunu
(`src/gpu_engine.js`) çalıştırır. Chrome veya Edge gerekir.

```bash
node dev/train/train.mjs --steps 24000 --lr 1.5e-3 --lrmin 5e-5 --wd 0.1 --synth "[[0,0.6],[3000,0.55]]" --cfg "{\"D\":192,\"L\":4,\"H\":6,\"FF\":768}" --out dev/train/final
```

```bash
node dev/train/export.mjs dev/train/final last
```

```bash
node build.mjs --strict
```

- Eğitim 1,5 dakikada bir ara kayıt alır. Elektrik kesilirse ya da Chrome takılırsa aynı komuta `--resume` ekleyerek
  kaldığı yerden devam eder.
- `node dev/train/compare.mjs dev/train/final best last` iki kaydı aynı sorularla karşılaştırır.
- RTX 4060'ta 24.000 adım yaklaşık 25 dakika sürdü.

Ayrıntılı teknik sözleşme: [`SPEC.md`](SPEC.md).

## Köken ve lisans

Bu proje, avenox'un [sonnet-5.5-benchmarks](https://github.com/avenoxai/sonnet-5.5-benchmarks) deposundaki
"limon doğuyor" projesinden türetildi (orijinali sayfada canlı doğup eğitilen bir modeldi). Burada önce Panda'ya
dönüştürüldü, sonra önceden eğitilmiş bir modele çevrildi ve yarım kalan Türkçe cümle üreteci tamamlandı.

Lisans: **Apache License 2.0** ([`LICENSE`](LICENSE)). Orijinal kod MIT lisanslıdır; orijinal telif ve izin
bildirimi [`NOTICE`](NOTICE) dosyasında korunur.
