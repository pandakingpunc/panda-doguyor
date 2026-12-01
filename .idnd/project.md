# Panda: tasarım hafızası (idnd)

Bu dosya, arayüzde sonradan yapılacak değişikliklerin aynı yönü korumasını sağlar.

## Yön (2026-12-01, `redesign` dalı)
- Mod: `app`. Dünya: Graphite Studio (koyu, sakin). Biçim: workbench (kenar rayları + ortada ana görünüm).
- Tek parlak an 3B beyindir. Raylar, üst çubuk ve araç çubuğu opak ve sakin; cam/bulanıklık ve renkli parlama yok.
- Tek vurgu rengi: logodaki bambu yaprağının yeşili (`--accent: #9ce66f`). İkinci vurgu (eski camgöbeği) kaldırıldı.
- Renk, köşe ve süre değerleri yalnızca `src/style.css` başındaki `:root` tokenlarında.

## Bilinçli kararlar
- Yazı tipi sistem yazı tipidir: sayfa tek dosya ve internetsiz çalışır, web yazı tipi yüklenmez (Graphite'ın Geist önerisi bu yüzden kullanılmadı).
- Yalnızca koyu tema: 3B beyin koyu zemin üstünde çiziliyor; açık tema yok.
- "Ne diyor?" akışı ve ölçümler (parametre, bit/harf, skor) monospace: harf harf üretilen model çıktısı ve sayılar.
- Öğrenme bozulma efekti (kırmızı/camgöbeği kayma, `--glitch-a/b`) ürünün kendi imzasıdır, vurgu rengi sayılmaz.
- Telefon modunun sekme yapısı (Sohbet / Beyin / Ne diyor?) ve DOM kimlikleri `app.js` tarafından kullanılır; değiştirilmez.
