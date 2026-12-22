# Plaka Tanıma Sistemi

Videodaki araç plakalarını bulan, kareler boyunca takip eden ve okuyan bir Python uygulaması. Plakanın yerini
**YOLOv8**, üzerindeki yazıyı **PaddleOCR** okur; sonuç Türk plaka kurallarına göre doğrulanır.

TEKNOFEST 2026 *5G ve Yapay Zekâ ile Akıllı Yol Güvenliği Yarışması* için geliştirdim. Takımımız
745 takım arasından finale kalan 20 takımdan biri oldu.

**[Test videosunu izle](https://youtube.com/shorts/l7-VJEXp3dQ)**

> **English:** Detects, tracks and reads Turkish licence plates in video with YOLOv8, ByteTrack and
> PaddleOCR. Built for TEKNOFEST 2026, where our team was one of 20 finalists out of 745.

## Nasıl çalışır?

```mermaid
flowchart LR
    A[Video] --> B[YOLOv8<br>plaka tespiti]
    B --> C[ByteTrack<br>plaka takibi]
    C --> D[Kırpma ve<br>3 kat büyütme]
    D --> E[PaddleOCR<br>okuma]
    E --> F[Plaka kuralı<br>doğrulaması]
    F --> G[Oylama]
    G --> H[Sonuç tablosu]
```

- **Tek kareye güvenmez.** Takip edilen her plaka için en fazla 5 geçerli okuma toplanır, en çok oy alan plaka seçilir.
- **OCR hatalarını düzeltir.** Rakam olması gereken yerdeki `O` sıfıra, harf olması gereken yerdeki `8`
  B'ye çevrilir. İl kodu 01-81 arasında değilse okuma reddedilir.
- **Benzer sonuçları birleştirir.** Son raporda en az %85 benzeyen plakalar tek plaka sayılır.
- **Videoyu ayrı bir iş parçacığında okur.** Böylece kare okuma, tespit ve OCR'ı bekletmez.

| Ham OCR çıktısı | Sonuç |
|---|---|
| `TR34ABC123` | `34ABC123` |
| `O6 AB 1234` | `06AB1234` |
| `34A8C123` | `34ABC123` |
| `99ABC123` | Reddedildi (geçersiz il kodu) |

## Model sonuçları

Plaka tespit modelinin (YOLOv8n) doğrulama setindeki değerleri:

| Metrik | Değer |
|---|---|
| Precision | 0,900 |
| Recall | 0,806 |
| mAP50 | 0,906 |
| mAP50-95 | 0,672 |

Bu değerler yalnızca plakanın yerini bulma başarısını gösterir, yazıyı okuma doğruluğunu değil.

## Kurulum

Python 3.11 ile kurulumu denendi.

```bash
git clone https://github.com/LogStormKing/Plaka_Okuma.git
cd Plaka_Okuma
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Kullanım

1. Videonu proje klasörüne `test_videosu.mp4` adıyla koy ya da `yapayzekalı.py` içindeki `VIDEO_YOLU` değerini değiştir.
2. Çalıştır:

```bash
python yapayzekalı.py
```

İlk çalıştırmada PaddleOCR modelleri indirilir, bu yüzden internet gerekir. Çıkmak için video penceresinde `q`
tuşuna bas. Video bitince okunan plakalar terminalde tablo olarak gösterilir.

## Dosyalar

| Dosya | Görevi |
|---|---|
| `yapayzekalı.py` | Tespit, takip, okuma ve raporlama |
| `plaka_egitimi.py` | YOLOv8 eğitim betiği |
| `teknofest_model.pt` | Eğitilmiş plaka tespit modeli |

Eğitim veri seti repoda yer almaz.

## Sınırlar

- Yalnızca standart sivil Türk plakalarını kabul eder; yabancı ve özel plakalar reddedilir.
- Okuma doğruluğu henüz etiketli bir test setinde ölçülmedi.
- Video yolu ve eşik değerleri kodun içinde ayarlanır.
