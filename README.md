# Fluo-N2DH-GOWT1 Hücre Sayımı — Sayısal Görüntü İşleme Ara Sınav Projesi

Bu depo, **Fluo-N2DH-GOWT1** mikroskopi veri seti üzerinde hücre segmentasyonu ve sayımı amacıyla geliştirilen sayısal görüntü işleme hattını, temel (baseline) yaklaşımı ve ablasyon deneylerini içermektedir.

## Depo Yapısı

```text
├── figures/                  # Görseller, örnek segmentasyon çıktıları ve histogramlar
├── results/                  # Deney sonuçları ve nihai pipeline çıktıları
├── src/
│   ├── baseline.py           # Temel (Otsu + Bağlı Bileşen Analizi) hücre sayım/segmentasyon modülü
│   └── data_loader.py        # Fluo-N2DH-GOWT1 veri yükleme ve ön hazırlık modülü
├── ablation_experiments.json # E01–E12 ablasyon deneylerinin yapılandırma dosyası
├── main.ipynb                # Uçtan uca deney ve analiz Google Colab defteri
├── teknik_rapor.pdf          # Ara sınav teknik raporu (PDF)
└── README.md                 # Proje dokümantasyonu
```

## Modüller ve Deneyler

* **`src/data_loader.py`:** Görüntü ve veri seti dosyalarının okunması ve işleme hattına hazırlanması.
* **`src/baseline.py`:** Ön işleme sonrası **Otsu eşikleme** ve **Bağlı Bileşen Analizi (Connected Components)** ile temel hücre segmentasyonu ve sayımı.
* **Ablasyon Çalışmaları (`E01–E12`):** `ablation_experiments.json` ile tanımlanan 12 kontrollü deney.
* **Veri Gizliliği:** Ham veri seti dosyaları depo boyutunu ve gizlilik sınırlarını korumak amacıyla depoya eklenmemiştir; `main.ipynb` ilgili dizin/Drive yolları üzerinden çalıştırılır.

## Çalıştırma

1. `main.ipynb` dosyasını **Google Colab** veya yerel Python ortamında açın.
2. Veri seti yolunu ve `ablation_experiments.json` yapılandırmasını kontrol edin.
3. `src/data_loader.py` ve `src/baseline.py` modüllerini kullanarak temel modeli ve deneyleri çalıştırın; görselleri `figures/`, sonuçları `results/` altında inceleyin.

## Dokümantasyon

* Yöntem detayları, deney tabloları ve sonuç yorumları için depodaki **PDF teknik raporu** incelenebilir.
