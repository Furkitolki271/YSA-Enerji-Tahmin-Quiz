# YSA-Enerji-Tahmin-Quiz

## Projenin amacı
Akıllı ev verilerinden (ortam sıcaklığı, kişi sayısı, aktif cihaz sayısı, ortalama kullanım süresi) günlük enerji tüketimini (kWh) yapay sinir ağı ile tahmin etmek.

## Veri seti
`enerji_veri_seti.csv`: 2000 satırlık sentetik veri. Tüketim; temel yük, 22 °C'den uzaklık, kişi sayısı ve cihaz sayısı x kullanım süresi ile hesaplanıp küçük rastgele sapmalar eklenmiştir. Veri %80 eğitim, %20 test olarak ayrılmıştır.

## Model mimarisi
| Katman | Nöron | Aktivasyon | Parametre |
|---|---|---|---|
| Giriş | 4 | - | 0 |
| Gizli 1 | 64 | ReLU | 320 |
| Gizli 2 | 32 | ReLU | 2080 |
| Gizli 3 | 16 | ReLU | 528 |
| Çıkış | 1 | Linear | 17 |

**Toplam: 2945 parametre**

## Kayıp fonksiyonları ve eğitim
Aynı mimari, aynı veri ve aynı başlangıç ağırlıklarıyla iki model eğitilmiştir: biri **MSE**, diğeri **MAE** ile.
Adam (learning rate 0.001), 20 epoch, batch size 32, validation split 0.20.

## Model karşılaştırması (test verisi)
| Model | MSE | MAE | RMSE | R² |
|---|---|---|---|---|
| MSE modeli | 1.4482 | 0.9470 | 1.2034 | 0.9768 |
| **MAE modeli** | **1.0131** | **0.8049** | **1.0065** | **0.9838** |

MAE ile eğitilen model dört ortak metriğin hepsinde daha iyi sonuç verdiği için daha başarılı bulunmuş ve `enerji_tahmin_modeli.keras` olarak kaydedilmiştir. Bu sonuç bu veri seti ve bu eğitim ayarları için geçerlidir.

![Kayıp grafikleri](grafikler/kayip_grafikleri.png)
![Gerçek ve tahmin](grafikler/gercek_vs_tahmin.png)

## Örnek tahminler
| Senaryo | Sıcaklık | Kişi | Cihaz | Süre | Tahmin |
|---|---|---|---|---|---|
| Tek kişilik ev, ılık gün | 22 °C | 1 | 4 | 3 saat | 7.10 kWh |
| 4 kişilik aile, kış günü | 5 °C | 4 | 10 | 6 saat | 18.81 kWh |
| Kalabalık ev, sıcak yaz günü | 36 °C | 5 | 16 | 9 saat | 31.86 kWh |

## Çalıştırma
```
pip install tensorflow scikit-learn pandas matplotlib joblib
python enerji_tahmin.py
```

Değerlendirme sorularının cevapları: [CEVAPLAR.md](CEVAPLAR.md)
