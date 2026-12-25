# Değerlendirme Sorularının Cevapları

**1. Bu problem neden bir regresyon problemidir?**
Tahmin edilen değer (günlük enerji tüketimi, kWh) bir sınıf değil, sürekli bir sayıdır. Bu yüzden çıkışta tek nöron ve linear aktivasyon kullanılır.

**2. MSE ve MAE kayıp fonksiyonları arasındaki fark nedir?**
MSE hataların karelerinin, MAE ise mutlak değerlerinin ortalamasını alır. MSE'nin birimi kWh², MAE'nin birimi kWh'tir. MAE tüm hataları büyüklükleriyle orantılı cezalandırır, aykırı değerlerden daha az etkilenir.

**3. Hangi kayıp fonksiyonu büyük tahmin hatalarına karşı daha duyarlıdır?**
MSE. Hatanın karesini aldığı için büyük hatalar çok daha fazla ceza alır. Örneğin hata 2'den 10'a çıkınca MAE katkısı 5 kat, MSE katkısı 25 kat artar.

**4. Optimizer ve kayıp fonksiyonu arasındaki fark nedir?**
Kayıp fonksiyonu modelin ne kadar hata yaptığını ölçer. Optimizer (burada Adam) bu hatayı azaltmak için gradyanları kullanarak ağırlıkları günceller.

**5. Modeli kaydetmenin ve yeniden yüklemenin avantajları nelerdir?**
Eğitimi tekrarlamadan tahmin yapılabilir, zaman ve işlem gücü kazanılır. Model başka bilgisayarda veya uygulamada kullanılabilir ve aynı sonuçlar yeniden elde edilebilir. Yeni verinin aynı şekilde ölçeklenmesi için ölçekleyici de kaydedilmelidir.
