# %% [markdown]
# # Akıllı Ev Enerji Tüketimi Tahmini (Yapay Sinir Ağı)
# Sıcaklık, kişi sayısı, aktif cihaz sayısı ve kullanım süresinden günlük enerji tüketimi (kWh) tahmini.

# %%
import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

SEED = 42
keras.utils.set_random_seed(SEED)
os.makedirs("grafikler", exist_ok=True)

# %% [markdown]
# ## 1. Veri setinin oluşturulması
# Tüketim = temel yük + ısıtma/soğutma (22 °C'den uzaklık) + kişi etkisi + cihaz sayısı x süre + rastgele sapma

# %%
rng = np.random.default_rng(SEED)
n = 2000
sicaklik = rng.uniform(-5, 40, n).round(1)
kisi = rng.integers(1, 7, n)
cihaz = rng.integers(1, 21, n)
sure = rng.uniform(1, 12, n).round(1)
gurultu = rng.normal(0, 0.8, n)

enerji = 3 + 0.25 * np.abs(sicaklik - 22) + 0.8 * kisi + 0.15 * cihaz * sure + gurultu

pd.DataFrame({
    "ortam_sicakligi": sicaklik,
    "kisi_sayisi": kisi,
    "aktif_cihaz_sayisi": cihaz,
    "ortalama_kullanim_suresi": sure,
    "enerji_tuketimi_kwh": enerji.clip(min=0.5).round(2),
}).to_csv("enerji_veri_seti.csv", index=False)

# %% [markdown]
# ## 2. Veri ön işleme

# %%
df = pd.read_csv("enerji_veri_seti.csv")
print("Boyut:", df.shape)
print("\nEksik veri sayısı:")
print(df.isnull().sum())
print(df.describe().round(2))

# %%
# Bağımsız değişkenler (X) ve bağımlı değişken (y)
ozellikler = ["ortam_sicakligi", "kisi_sayisi", "aktif_cihaz_sayisi", "ortalama_kullanim_suresi"]
X = df[ozellikler]
y = df["enerji_tuketimi_kwh"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=SEED)

# Ölçekleyici yalnızca eğitim verisine fit edilir; test bilgisi eğitime sızmaz
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)
print("Eğitim:", X_train_s.shape, "Test:", X_test_s.shape)

# %% [markdown]
# ## 3. Model mimarisi
# Çıkış sürekli bir sayı olduğu için çıkış katmanında linear aktivasyon kullanılır.

# %%
def model_olustur():
    return keras.Sequential([
        keras.layers.Input(shape=(4,)),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(1, activation="linear"),
    ])

model_mse = model_olustur()
model_mae = model_olustur()
model_mae.set_weights(model_mse.get_weights())  # aynı başlangıç ağırlıkları

model_mse.summary()
print("Toplam parametre sayısı:", model_mse.count_params())

# %% [markdown]
# ## 4. Eğitim (MSE ve MAE)

# %%
def egit(model, kayip):
    keras.utils.set_random_seed(SEED)  # iki modelde aynı karıştırma sırası
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), loss=kayip)
    return model.fit(X_train_s, y_train.values, epochs=20, batch_size=32,
                     validation_split=0.20, verbose=2)

gecmis_mse = egit(model_mse, "mean_squared_error")

# %%
gecmis_mae = egit(model_mae, "mean_absolute_error")

# %% [markdown]
# ## 5. Performans değerlendirmesi

# %%
tahminler = {
    "MSE modeli": model_mse.predict(X_test_s, verbose=0).ravel(),
    "MAE modeli": model_mae.predict(X_test_s, verbose=0).ravel(),
}
sonuclar = pd.DataFrame({
    ad: {
        "MSE": mean_squared_error(y_test, t),
        "MAE": mean_absolute_error(y_test, t),
        "RMSE": np.sqrt(mean_squared_error(y_test, t)),
        "R2": r2_score(y_test, t),
    } for ad, t in tahminler.items()
}).T
print(sonuclar.round(4))

# %%
fig, eksenler = plt.subplots(1, 2, figsize=(12, 4))
for eksen, gecmis, ad in zip(eksenler, [gecmis_mse, gecmis_mae], ["MSE", "MAE"]):
    eksen.plot(range(1, 21), gecmis.history["loss"], label="Eğitim")
    eksen.plot(range(1, 21), gecmis.history["val_loss"], label="Doğrulama")
    eksen.set(title=f"{ad} modeli kayıp grafiği", xlabel="Epoch", ylabel=f"Kayıp ({ad})")
    eksen.legend()
plt.tight_layout()
plt.savefig("grafikler/kayip_grafikleri.png", dpi=150)
plt.show()

# %%
fig, eksenler = plt.subplots(1, 2, figsize=(12, 5))
sinir = [y_test.min(), y_test.max()]
for eksen, (ad, t) in zip(eksenler, tahminler.items()):
    eksen.scatter(y_test, t, s=12, alpha=0.6)
    eksen.plot(sinir, sinir, "r--", label="İdeal tahmin")
    eksen.set(title=f"{ad}: gerçek ve tahmin", xlabel="Gerçek (kWh)", ylabel="Tahmin (kWh)")
    eksen.legend()
plt.tight_layout()
plt.savefig("grafikler/gercek_vs_tahmin.png", dpi=150)
plt.show()

# %%
en_iyi = sonuclar["RMSE"].idxmin()
print(f"Test RMSE değeri daha düşük olan, daha başarılı model: {en_iyi}")

# %% [markdown]
# ## 6. Kaydetme, yeniden yükleme ve 3 senaryo

# %%
{"MSE modeli": model_mse, "MAE modeli": model_mae}[en_iyi].save("enerji_tahmin_modeli.keras")
joblib.dump(scaler, "olcekleyici.pkl")

yuklenen_model = keras.models.load_model("enerji_tahmin_modeli.keras")
yuklenen_scaler = joblib.load("olcekleyici.pkl")

senaryolar = pd.DataFrame(
    [[22, 1, 4, 3], [5, 4, 10, 6], [36, 5, 16, 9]],
    columns=ozellikler,
    index=["Tek kişilik ev, ılık gün", "4 kişilik aile, kış günü", "Kalabalık ev, sıcak yaz günü"],
)
senaryolar["tahmin_kwh"] = yuklenen_model.predict(
    yuklenen_scaler.transform(senaryolar[ozellikler]), verbose=0).ravel().round(2)
for ad, satir in senaryolar.iterrows():
    print(f"{ad}: {satir['tahmin_kwh']:.2f} kWh")

# %%
with open("sonuclar.json", "w", encoding="utf-8") as f:
    json.dump({"metrikler": sonuclar.round(4).to_dict("index"), "en_iyi": en_iyi,
               "senaryolar": senaryolar["tahmin_kwh"].astype(float).round(2).to_dict()},
              f, ensure_ascii=False, indent=2)
