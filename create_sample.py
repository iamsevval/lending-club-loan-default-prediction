
from pathlib import Path

import pandas as pd

# Proje yolları
DATA_PATH = Path("data/processed/lending_club_cleaned.csv.gz")
if not DATA_PATH.exists():
    DATA_PATH = Path("data/processed/lending_club_cleaned.csv")
OUTPUT_PATH = Path("data/processed/lending_club_sampled.csv.gz")

# Sabitler
SAMPLE_SIZE = 300_000
RANDOM_STATE = 42

print("Veri seti okunuyor...")

df = pd.read_csv(DATA_PATH)

print("Orijinal veri boyutu:", df.shape)

# Tarih bilgisini ay/yıl formatından gerçek tarihe dönüştür
df["issue_d"] = pd.to_datetime(
    df["issue_d"],
    format="%b-%Y",
    errors="coerce"
)

if df["issue_d"].isna().any():
    raise ValueError("issue_d sütununda dönüştürülemeyen tarihler var.")

if df["target"].isna().any():
    raise ValueError("target sütununda eksik değer var.")

# Yıl ve hedef değişkenine göre tabakalı örnekleme
df["issue_year"] = df["issue_d"].dt.year

sampled = (
    df.groupby(["issue_year", "target"], group_keys=False)
    .sample(
        frac=SAMPLE_SIZE / len(df),
        random_state=RANDOM_STATE
    )
)

# Tam olarak 300.000 kayıt seç
if len(sampled) > SAMPLE_SIZE:
    sampled = sampled.sample(
        n=SAMPLE_SIZE,
        random_state=RANDOM_STATE
    )

elif len(sampled) < SAMPLE_SIZE:
    remaining = df.drop(index=sampled.index)

    extra = remaining.sample(
        n=SAMPLE_SIZE - len(sampled),
        random_state=RANDOM_STATE
    )

    sampled = pd.concat([sampled, extra])

# Karıştır ve indeksleri sıfırla (sızıntı/kimlik sütunu ekleme!)
sampled = sampled.sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)

# Yardımcı örnekleme sütununu kaldır
sampled = sampled.drop(columns=["issue_year"])

# Kaydet
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
sampled.to_csv(OUTPUT_PATH, index=False, compression="gzip")

print("\nÖrneklem başarıyla oluşturuldu.")
print("Örneklem boyutu:", sampled.shape)
print("\nHedef dağılımı:")
print(sampled["target"].value_counts())
print("\nHedef oranları:")
print(sampled["target"].value_counts(normalize=True))
print("\nYıllara göre kayıt sayıları:")
print(sampled["issue_d"].dt.year.value_counts().sort_index())
print("\nKaydedilen dosya:", OUTPUT_PATH)
