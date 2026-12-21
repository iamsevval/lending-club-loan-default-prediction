
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/processed/lending_club_sampled.csv.gz")
OUTPUT_PATH = Path("data/split_idx.npz")

RANDOM_STATE = 42

print("Örneklem okunuyor...")
df = pd.read_csv(DATA_PATH)

if len(df) != 300_000:
    raise ValueError(f"Beklenen 300.000 satır, bulunan: {len(df)}")

# Hedef ve yıl bilgisi
y = df["target"].astype(int)
issue_year = pd.to_datetime(df["issue_d"]).dt.year

# Hedef ve kredi yılı birlikte tabakalama değişkeni
stratify_key = issue_year.astype(str) + "_" + y.astype(str)

# Önce %80 train, %20 geçici küme
train_idx, temp_idx = train_test_split(
    np.arange(len(df)),
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=stratify_key
)

# Geçici kümeyi %10 validation, %10 test olarak böl
val_idx, test_idx = train_test_split(
    temp_idx,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=stratify_key.iloc[temp_idx]
)

# KNN için train içinden 50.000 indeks
knn_idx = np.random.default_rng(RANDOM_STATE).choice(
    train_idx,
    size=50_000,
    replace=False
)

# Kontroller
assert len(train_idx) == 240_000
assert len(val_idx) == 30_000
assert len(test_idx) == 30_000

assert len(np.intersect1d(train_idx, val_idx)) == 0
assert len(np.intersect1d(train_idx, test_idx)) == 0
assert len(np.intersect1d(val_idx, test_idx)) == 0

assert len(np.union1d(np.union1d(train_idx, val_idx), test_idx)) == len(df)

# Kaydet
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

np.savez_compressed(
    OUTPUT_PATH,
    train_idx=train_idx,
    val_idx=val_idx,
    test_idx=test_idx,
    knn_idx=knn_idx,
    seed=np.array(RANDOM_STATE),
    n_rows=np.array(len(df))
)

print("\nBölme başarıyla tamamlandı.")
print("Train:", len(train_idx))
print("Validation:", len(val_idx))
print("Test:", len(test_idx))
print("KNN:", len(knn_idx))
print("Toplam:", len(train_idx) + len(val_idx) + len(test_idx))
print("Kaydedildi:", OUTPUT_PATH)
