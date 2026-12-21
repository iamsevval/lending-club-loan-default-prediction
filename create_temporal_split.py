
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path("data/processed/lending_club_sampled.csv.gz")
OUTPUT_PATH = Path("data/split_idx_temporal.npz")

print("Örneklem okunuyor...")
df = pd.read_csv(DATA_PATH)

# Tarihleri dönüştür
dates = pd.to_datetime(df["issue_d"], errors="coerce")

if dates.isna().any():
    raise ValueError("issue_d sütununda geçersiz tarihler var.")

# Kronolojik eğitim ve test dönemleri
train_mask = (
    (dates >= "2013-01-01") &
    (dates <= "2014-09-30")
)

test_mask = (
    (dates >= "2015-01-01") &
    (dates <= "2015-12-31")
)

# Satır indekslerini al
train_idx = np.flatnonzero(train_mask.to_numpy())
test_idx = np.flatnonzero(test_mask.to_numpy())

# Kontroller
assert len(train_idx) > 0
assert len(test_idx) > 0
assert len(np.intersect1d(train_idx, test_idx)) == 0

assert dates.iloc[train_idx].max() <= pd.Timestamp("2014-09-30")
assert dates.iloc[test_idx].min() >= pd.Timestamp("2015-01-01")

# Kaydet
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

np.savez_compressed(
    OUTPUT_PATH,
    train_idx=train_idx,
    test_idx=test_idx,
    n_rows=np.array(len(df))
)

print("\nTemporal split başarıyla oluşturuldu.")
print("Train kayıt sayısı:", len(train_idx))
print("Test kayıt sayısı:", len(test_idx))
print("Train son tarihi:", dates.iloc[train_idx].max())
print("Test ilk tarihi:", dates.iloc[test_idx].min())
print("Kaydedilen dosya:", OUTPUT_PATH)
