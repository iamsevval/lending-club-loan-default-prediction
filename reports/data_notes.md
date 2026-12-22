# Veri Hazırlığı ve Bölme Notları

## Örneklem ve Bölmeler
- **Ham veri:** `data/raw/accepted_2007_to_2018Q4.csv.gz` (2.260.701 satır, 151 sütun)
- **Temizlenmiş veri (2013–2015, sonuçlanmış krediler):** `data/processed/lending_club_cleaned.csv.gz` (733.453 satır, 76 sütun; 75 özellik + `target`)
- **Örneklem:** `data/processed/lending_club_sampled.csv.gz` (300.000 satır, 76 sütun; yıl ve hedefe göre katmanlı örnekleme, `random_state=42`, genel temerrüt oranı `%18.81`)
- **Ana bölme (`data/split_idx.npz` — %80/10/10 katmanlı rastgele, `issue_year + target` tabakalı, `seed=42`):**
  - `train_idx`: 240.000 satır (temerrüt oranı: `%18.81`)
  - `val_idx`: 30.000 satır (temerrüt oranı: `%18.81`)
  - `test_idx`: 30.000 satır (temerrüt oranı: `%18.81`)
  - `knn_idx`: 50.000 satır (`train_idx` alt kümesi)
- **Zamansal duyarlılık bölmesi (`data/split_idx_temporal.npz`):**
  - `train_idx`: 118.452 satır (Ocak 2013 – Eylül 2014, temerrüt oranı: `%16.98`)
  - `test_idx`: 153.608 satır (Ocak 2015 – Aralık 2015, temerrüt oranı: `%20.19`)
  - Ara dönem (Ekim–Aralık 2014): 27.940 satır (hariç bırakıldı)
  - Not: Rastgele bölmenin `train_idx` kümesi ile 2015 `test_idx` kümesi arasında **122.887 ortak satır** bulunduğundan, rastgele bölmede eğitilen model 2015'te test edilmez. Seçilen yapılandırma sabit hiperparametrelerle yalnızca `split_idx_temporal.npz["train_idx"]` üzerinde sıfırdan eğitilip `test_idx` üzerinde bir kez değerlendirilir.

## Bölme Öncesi Temizlik Kararlarının Yeni Train (n=240.000) Doğrulaması
Doğrulama scripti: `audit_train_missing.py`

### 1. Yüksek eksiklik nedeniyle çıkarılan 14 sütun (ham veriden)
- Yeni eğitim kümesinde (`n=240.000`) eksiklik oranları:
  - `il_util`: `%97.79` (2013–2014: `%100.00`, 2015: `%95.67`)
  - `mths_since_rcnt_il`: `%97.51` (2013–2014: `%100.00`, 2015: `%95.13`)
  - Diğer 12 sütun (`max_bal_bc`, `inq_last_12m`, `open_il_24m`, `total_cu_tl`, `open_rv_24m`, `open_rv_12m`, `total_bal_il`, `inq_fi`, `open_acc_6m`, `open_act_il`, `open_il_12m`, `all_util`): `%97.43` (2013–2014: `%100.00`, 2015: `%94.99`)
- Karar yeni eğitim kümesinde de tamamen geçerlidir (tümü >%97 eksik).

### 2. Alan bilgisi / sızıntı önleme amaçlı çıkarılan sütunlar
- Kimlik / serbest metin: `id`, `member_id`, `url`, `desc`, `title`, `emp_title`
- Hedefin orijinali ve kredi sonrası / ödeme / hardship / borç yapılandırma bilgileri: `loan_status`, `out_prncp*`, `total_pymnt*`, `total_rec_*`, `recoveries`, `collection_recovery_fee`, `last_pymnt_*`, `next_pymnt_d`, `last_credit_pull_d`, `last_fico_range_*`, `hardship_*`, `deferral_term`, `payment_plan_start_date`, `orig_projected_additional_accrued_interest`, `debt_settlement_*`, `settlement_*`
- Tamamı eksik ortak başvuru sütunları: `annual_inc_joint`, `dti_joint`, `verification_status_joint`, `revol_bal_joint`, `sec_app_*`
- `pymnt_plan`, `funded_amnt_inv`: alan bilgisi / tekrarlı bilgi.

### 3. `transform_features` ve ortak `prepare_features` (hizalanmış)
- `policy_code`: tek değerli (`nunique=1`).
- `disbursement_method`: tek değerli (`nunique=1`).
- `funded_amnt`: `loan_amnt` ile korelasyon `0.9999996` (tekrarlı bilgi).
- `zip_code`: yüksek kardinalite (temizlenmiş 733.453 satırda 928, 300.000 örneklemde 891, eğitim kümesinde `nunique=887`) ve olası coğrafi/demografik vekil.
- `issue_year`: model girdisinden çıkarıldı (özellikle zamansal analizde görülmemiş yıl değeri oluşmaması için).
- `loan_to_income = loan_amnt / annual_inc` (`annual_inc == 0` -> `NaN`) ortak `src/modeling_pipelines.prepare_features()` ile eklendi.
- Toplam ham modelleme özniteliği sayısı: **72** (`issue_month`, `credit_history_months` ve `loan_to_income` dahil).

### 4. `mths_since_*`, sıralı `emp_length` ve seyrek kategoriler
- Tutulan `mths_since_*` sütunlarının yeni train eksiklik oranları:
  - `mths_since_last_record`: `%82.98`
  - `mths_since_recent_bc_dlq`: `%74.54`
  - `mths_since_last_major_derog`: `%72.44`
  - `mths_since_recent_revol_delinq`: `%65.03`
  - `mths_since_last_delinq`: `%50.08`
  - Anlam: NaN çoğunlukla "olay hiç yaşanmadı" demektir; sütunlar tutuldu ve `SimpleImputer(..., add_indicator=True)` ile eksiklik göstergesi eklendi.
- `emp_length`: ortak `EMP_LENGTH_ORDER` ile `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)` kullanılarak sıralı kodlanır.
- Diğer kategorik değişkenler: tüm ekipte birebir aynı olacak şekilde `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50)` kullanılır.
- Ön işleme sonrası toplam kodlanmış öznitelik sayısı: **198** (sayısal eksiklik göstergeleri dahil; `loan_to_income` için train'de 1 eksik değer bulunduğundan gösterge sütunu üretilir).
- Öznitelik seçimi yöntemleri: Şevval Arslan gömülü (`SelectFromModel(RandomForestClassifier)`), Zeynep Ekinci filtre tabanlı (`SelectKBest(f_classif)`).

## Sınıf Dengesizliği ve Ortak Ölçütler
- `LogisticRegression` ve `HistGradientBoostingClassifier`: `class_weight="balanced"`.
- `GaussianNB` ve `AdaBoostClassifier`: `imblearn.pipeline.Pipeline` içinde `RandomUnderSampler(random_state=42)`.
- `DummyClassifier(strategy="prior")`: her iki değerlendirmede referans satır olarak yer alır.
- Ortak 4 ölçüt (pozitif sınıf = Charged Off / `1`): **PR-AUC (birincil)**, **ROC-AUC**, **F1**, **Recall**.
