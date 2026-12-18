# Ek sütun çıkarımları (transform_features içinde)
- policy_code, disbursement_method: tek değerli, bilgi taşımaz.
- funded_amnt: loan_amnt ile korelasyon 0.9999998, tekrar eden bilgi.
- zip_code: yüksek kardinalite (928 değer) ve olası coğrafi/demografik vekil.
- issue_year: model girdisinden çıkarıldı (train 2013-2014, test 2015; görülmemiş değer).
- mths_since_* (5 sütun): NaN çoğunlukla "hiç olmadı" anlamında, tutuldu; add_indicator=True.