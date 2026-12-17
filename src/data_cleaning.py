
import pandas as pd

from src.config import (
    RAW_DATA_PATH,
    PROCESSED_DATA_PATH,
    CHUNK_SIZE,
    TARGET_COLUMN,
    TARGET_MAPPING,
    START_YEAR,
    END_YEAR
)

# İlk aşamada çıkarılacak sütunlar
DROP_COLUMNS = [
    # Kimlik ve gereksiz bilgiler
    "id",
    "member_id",
    "url",
    "desc",
    "title",

    # Hedefin orijinal hali
    "loan_status",

    # Ortak başvuru sahibi bilgileri
    "annual_inc_joint",
    "dti_joint",
    "verification_status_joint",
    "revol_bal_joint",

    # Tamamı eksik ortak başvuru sahibi sütunları
    "sec_app_fico_range_low",
    "sec_app_fico_range_high",
    "sec_app_earliest_cr_line",
    "sec_app_inq_last_6mths",
    "sec_app_mort_acc",
    "sec_app_open_acc",
    "sec_app_revol_util",
    "sec_app_open_act_il",
    "sec_app_num_rev_accts",
    "sec_app_chargeoff_within_12_mths",
    "sec_app_collections_12_mths_ex_med",
    "sec_app_mths_since_last_major_derog",

    # Ödeme ve kredi sonrası bilgiler
    "out_prncp",
    "out_prncp_inv",
    "total_pymnt",
    "total_pymnt_inv",
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "recoveries",
    "collection_recovery_fee",
    "last_pymnt_d",
    "last_pymnt_amnt",
    "next_pymnt_d",
    "last_credit_pull_d",
    "last_fico_range_high",
    "last_fico_range_low",

    # Hardship bilgileri
    "hardship_flag",
    "hardship_type",
    "hardship_reason",
    "hardship_status",
    "deferral_term",
    "hardship_amount",
    "hardship_start_date",
    "hardship_end_date",
    "payment_plan_start_date",
    "hardship_length",
    "hardship_dpd",
    "hardship_loan_status",
    "orig_projected_additional_accrued_interest",
    "hardship_payoff_balance_amount",
    "hardship_last_payment_amount",

    # Borç yapılandırma bilgileri
    "debt_settlement_flag",
    "debt_settlement_flag_date",
    "settlement_status",
    "settlement_date",
    "settlement_amount",
    "settlement_percentage",
    "settlement_term",

    # Çok yüksek eksikliğe sahip diğer sütunlar
    "il_util",
    "mths_since_rcnt_il",
    "max_bal_bc",
    "inq_last_12m",
    "open_il_24m",
    "total_cu_tl",
    "open_rv_24m",
    "open_rv_12m",
    "total_bal_il",
    "inq_fi",
    "open_acc_6m",
    "open_act_il",
    "open_il_12m",
    "all_util",

    "emp_title",
    "pymnt_plan",
    "funded_amnt_inv",
]

def load_data_sample(nrows=5):
    """Orijinal veri setinden örnek satırlar okur."""
    return pd.read_csv(
        RAW_DATA_PATH,
        compression="gzip",
        nrows=nrows,
        low_memory=False
    )


def audit_dataset():
    """Büyük veri setinin genel yapısını ve eksik değerlerini inceler."""

    total_rows = 0
    missing_counts = None
    target_counts = pd.Series(dtype="int64")
    columns = None

    reader = pd.read_csv(
        RAW_DATA_PATH,
        compression="gzip",
        chunksize=CHUNK_SIZE,
        low_memory=False
    )

    for chunk_number, chunk in enumerate(reader, start=1):

        total_rows += len(chunk)

        if columns is None:
            columns = chunk.columns.tolist()
            missing_counts = pd.Series(
                0,
                index=columns,
                dtype="int64"
            )

        missing_counts += chunk.isna().sum()

        current_counts = chunk[TARGET_COLUMN].value_counts(
            dropna=False
        )

        target_counts = target_counts.add(
            current_counts,
            fill_value=0
        )

        print(
            f"{chunk_number}. parça incelendi | "
            f"Toplam satır: {total_rows:,}"
        )

    missing_report = pd.DataFrame({
        "missing_count": missing_counts,
        "missing_percentage": missing_counts / total_rows * 100
    }).sort_values(
        "missing_percentage",
        ascending=False
    )

    target_report = target_counts.rename("count").to_frame()
    target_report["percentage"] = (
        target_report["count"] / total_rows * 100
    )

    return {
        "total_rows": total_rows,
        "total_columns": len(columns),
        "missing_report": missing_report,
        "target_report": target_report
    }


def get_column_information():
    """Sütun adlarını ve veri tiplerini getirir."""
    sample = load_data_sample(nrows=1000)

    return pd.DataFrame({
        "column": sample.columns,
        "data_type": sample.dtypes.astype(str).values
    })


def clean_data():
    """
    2013-2015 dönemindeki sonuçlanmış kredileri seçer.
    Hedef değişkeni ikili sınıfa dönüştürür.
    Veriyi parçalar halinde işleyerek kaydeder.
    """

    PROCESSED_DATA_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    reader = pd.read_csv(
        RAW_DATA_PATH,
        compression="gzip",
        chunksize=CHUNK_SIZE,
        low_memory=False
    )

    total_saved = 0
    first_chunk = True

    for chunk_number, chunk in enumerate(reader, start=1):

        # Tarih sütununu dönüştür
        issue_date = pd.to_datetime(
            chunk["issue_d"],
            format="%b-%Y",
            errors="coerce"
        )

        # Yıl filtresi
        issue_year = issue_date.dt.year

        year_mask = (
            issue_year.between(START_YEAR, END_YEAR)
        )

        # Sonuçlanmış kredi durumlarını seç
        target_mask = chunk[TARGET_COLUMN].isin(
            TARGET_MAPPING.keys()
        )

        # İki koşulu birleştir
        cleaned_chunk = chunk.loc[
            year_mask & target_mask
        ].copy()

        if cleaned_chunk.empty:
            continue

        # Hedef değişkeni oluştur
        cleaned_chunk["target"] = (
            cleaned_chunk[TARGET_COLUMN]
            .map(TARGET_MAPPING)
            .astype("int8")
        )
        # Gereksiz ve tahmin anında bilinmeyen sütunları çıkar
        cleaned_chunk = cleaned_chunk.drop(
            columns=DROP_COLUMNS,
            errors="ignore"
        )

        # CSV dosyasına ekle
        cleaned_chunk.to_csv(
            PROCESSED_DATA_PATH,
            index=False,
            mode="w" if first_chunk else "a",
            header=first_chunk
        )

        total_saved += len(cleaned_chunk)
        first_chunk = False

        print(
            f"{chunk_number}. parça işlendi | "
            f"Kaydedilen toplam kayıt: {total_saved:,}"
        )

    print("\nTemizleme tamamlandı.")
    print(f"Toplam kayıt: {total_saved:,}")
    print(f"Dosya konumu: {PROCESSED_DATA_PATH}")

    return total_saved
