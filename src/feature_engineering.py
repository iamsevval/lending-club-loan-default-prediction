import pandas as pd

# Gerekçe: policy_code ve disbursement_method tek değerli; funded_amnt loan_amnt'in
# kopyası; zip_code yüksek kardinalite (928 değer) ve olası coğrafi/demografik vekil.
EXTRA_DROP = ["policy_code", "disbursement_method", "funded_amnt", "zip_code"]


def transform_features(df):
    """
    Tarih sütunlarından model için anlamlı özellikler üretir.
    Orijinal veri çerçevesini değiştirmez.
    """
    df = df.copy()

    issue_date = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
    earliest_date = pd.to_datetime(df["earliest_cr_line"], format="%b-%Y", errors="coerce")

    df["issue_year"] = issue_date.dt.year
    df["issue_month"] = issue_date.dt.month

    df["credit_history_months"] = (
        (issue_date.dt.year - earliest_date.dt.year) * 12
        + issue_date.dt.month
        - earliest_date.dt.month
    )

    df = df.drop(columns=["issue_d", "issue_date", "earliest_cr_line"], errors="ignore")
    df = df.drop(columns=EXTRA_DROP, errors="ignore")

    return df