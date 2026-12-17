
import pandas as pd


def transform_features(df):
    """
    Tarih sütunlarından model için anlamlı özellikler üretir.
    Orijinal veri çerçevesini değiştirmez.
    """

    df = df.copy()

    # Kredi veriliş tarihi
    issue_date = pd.to_datetime(
        df["issue_d"],
        format="%b-%Y",
        errors="coerce"
    )

    # Kredi geçmişinin başlangıç tarihi
    earliest_date = pd.to_datetime(
        df["earliest_cr_line"],
        format="%b-%Y",
        errors="coerce"
    )

    # Kredi veriliş yıl ve ayı
    df["issue_year"] = issue_date.dt.year
    df["issue_month"] = issue_date.dt.month

    # Kredi geçmişi süresi (ay)
    df["credit_history_months"] = (
        (issue_date.dt.year - earliest_date.dt.year) * 12
        + issue_date.dt.month
        - earliest_date.dt.month
    )

    # Ham tarih sütunlarını kaldır
    df = df.drop(
        columns=["issue_d", "issue_date", "earliest_cr_line"],
        errors="ignore"
    )

    return df
