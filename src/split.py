import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    SPLIT_IDX_PATH, RANDOM_STATE, TRAIN_SAMPLE_SIZE, KNN_SAMPLE_SIZE,
    VAL_START, TEST_START
)


def create_split_indices(df):
    """df: transform_features'dan ÖNCE, issue_d ve target sütunlu temiz veri."""
    issue_date = pd.to_datetime(df["issue_d"], format="%b-%Y")
    target = df["target"].to_numpy()

    train_pos = np.flatnonzero(issue_date < VAL_START)
    val_pos = np.flatnonzero((issue_date >= VAL_START) & (issue_date < TEST_START))
    test_pos = np.flatnonzero(issue_date >= TEST_START)

    train_idx, _ = train_test_split(
        train_pos, train_size=TRAIN_SAMPLE_SIZE,
        stratify=target[train_pos], random_state=RANDOM_STATE,
    )
    train_idx = np.sort(train_idx)

    knn_idx, _ = train_test_split(
        train_idx, train_size=KNN_SAMPLE_SIZE,
        stratify=target[train_idx], random_state=RANDOM_STATE,
    )

    SPLIT_IDX_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        SPLIT_IDX_PATH,
        train_idx=train_idx,
        val_idx=val_pos,
        test_idx=test_pos,
        knn_idx=np.sort(knn_idx),
        seed=RANDOM_STATE,
        n_rows=len(df),
    )
    print("Kaydedildi:", SPLIT_IDX_PATH)
    print("Train/Val/Test/kNN:", len(train_idx), len(val_pos), len(test_pos), len(knn_idx))