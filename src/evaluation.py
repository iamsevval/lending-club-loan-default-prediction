import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score,
                             confusion_matrix, ConfusionMatrixDisplay,
                             RocCurveDisplay, PrecisionRecallDisplay)

CORE_METRICS = ("pr_auc", "roc_auc", "f1", "recall")


def evaluate_model(name, y_true, y_proba, threshold=0.5):
    """Olasılık çıktısından tüm metrikleri tek satır dict olarak döndürür."""
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "model": name,
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "pr_auc": average_precision_score(y_true, y_proba),
    }


def threshold_scan(y_true, y_proba, thresholds=None):
    """Farklı eşikler için metrikleri hesaplar (OOF ve validation'da ayrı ayrı çağır)."""
    if thresholds is None:
        thresholds = np.arange(0.05, 0.96, 0.05)
    return [evaluate_model("", y_true, y_proba, t) for t in thresholds]


def plot_confusion(y_true, y_proba, threshold=0.5, title=""):
    y_pred = (y_proba >= threshold).astype(int)
    ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred)).plot(cmap="Blues")
    plt.title(title)
    plt.show()


def plot_roc_pr(results, y_true):
    """results: {model_adı: y_proba}. Tüm modelleri aynı grafikte çizer."""
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for name, proba in results.items():
        RocCurveDisplay.from_predictions(y_true, proba, name=name, ax=ax[0])
        PrecisionRecallDisplay.from_predictions(y_true, proba, name=name, ax=ax[1])
    ax[0].set_title("ROC")
    ax[1].set_title("Precision-Recall")
    plt.show()

def evaluate_core_metrics(name, y_true, y_proba, threshold=0.5):
    """Ortak 4 ölçütü döndürür (pozitif sınıf = Charged Off / 1): PR-AUC, ROC-AUC, F1, recall."""
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "model": name,
        "pr_auc": average_precision_score(y_true, y_proba),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
    }


def create_oof_predictions(model_or_factory, X, y, cv, threshold=0.5, show_progress=True):
    """
    5-Fold OOF tahminleri, fold bazlı ortak 4 ölçütü (PR-AUC, ROC-AUC, F1, recall)
    ve eğitim süresini hesaplar.
    model_or_factory: çağrılabilir factory() veya her fold'da klonlanan bir estimator/Pipeline.
    """
    from sklearn.base import clone

    oof_proba = np.zeros(len(y), dtype=float)
    fold_metrics = []
    fold_times = []

    for fold, (train_idx, valid_idx) in enumerate(cv.split(X, y), start=1):
        X_fold_train = X.iloc[train_idx]
        X_fold_valid = X.iloc[valid_idx]
        y_fold_train = y.iloc[train_idx]
        y_fold_valid = y.iloc[valid_idx]

        estimator = model_or_factory() if callable(model_or_factory) else clone(model_or_factory)

        t0 = time.perf_counter()
        estimator.fit(X_fold_train, y_fold_train)
        fit_time = time.perf_counter() - t0
        fold_times.append(fit_time)

        valid_proba = estimator.predict_proba(X_fold_valid)[:, 1]
        oof_proba[valid_idx] = valid_proba

        fm = evaluate_core_metrics(f"fold_{fold}", y_fold_valid, valid_proba, threshold=threshold)
        fold_metrics.append(fm)

        if show_progress:
            print(
                f"  Fold {fold}/{cv.get_n_splits()} | "
                f"PR-AUC: {fm['pr_auc']:.4f} | ROC-AUC: {fm['roc_auc']:.4f} | "
                f"F1: {fm['f1']:.4f} | Recall: {fm['recall']:.4f} | "
                f"Süre: {fit_time:.1f} sn"
            )

    fold_df = pd.DataFrame(fold_metrics)
    summary = {
        "oof_proba": oof_proba,
        "fold_df": fold_df,
        "fold_times_s": fold_times,
        "total_fit_time_s": float(np.sum(fold_times)),
        "mean_fit_time_s": float(np.mean(fold_times)),
    }
    for metric in CORE_METRICS:
        summary[f"{metric}_mean"] = float(fold_df[metric].mean())
        summary[f"{metric}_std"] = float(fold_df[metric].std(ddof=1))

    return summary


def format_mean_std(mean, std, decimals=4):
    """Ortalama ± standart sapma biçimlendirir."""
    return f"{mean:.{decimals}f} ± {std:.{decimals}f}"


def build_cv_comparison_table(cv_summaries, n_features):
    """
    ÇD karşılaştırma tablosu: yalnızca ortak 4 ölçüt (PR-AUC, ROC-AUC, F1, recall),
    öznitelik sayısı ve eğitim süresi.
    cv_summaries: {model_name: run_oof/create_oof_predictions çıktısı}
    """
    rows = []
    for name, s in cv_summaries.items():
        rows.append({
            "model": name,
            "n_features": n_features,
            "cv_pr_auc": format_mean_std(s["pr_auc_mean"], s["pr_auc_std"]),
            "cv_roc_auc": format_mean_std(s["roc_auc_mean"], s["roc_auc_std"]),
            "cv_f1": format_mean_std(s["f1_mean"], s["f1_std"]),
            "cv_recall": format_mean_std(s["recall_mean"], s["recall_std"]),
            "cv_fit_time_s": round(s["total_fit_time_s"], 1),
            "_sort_pr_auc": s["pr_auc_mean"],
        })
    df = pd.DataFrame(rows).sort_values("_sort_pr_auc", ascending=False).drop(columns=["_sort_pr_auc"])
    return df.reset_index(drop=True)