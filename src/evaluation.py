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
DEFAULT_THRESHOLDS = np.round(np.arange(0.01, 1.00, 0.01), 2)


def evaluate_model(name, y_true, y_proba, threshold=0.5):
    """Olasılık çıktısından tüm metrikleri tek satır dict olarak döndürür."""
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "model": name,
        "threshold": float(threshold),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "pr_auc": average_precision_score(y_true, y_proba),
    }


def threshold_scan(y_true, y_proba, thresholds=None, cost_fn=None, cost_fp=None):
    """
    Farklı eşikler için metrikleri hesaplar (ortak ızgara: 0.01 adım, 0.01-0.99).
    cost_fn ve cost_fp verilirse fp, fn, total_cost ve mean_cost de eklenir.
    """
    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS

    y_true_arr = np.asarray(y_true, dtype=int)
    y_proba_arr = np.asarray(y_proba, dtype=float)
    n = len(y_true_arr)
    roc_auc = roc_auc_score(y_true_arr, y_proba_arr)
    pr_auc = average_precision_score(y_true_arr, y_proba_arr)
    pos_total = int(y_true_arr.sum())
    neg_total = n - pos_total

    rows = []
    for t in thresholds:
        t_val = float(round(t, 4))
        y_pred = (y_proba_arr >= t_val).astype(int)
        tp = int(np.sum((y_pred == 1) & (y_true_arr == 1)))
        fp = int(np.sum((y_pred == 1) & (y_true_arr == 0)))
        fn = pos_total - tp
        tn = neg_total - fp

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / pos_total if pos_total > 0 else 0.0
        tnr = tn / neg_total if neg_total > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        accuracy = (tp + tn) / n
        balanced_acc = 0.5 * (recall + tnr)

        row = {
            "model": "",
            "threshold": t_val,
            "accuracy": accuracy,
            "balanced_acc": balanced_acc,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
        }
        if cost_fn is not None and cost_fp is not None:
            total_cost = float(cost_fn * fn + cost_fp * fp)
            row["fp"] = fp
            row["fn"] = fn
            row["total_cost"] = total_cost
            row["mean_cost"] = total_cost / n
        rows.append(row)
    return rows


def select_oof_thresholds(
    y_true,
    y_proba,
    thresholds=None,
    cost_fn=5,
    cost_fp=1,
    sensitivity_ratios=((3, 1), (5, 1), (10, 1)),
):
    """
    Aynı OOF tahminleri ve ortak 0.01 ızgara üzerinde hem F1-optimal eşiği hem de
    maliyet tabanlı eşiği (cost_fn, cost_fp) ve duyarlılık oranlarını seçer.
    Döndürülen sözlük doğrudan thresholds.json şemasında kullanılabilir.
    """
    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS

    scan_df = pd.DataFrame(
        threshold_scan(y_true, y_proba, thresholds=thresholds, cost_fn=cost_fn, cost_fp=cost_fp)
    )
    best_f1_row = scan_df.sort_values(["f1", "threshold"], ascending=[False, True]).iloc[0]
    best_cost_row = scan_df.sort_values(["total_cost", "threshold"], ascending=[True, True]).iloc[0]

    sensitivity = {}
    for c_fn, c_fp in sensitivity_ratios:
        total_costs = c_fn * scan_df["fn"].to_numpy() + c_fp * scan_df["fp"].to_numpy()
        best_i = int(np.argmin(total_costs))
        sr = scan_df.iloc[best_i]
        ratio_key = f"{c_fn}:{c_fp}"
        sensitivity[ratio_key] = {
            "cost_fn": int(c_fn),
            "cost_fp": int(c_fp),
            "threshold": float(sr["threshold"]),
            "total_cost_oof": float(total_costs[best_i]),
            "mean_cost_oof": float(total_costs[best_i] / len(y_true)),
            "f1_oof": float(sr["f1"]),
            "recall_oof": float(sr["recall"]),
        }

    return {
        "f1_threshold": float(best_f1_row["threshold"]),
        "f1_oof": float(best_f1_row["f1"]),
        "recall_at_f1_oof": float(best_f1_row["recall"]),
        "cost_threshold": float(best_cost_row["threshold"]),
        "cost_fn": int(cost_fn),
        "cost_fp": int(cost_fp),
        "total_cost_oof": float(best_cost_row["total_cost"]),
        "mean_cost_oof": float(best_cost_row["mean_cost"]),
        "f1_at_cost_oof": float(best_cost_row["f1"]),
        "recall_at_cost_oof": float(best_cost_row["recall"]),
        "sensitivity": sensitivity,
    }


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


def create_oof_predictions(model_or_factory, X, y, cv, threshold=0.5, show_progress=True, return_train_score=True):
    """
    5-Fold OOF tahminleri, fold bazlı ortak 4 ölçütü (PR-AUC, ROC-AUC, F1, recall),
    eğitim PR-AUC / overfit farkını (train_pr_auc - cv_pr_auc) ve eğitim süresini hesaplar.
    model_or_factory: çağrılabilir factory() veya her fold'da klonlanan bir estimator/Pipeline.
    """
    from sklearn.base import clone

    oof_proba = np.zeros(len(y), dtype=float)
    fold_metrics = []
    fold_times = []
    train_pr_aucs = []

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
        if return_train_score:
            train_proba = estimator.predict_proba(X_fold_train)[:, 1]
            tr_pr = float(average_precision_score(y_fold_train, train_proba))
            train_pr_aucs.append(tr_pr)
            fm["train_pr_auc"] = tr_pr
        fold_metrics.append(fm)

        if show_progress:
            extra = f" | Train PR-AUC: {fm['train_pr_auc']:.4f}" if return_train_score else ""
            print(
                f"  Fold {fold}/{cv.get_n_splits()} | "
                f"PR-AUC: {fm['pr_auc']:.4f} | ROC-AUC: {fm['roc_auc']:.4f} | "
                f"F1: {fm['f1']:.4f} | Recall: {fm['recall']:.4f}{extra} | "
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

    if return_train_score and train_pr_aucs:
        summary["train_pr_auc_mean"] = float(np.mean(train_pr_aucs))
        summary["train_pr_auc_std"] = float(np.std(train_pr_aucs, ddof=1))
        summary["overfit_gap"] = float(summary["train_pr_auc_mean"] - summary["pr_auc_mean"])

    return summary


def format_mean_std(mean, std, decimals=4):
    """Ortalama ± standart sapma biçimlendirir."""
    return f"{mean:.{decimals}f} ± {std:.{decimals}f}"


def build_cv_comparison_table(cv_summaries, n_features, threshold=0.5):
    """
    ÇD karşılaştırma tablosu: ortak 4 ölçüt (PR-AUC, ROC-AUC, F1, recall),
    F1/recall hesaplanan eşik, öznitelik sayısı ve eğitim süresi.
    cv_summaries: {model_name: run_oof/create_oof_predictions çıktısı}
    threshold: tek float (ör. 0.50) veya {model_name: float} sözlüğü.
    """
    rows = []
    for name, s in cv_summaries.items():
        thr = threshold[name] if isinstance(threshold, dict) else threshold
        rows.append({
            "model": name,
            "n_features": n_features,
            "cv_threshold": round(float(thr), 2),
            "cv_pr_auc": format_mean_std(s["pr_auc_mean"], s["pr_auc_std"]),
            "cv_roc_auc": format_mean_std(s["roc_auc_mean"], s["roc_auc_std"]),
            "cv_f1": format_mean_std(s["f1_mean"], s["f1_std"]),
            "cv_recall": format_mean_std(s["recall_mean"], s["recall_std"]),
            "cv_fit_time_s": round(s["total_fit_time_s"], 1),
            "_sort_pr_auc": s["pr_auc_mean"],
        })
    df = pd.DataFrame(rows).sort_values("_sort_pr_auc", ascending=False).drop(columns=["_sort_pr_auc"])
    return df.reset_index(drop=True)