import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score,
                             confusion_matrix, ConfusionMatrixDisplay,
                             RocCurveDisplay, PrecisionRecallDisplay)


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