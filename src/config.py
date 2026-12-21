from pathlib import Path
from sklearn.model_selection import StratifiedKFold

# Projenin ana dizini
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Veri klasörleri
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

# Orijinal veri seti
RAW_DATA_PATH = RAW_DIR / "accepted_2007_to_2018Q4.csv.gz"

# Sonuç klasörleri
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
MODELS_DIR = RESULTS_DIR / "models"

# Rapor klasörü
REPORTS_DIR = PROJECT_ROOT / "reports"

# Notebook klasörü
NOTEBOOK_DIR = (
    PROJECT_ROOT
    / "notebooks"
    / "Zeynep_Ekinci_23040301108_LendingClub_FET445"
)

# Genel ayarlar
RANDOM_STATE = 42
CHUNK_SIZE = 100_000

# Hedef değişken
TARGET_COLUMN = "loan_status"

# Temizleme ayarları
START_YEAR = 2013
END_YEAR = 2015

# Hedef sınıf eşleştirmesi
TARGET_MAPPING = {
    "Fully Paid": 0,
    "Does not meet the credit policy. Status:Fully Paid": 0,
    "Charged Off": 1,
    "Does not meet the credit policy. Status:Charged Off": 1,
    "Default": 1
}

# Temizlenmiş ve örneklenmiş veri dosyaları
PROCESSED_DATA_PATH = PROCESSED_DIR / "lending_club_cleaned.csv.gz"
SAMPLED_DATA_PATH = PROCESSED_DIR / "lending_club_sampled.csv.gz"

# Ana bölme (%80/10/10 katmanlı rastgele bölme - 300.000 örneklem)
SAMPLE_SIZE = 300_000
KNN_SAMPLE_SIZE = 50_000
SPLIT_IDX_PATH = DATA_DIR / "split_idx.npz"

# Zamansal duyarlılık analizi bölmesi (2013-Eylül 2014 train -> 2015 test)
TEMPORAL_SPLIT_IDX_PATH = DATA_DIR / "split_idx_temporal.npz"

# Eski zamansal bölme ayarları (src/split_legacy.py geriye dönük uyumluluğu için korunuyor)
VAL_START = "2014-10-01"
TEST_START = "2015-01-01"
TRAIN_SAMPLE_SIZE = 150_000

# Maliyet duyarlı eşik analizi katsayıları (senaryo varsayımı; tüm ekip aynı oranları kullanır)
COST_FN = 5
COST_FP = 1
COST_SENSITIVITY_RATIOS = ((3, 1), (5, 1), (10, 1))  # (COST_FN, COST_FP) duyarlılık analizi
THRESHOLD_STEP = 0.01
THRESHOLDS_PATH = RESULTS_DIR / "thresholds.json"

# Ortak birincil ve ikincil değerlendirme ölçütleri (pozitif sınıf = Charged Off / 1)
CORE_METRICS = ("pr_auc", "roc_auc", "f1", "recall")

# Çapraz doğrulama
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)