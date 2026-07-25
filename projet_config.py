import os

# ============================================================
# RACINE DU PROJET
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)


# ============================================================
# RÉPERTOIRES DU PROJET
# ============================================================

RAW_DATA_DIR = os.path.join(
    BASE_DIR,
    "raw_data"
)

DATA_DIR = os.path.join(
    BASE_DIR,
    "data"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

RESULTS_DIR = os.path.join(
    BASE_DIR,
    "resultats"
)

FIGURES_DIR = os.path.join(
    RESULTS_DIR,
    "figures"
)

METRICS_DIR = os.path.join(
    RESULTS_DIR,
    "metrics"
)

REPORTS_DIR = os.path.join(
    RESULTS_DIR,
    "reports"
)



# ============================================================
# DONNÉES TRAITÉES
# ============================================================

PROCESSED_DATA_PATH = os.path.join(
    DATA_DIR,
    "cicids17_clean.csv"
)


# ============================================================
# PARAMÈTRES DU MODÈLE
# ============================================================

TEST_SIZE = 0.2

RANDOM_STATE = 42


# ============================================================
# SEUIL DE FUSION
# ============================================================

# --- SEUILS DE LA RÈGLE DE FUSION ADAPTATIVE ---
FUSION_THRESHOLD = 0.75
