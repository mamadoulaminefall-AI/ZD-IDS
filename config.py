import os

# Chemin des données 

RAW_DATA_DIR = "raw_data"    # dossier contenant les fichiers CSV bruts
DATA_DIR = "data"             # Le dossier pour le résultat final
MODEL_DIR = "models"          # Le dossier pour les modèles entraînés

# --- CHEMINS DES FICHIERS ---
# Fichier final unique après fusion et nettoyage (Étapes 3 & 4)
PROCESSED_DATA_PATH = os.path.join(DATA_DIR, "cicids17_combined_processed.csv")

# --- PARAMÈTRES DU PREPROCESSING ---
TEST_SIZE = 0.2
RANDOM_STATE = 42

# --- SEUILS DE LA RÈGLE DE FUSION ADAPTATIVE (Option B) ---
FUSION_THRESHOLD = 0.75
