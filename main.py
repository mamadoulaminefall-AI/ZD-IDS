import os
import joblib
import pandas as pd
from alert_system import generate_security_events, get_system_summary
from fusion_layer import apply_fusion_policy
import projet_config as config

MODEL_ARTIFACT_PATH = os.path.join(
    config.MODEL_DIR, "zd_ids_final_models.joblib"
)


def run_online_inference(df_flows):
  """
    Exécute la Phase B (Inférence en ligne) :
    1. Charge les modèles entraînés et la liste figée des 56 variables
    2. Harmonise les colonnes et filtre les 56 variables
    3. Calcule P_RF et P_XGB et applique la couche de fusion (seuil τ)
    4. Génère les événements de sécurité (Blocage / Alerte / Passage)
    """
  if not os.path.exists(MODEL_ARTIFACT_PATH):
    raise FileNotFoundError(
        f"Modèle introuvable : {MODEL_ARTIFACT_PATH}. Exécutez d'abord"
        " 2_entrainement_et_resultats.ipynb."
    )

  artifacts = joblib.load(MODEL_ARTIFACT_PATH)
  rf_model = artifacts["rf"]
  xgb_model = artifacts["xgb"]
  tau = artifacts["tau"]
  selected_features = artifacts["features"]

  # Harmonisation des noms de colonnes (identique à la Phase A)
  df_proc = df_flows.copy()
  df_proc.columns = (
      df_proc.columns.str.strip()
      .str.replace(" ", "_", regex=False)
      .str.replace("/", "_per_", regex=False)
      .str.replace(r"[^A-Za-z0-9_]", "", regex=True)
  )

  # Filtrage strict sur les 56 caractéristiques retenues
  X_live = df_proc[selected_features]

  # Inférence parallèle
  p_rf = rf_model.predict_proba(X_live)[:, 1]
  p_xgb = xgb_model.predict_proba(X_live)[:, 1]

  # Décision de la couche de fusion adaptative
  df_decisions = apply_fusion_policy(p_rf, p_xgb, tau)

  # Génération des alertes et logs IDS/IPS
  events_df = generate_security_events(df_decisions)
  if "Label" in df_proc.columns:
    events_df["Label_Reel"] = df_proc["Label"].values

  return events_df, tau


if __name__ == "__main__":
  print("=== ZD-IDS : Test d'inférence en ligne (Phase B) ===")
  sample_df = pd.read_csv(config.PROCESSED_DATA_PATH, nrows=1000)
  events, used_tau = run_online_inference(sample_df)
  kpis = get_system_summary(events)
  print(f"Seuil de fusion appliqué (τ) : {used_tau}")
  print(f"Résumé de l'analyse : {kpis}")
