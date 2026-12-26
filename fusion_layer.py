import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


def find_optimal_tau(y_true_bin, p_rf, p_xgb, tau_grid):
  """
    Règle le seuil τ sur les prédictions hors-pli (Out-of-Fold)
    en maximisant le F1-score tout en maîtrisant les faux positifs.
    """
  best_tau = 0.75
  best_f1 = -1.0
  results = []

  vote_rf = (p_rf >= 0.5).astype(int)
  vote_xgb = (p_xgb >= 0.5).astype(int)
  p_mean = (p_rf + p_xgb) / 2.0
  accord_mask = (vote_rf == vote_xgb)

  for tau in tau_grid:
    # Décision binaire : Accord Attaque OU (Désaccord et P_moy >= tau)
    y_pred = np.zeros(len(y_true_bin), dtype=int)
    y_pred[accord_mask & (vote_rf == 1)] = 1
    y_pred[(~accord_mask) & (p_mean >= tau)] = 1

    f1 = f1_score(y_true_bin, y_pred, zero_division=0)
    rec = recall_score(y_true_bin, y_pred, zero_division=0)
    prec = precision_score(y_true_bin, y_pred, zero_division=0)
    fp = np.sum((y_pred == 1) & (y_true_bin == 0))
    tn = np.sum((y_pred == 0) & (y_true_bin == 0))
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    results.append({
        "tau": tau,
        "F1": f1,
        "Recall": rec,
        "Precision": prec,
        "FPR": fpr,
    })

    if f1 > best_f1:
      best_f1 = f1
      best_tau = tau

  return best_tau, pd.DataFrame(results)


def apply_fusion_policy(p_rf, p_xgb, tau):
  """
    Applique la politique de réponse (Option A) :
    - Accord Attaque (y_RF == 1 et y_XGB == 1) -> BLOCAGE (2)
    - Désaccord avec P_moy >= tau              -> ALERTE  (1)
    - Sinon (Accord Normal ou P_moy < tau)     -> PASSAGE (0)
    """
  vote_rf = (p_rf >= 0.5).astype(int)
  vote_xgb = (p_xgb >= 0.5).astype(int)
  p_mean = (p_rf + p_xgb) / 2.0

  accord_mask = (vote_rf == vote_xgb)
  desaccord_mask = ~accord_mask

  actions = np.zeros(len(p_mean), dtype=int)
  actions[accord_mask & (vote_rf == 1)] = 2  # BLOCAGE
  actions[desaccord_mask & (p_mean >= tau)] = 1  # ALERTE
  # actions == 0 -> PASSAGE

  # Prédiction binaire pour l'évaluation (Blocage ou Alerte = 1, Passage = 0)
  y_pred_bin = (actions >= 1).astype(int)

  return pd.DataFrame({
      "P_RF": p_rf,
      "P_XGB": p_xgb,
      "P_moy": p_mean,
      "Desaccord": desaccord_mask.astype(int),
      "Action_Code": actions,
      "Action": pd.Series(actions).map({0: "PASSAGE", 1: "ALERTE", 2: "BLOCAGE"}),
      "y_pred_bin": y_pred_bin,
  })
