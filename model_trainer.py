import joblib
import numpy as np
import pandas as pd
import projet_config as config
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from xgboost import XGBClassifier




def get_base_models(random_state=config.RANDOM_STATE):
    """Instancie uniquement les deux modèles du projet : Random Forest et XGBoost."""
    rf_model = RandomForestClassifier(
        n_estimators=100, random_state=random_state, n_jobs=-1
    )
    xgb_model = XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        tree_method="hist",
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=-1,
    )
    return rf_model, xgb_model


def compute_oof_probabilities(
    rf_model, xgb_model, X_train, y_train_bin, y_train_multi
):
    """
    Calcule les prédictions probabilistes hors-pli (Out-of-Fold) par validation croisée
    stratifiée (k plis sur les 15 classes) pour régler τ sans fuite de données.
    """
    skf = StratifiedKFold(
        n_splits=config.N_SPLITS_CV, shuffle=True, random_state=config.RANDOM_STATE
    )
    oof_rf = np.zeros(len(X_train))
    oof_xgb = np.zeros(len(X_train))

    for train_idx, val_idx in skf.split(X_train, y_train_multi):
        X_tr, y_tr = X_train.iloc[train_idx], y_train_bin[train_idx]
        X_va = X_train.iloc[val_idx]

        rf_clone = RandomForestClassifier(**rf_model.get_params())
        xgb_clone = XGBClassifier(**xgb_model.get_params())

        rf_clone.fit(X_tr, y_tr)
        xgb_clone.fit(X_tr, y_tr)

        oof_rf[val_idx] = rf_clone.predict_proba(X_va)[:, 1]
        oof_xgb[val_idx] = xgb_clone.predict_proba(X_va)[:, 1]

    return oof_rf, oof_xgb


def evaluate_binary_predictions(
    model_name, y_true_bin, y_pred_bin, y_proba, desaccord_rate=0.0
):
    """Calcule les métriques d'évaluation sur le jeu de test."""
    fp = np.sum((y_pred_bin == 1) & (y_true_bin == 0))
    tn = np.sum((y_pred_bin == 0) & (y_true_bin == 0))
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "Configuration": model_name,
        "FPR (%)": round(fpr * 100, 4),
        "Recall (%)": round(recall_score(y_true_bin, y_pred_bin) * 100, 4),
        "Precision (%)": round(precision_score(y_true_bin, y_pred_bin) * 100, 4),
        "F1-score (%)": round(f1_score(y_true_bin, y_pred_bin) * 100, 4),
        "AUC-ROC": round(roc_auc_score(y_true_bin, y_proba), 6),
        "Part_desaccords (%)": round(desaccord_rate * 100, 4),
    }
