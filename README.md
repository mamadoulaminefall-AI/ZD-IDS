# ZD-IDS : Framework Hybride de Détection d'Intrusions

Ce dépôt contient le code source du framework **ZD-IDS**, un système de détection d'intrusions réseau basé sur la fusion adaptative des modèles **Random Forest** et **XGBoost**. Ce projet a été développé dans le cadre d'un travail de recherche académique en utilisant le jeu de données de référence **CICIDS2017**.

## 📁 Structure du Projet
* `main.py` : Point d'entrée pour l'entraînement hors-ligne et l'inférence.
* `config.py` : Configuration des hyperparamètres et du seuil adaptatif $\alpha$.
* `data_processor.py` : Module de nettoyage (NaN, Inf, doublons) et Feature Engineering.
* `model_trainer.py` : Entraînement parallèle et optimisation par GridSearch.
* `fusion_layer.py` : Cœur algorithmique gérant la couche de fusion et l'arbitrage des conflits.
* `app.py` : Interface utilisateur et tableau de bord de supervision visuelle (Streamlit).

```
ZD-IDS/
│
├── main.py              # Point d'entrée unique du framework
├── config.py            # Paramètres (seuils de fusion, chemins CICIDS17)
├── data_processor.py    # Étapes 3 & 4 : Nettoyage (NaN, Inf) et normalisation
├── model_trainer.py     # Étape 5 : Entraînement parallèle et GridSearch
├── fusion_layer.py      # Étape 6 : Règle de fusion adaptative  
├── alert_system.py      # Étapes 8 & 9 : Génération des alertes et logique du Dashboard
└── app.py               # Interface utilisateur (Dashboard Streamlit)
│
└── notebooks_demonstration/   
│   ├── 1_exploration_et_processing.ipynb  # Visualisation des NaN, Inf, distribution
│   └── 2_entrainement_et_resultats.ipynb  # Courbes ROC, Matrices de confusion, GridSearch
│
├── models/
│   ├── random_forest/
│   └── xgboost/
│
├── resultats/
│   ├── figures/
│   ├── metrics/
│   └── reports/
│
├── README.md
├── requirements.txt
└── .gitignore
```

## 🚀 Installation et Utilisation

### 1. Cloner le projet
```bash
git clone https://github.com/mamadoulaminefall-AI/ZD-IDS.git
cd ZD-IDS
```

### 2. Installer les dépendances
```bash
pip install -r requirements.txt
```

### 3. Exécuter l'Interface de Supervision
```bash
streamlit run app.py
```
