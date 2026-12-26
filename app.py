import os
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
from alert_system import get_system_summary
from main import MODEL_ARTIFACT_PATH, run_online_inference
import projet_config as config

st.set_page_config(
    page_title="ZD-IDS | Supervision IDS/IPS Intelligent",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ ZD-IDS : Système IDS/IPS Intelligent par Fusion Adaptative")
st.markdown(
    "**Architecture hybride Random Forest + XGBoost | Détection des intrusions"
    " et comportements Zero-Day**"
)

# Chargement des métadonnées du modèle
if os.path.exists(MODEL_ARTIFACT_PATH):
  artifacts = joblib.load(MODEL_ARTIFACT_PATH)
  tau_val = artifacts["tau"]
  nb_features = len(artifacts["features"])
else:
  st.error(
      "Le fichier 'zd_ids_final_models.joblib' est introuvable dans le dossier"
      " models/."
  )
  st.stop()

# Barre latérale : Paramètres et source de données
st.sidebar.header("⚙️ Configuration du Système")
st.sidebar.info(
    f"**Modèles actifs :** Random Forest + XGBoost\n\n"
    f"**Variables sélectionnées :** {nb_features} caractéristiques\n\n"
    f"**Seuil d'arbitrage optimal (τ) :** {tau_val}"
)

mode = st.sidebar.radio(
    "Source des flux réseau à analyser :",
    [
        "Simulation sur échantillon CICIDS2017",
        "Importer un fichier CSV de flux réseau",
    ],
)

df_input = None
if mode == "Simulation sur échantillon CICIDS2017":
  n_samples = st.sidebar.slider(
      "Nombre de flux réseau à simuler :", 500, 20000, 5000, step=500
  )
  if st.sidebar.button("🚀 Lancer l'analyse du trafic"):
    with st.spinner("Capture et analyse des flux réseau en cours..."):
      # Lecture d'un échantillon varié contenant trafic bénin et attaques
      df_full = pd.read_csv(config.PROCESSED_DATA_PATH, nrows=300000)
      df_input = df_full.sample(
          n=min(n_samples, len(df_full)), random_state=config.RANDOM_STATE
      )
else:
  uploaded_file = st.sidebar.file_uploader(
      "Charger un fichier CSV (format CICFlowMeter)", type=["csv"]
  )
  if uploaded_file is not None:
    df_input = pd.read_csv(uploaded_file)

# Affichage des résultats d'analyse
if df_input is not None:
  events_df, used_tau = run_online_inference(df_input)
  kpis = get_system_summary(events_df)

  # 1. Indicateurs clés (KPI)
  st.subheader("📊 Supervision en Temps Réel")
  col1, col2, col3, col4, col5 = st.columns(5)
  col1.metric("Flux analysés", f"{kpis['total_flux']:,}")
  col2.metric(
      "🟢 PASSAGE (Normal)",
      f"{kpis['passages']:,}",
      f"{kpis['passages']/kpis['total_flux']*100:.1f}%",
  )
  col3.metric(
      "🟠 ALERTE (Suspect IDS)",
      f"{kpis['alertes']:,}",
      "Zone tampon",
      delta_color="off",
  )
  col4.metric(
      "🔴 BLOCAGE (IPS)",
      f"{kpis['blocages']:,}",
      f"{kpis['blocages']/kpis['total_flux']*100:.1f}%",
      delta_color="inverse",
  )
  col5.metric("⚖️ Désaccords arbitrés", f"{kpis['desaccords']:,}")

  st.divider()

  # 2. Graphiques de répartition
  c1, c2 = st.columns(2)
  with c1:
    st.subheader("Répartition des décisions de la couche de fusion")
    fig_pie = px.pie(
        events_df,
        names="Action",
        color="Action",
        color_discrete_map={
            "PASSAGE": "#2ca02c",
            "ALERTE": "#ff7f0e",
            "BLOCAGE": "#d62728",
        },
        hole=0.4,
    )
    st.plotly_chart(fig_pie, use_container_width=True)

  with c2:
    st.subheader("Distribution des probabilités moyennes de malveillance")
    fig_hist = px.histogram(
        events_df,
        x="P_moy",
        color="Action",
        nbins=40,
        color_discrete_map={
            "PASSAGE": "#2ca02c",
            "ALERTE": "#ff7f0e",
            "BLOCAGE": "#d62728",
        },
    )
    fig_hist.add_vline(
        x=used_tau,
        line_dash="dash",
        line_color="black",
        annotation_text=f"Seuil τ = {used_tau}",
    )
    st.plotly_chart(fig_hist, use_container_width=True)

  # 3. Journal des alertes et blocages
  st.subheader(
      "🚨 Journal des Incidents Détectés (Alertes IDS & Blocages IPS)"
  )
  incidents = events_df[events_df["Action"].isin(["ALERTE", "BLOCAGE"])].head(
      100
  )
  st.dataframe(incidents, use_container_width=True)
else:
  st.info(
      "👈 Utilisez le menu latéral pour lancer une simulation ou importer un"
      " fichier de trafic réseau."
  )
