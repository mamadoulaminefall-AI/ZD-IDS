from datetime import datetime
import os
import pandas as pd
import projet_config as config

ALERT_LOG_PATH = os.path.join(config.REPORTS_DIR, "ids_ips_alerts_log.csv")


def generate_security_events(df_results, source_ip="192.168.1.50", dest_ip="10.0.0.10"):
  """
    Transforme les décisions de la couche de fusion (PASSAGE, ALERTE, BLOCAGE)
    en événements de sécurité structurés (logs IDS/IPS) et les enregistre.
    """
  os.makedirs(config.REPORTS_DIR, exist_ok=True)
  now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

  events = df_results.copy()
  events.insert(0, "Horodatage", now)
  events.insert(1, "IP_Source", source_ip)
  events.insert(2, "IP_Destination", dest_ip)

  # Attribution du niveau de sévérité opérationnelle
  severity_map = {
      "PASSAGE": "INFO (Autorisé)",
      "ALERTE": "WARNING (IDS - Flux Suspect)",
      "BLOCAGE": "CRITICAL (IPS - Attaque Bloquée)",
  }
  events["Severite"] = events["Action"].map(severity_map)

  # Journalisation des événements critiques et suspects (Alerte ou Blocage)
  incidents = events[events["Action"].isin(["ALERTE", "BLOCAGE"])]
  if not incidents.empty:
    header_needed = not os.path.exists(ALERT_LOG_PATH)
    incidents.to_csv(
        ALERT_LOG_PATH, mode="a", header=header_needed, index=False
    )

  return events


def get_system_summary(events_df):
  """Calcule les indicateurs clés (KPI) pour le tableau de bord de supervision."""
  total = len(events_df)
  blocages = (events_df["Action"] == "BLOCAGE").sum()
  alertes = (events_df["Action"] == "ALERTE").sum()
  passages = (events_df["Action"] == "PASSAGE").sum()
  desaccords = events_df["Desaccord"].sum()

  return {
      "total_flux": int(total),
      "blocages": int(blocages),
      "alertes": int(alertes),
      "passages": int(passages),
      "desaccords": int(desaccords),
  }
