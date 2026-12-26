import os 
import glob
import pandas as pd
import numpy as np
import projet_config as config

# ============================================================
# 1. CHARGEMENT ET FUSION DES DONNÉES BRUTES
# ============================================================

def load_and_merge_raw_data(raw_data_dir=config.RAW_DATA_DIR):
    """
    Charge et fusionne tous les fichiers CSV bruts dans un seul DataFrame.
    
    Args:
        raw_data_dir (str): Le chemin vers le dossier contenant les fichiers CSV bruts.
        
    Returns:
        pd.DataFrame: Un DataFrame contenant toutes les données fusionnées.
    """
    csv_files = glob.glob(os.path.join(raw_data_dir, "*.csv"))
    
    if not csv_files:
        raise FileNotFoundError(
            f"Aucun fichier CSV trouvé dans le répertoire {raw_data_dir}"
        )
    print(f"Fichiers CSV trouvés: {len(csv_files)}")
    
    df_list = []
    
    for file in csv_files:
        print(f"Chargement du fichier: {os.path.basename(file)}")

        df = pd.read_csv(file)
        df.columns = df.columns.str.strip()  # Supprimer les espaces dans les noms de colonnes
        df_list.append(df)
    
    # fusionner tous les DataFrames en un seul
    combined_df = pd.concat(df_list, ignore_index=True)
    
    print ( f"Données fusionnées. Dimensions finales:"
        f"{combined_df.shape[0]} lignes, {combined_df.shape[1]} colonnes."
    )

    return combined_df

# ============================================================
# 2. NETTOYAGE ET PRÉTRAITEMENT
# ============================================================

def clean_and_process_data(df): 
    """
    Nettoie les données brutes avant préparation et modélisation.
    
    Cette fonction :
    - copie le DataFrame original ;
    - nettoie les noms de colonnes ;
    - remplace les valeurs infinies ;
    - vérifie la présence de la variable cible ;
    - supprime les colonnes d'identification inutiles ;
    - convertit les variables en valeurs numériques lorsque nécessaire.   

    Args:
    df (pd.DataFrame): Le DataFrame brute fusionner.   
    Returns:
        pd.DataFrame: Le DataFrame nettoyé.
    """
    df_clean = df.copy()
    
    # vérifions la variable cible 'Label' est présente dans le DataFrame
    if 'Label' not in df.columns:
        raise KeyError("La colonne cible 'Label' est introuvable dans le dataset fusionné.")
    
    print(f"{df_clean.shape}")

    # 1. ramplacer les valeurs infinies
    df_clean = df_clean.replace([np.inf, -np.inf], np.nan)
    print("Valeurs infinies remplacées par NaN.")

    # 2. valeurs manquantes
    missing_before = df_clean.isnull().sum().sum()
    rows_before_nan = len(df_clean) 

    df_clean = df_clean.dropna().copy()
    rows_removed_nan = ( rows_before_nan - len(df_clean))
    
    print(f"Valeurs manquantes traitées.")
    print(f" Valeurs manquantes initiales :{missing_before:,}")
    print(f" Lignes supprimées :{rows_removed_nan:,}")
    
    # 3. Supprimer les doublons
    rows_before_duplicates = len(df_clean)
    df_clean = df_clean.drop_duplicates().copy()
    dupliccates_removed = (rows_before_duplicates - len(df_clean))

    print(f"Doublons supprimés: {dupliccates_removed:,}")
    
    # Contrôle final des dimensions du DataFrame nettoyé
    missing_remaining = df_clean.isnull().sum().sum()
    inf_remaining = np.isinf(df_clean.select_dtypes(include=np.number)).sum().sum()
    duplicates_remaining = df_clean.duplicated().sum()

    print(f"contrôle final :\n")
    print(f"Dimentions du DataFrame nettoyé : {df_clean.shape}")
    print("Valeurs manquantes restantes : {missing_remaining}") 
    print("Valeurs infinies restantes : {inf_remaining}") 
    print("Doublons restants : {duplicates_remaining}")

    # 4. SUPPRESSION DES VARIABLES 100 % NULLES
    
    zero_cols = [
        "Bwd Avg Bulk Rate",
        "Bwd Avg Packets/Bulk",
        "Fwd Avg Bytes/Bulk",
        "Fwd Avg Packets/Bulk",
        "Bwd PSH Flags",
        "Bwd URG Flags",
        "Fwd Avg Bulk Rate",
        "Bwd Avg Bytes/Bulk"
    ]

    # Vérifier que les colonnes existent avant suppression
    existing_zero_cols = [
        col for col in zero_cols
        if col in df_clean.columns
    ]

    df_clean = df_clean.drop(
        columns=existing_zero_cols
    ).copy()

    print("\n Suppression des variables entièrement nulles terminée.")
    print(f"Variables supprimées : {len(existing_zero_cols)}")

    return df_clean

# ============================================================
# 3. SAUVEGARDE DES DONNÉES NETTOYÉES
# ============================================================
def save_processed_data(df, output_path=config.PROCESSED_DATA_PATH):
    """
    Sauvegarde le DataFrame nettoyé et traité dans un fichier CSV.
    Args:
        df (pd.DataFrame): Le DataFrame à sauvegarder.
        output_path (str): Le chemin du fichier de sortie.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    
    print(f" Données traitées sauvegardées dans: {output_path}")


# pour tester les fonctions de traitement des données
if __name__ == "__main__":
    try:
        # 1. Charger et fusionner les données brutes
        raw_df = load_and_merge_raw_data()
        
        # 2. Nettoyer les données
        processed_df = (
            clean_and_process_data(raw_df)
        )

        # Sauvegarder les données traitées
        save_processed_data(processed_df)
        print(" Traitement des données terminé avec succès.")
    except Exception as e:
        print(f"Erreur lors du traitement des données: {e}")