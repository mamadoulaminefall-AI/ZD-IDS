import os 
import glob
import pandas as pd
import numpy as np
import config

from sklearn.preprocessing import StandardScaler



# Fonction pour fusionner les fichiers CSV bruts en un seul fichier CSV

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
        raise FileNotFoundError(f"Aucun fichier CSV trouvé dans le répertoire {raw_data_dir}")
    print(f"Fichiers CSV trouvés: {len(csv_files)}")
    
    df_list = []
    
    for file in csv_files:
        df = pd.read_csv(file)
        df.columns = df.columns.str.strip()  # Supprimer les espaces dans les noms de colonnes
        df_list.append(df)
    
    # fusionner tous les DataFrames en un seul
    combined_df = pd.concat(df_list, ignore_index=True)
    return combined_df


def clean_and_process_data(df): 
    """
    Nettoie et traite le DataFrame fusionné.
    Args:
        df (pd.DataFrame): Le DataFrame à nettoyer et traiter.   
    Returns:
        pd.DataFrame: Le DataFrame nettoyé et traité.
    """
    # 1. ramplacer les valeurs infinies
    df.replace([np.inf, -np.inf], np.nan, inplace=True  )
    df.replace(["Infinity", "NaN"], np.nan, inplace=True)
    
    # 2. Supprimer les colonnes avec plus de 50% de valeurs man
    initial_rows = df.shape[0]
    df.dropna(inplace=True)
    dropped_rows = initial_rows - df.shape[0]
    
    if dropped_rows > 0:
        print(f"⚠️ {dropped_rows} lignes contenant des NaN ou Inf ont été supprimées.")

    
    # 3. Séparation Fonctionnalités (X) et Cible (y)
    # On isole la colonne 'Label' qui contient le type d'attaque ou 'BENIGN'
    if 'Label' not in df.columns:
        raise KeyError("La colonne cible 'Label' est introuvable dans le dataset fusionné.")
        
    y = df['Label']
    X = df.drop(columns=['Label'])


    # 4. suppréssion des colonnes non pertinantes (ex: 'Flow ID', 'Source IP', 'Destination IP', 'Timestamp')
    columns_to_drop = ['Flow ID', 'Source IP', 'Destination IP', 'Timestamp']
    existing_columns_to_drop = [col for col in columns_to_drop if col in X.columns]
    if existing_columns_to_drop:
        X.drop(columns=existing_columns_to_drop, inplace=True)
        print(f"Colonnes supprimées: {existing_columns_to_drop}")

    # Convertit toutes les colonnes restantes en type numérique pour éviter les bugs
    X = X.apply(pd.to_numeric, errors='coerce')
    # Double sécurité : si la conversion a recréé des NaN, on remplit par 0
    X.fillna(0, inplace=True)

    # 5. Normalisation des données
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # on réintègre la colonne 'Label' dans le DataFrame final
    processed_df = X_scaled.copy()
    processed_data =['Label'] = y

    print(f"✅ Données nettoyées et traitées. Dimensions finales: {processed_df.shape}")
    
    return processed_df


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
        # Charger et fusionner les données brutes
        raw_df = load_and_merge_raw_data()
        
        # Nettoyer et traiter les données
        processed_df = clean_and_process_data(raw_df)
        
        # Sauvegarder les données traitées
        save_processed_data(processed_df)
        
    except Exception as e:
        print(f"Erreur lors du traitement des données: {e}")