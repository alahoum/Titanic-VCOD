import pandas as pd

def load_data(path):
    return pd.read_csv(path)

def clean_data(data):
    """
    Nettoie les données : gère les valeurs manquantes et convertit le texte.
    """
    # On travaille sur une copie pour éviter les erreurs "SettingWithCopy"
    df = data.copy()
    
    # 1. Remplir les âges manquants (CORRECTION ICI)
    # Au lieu de inplace=True, on réassigne la colonne
    df['Age'] = df['Age'].fillna(df['Age'].mean())
    
    # 2. Remplir les tarifs manquants
    df['Fare'] = df['Fare'].fillna(df['Fare'].median())
    
    # 3. Remplir le port d'embarquement (au cas où)
    if 'Embarked' in df.columns:
        df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
    
    return df

def get_features(data):
    """
    Sélectionne les colonnes utiles et transforme le texte en chiffres
    """
    df = data.copy()
    
    # Transformation de 'Sex' (male/female) en chiffres (0/1)
    # C'est obligatoire pour la régression logistique
    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
    
    # Sélection des features
    features = ['Pclass', 'Sex', 'Age', 'Fare']
    
    return df[features]

def get_target(data):
    return data['Survived']