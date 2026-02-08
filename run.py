"""
Script principal - Version 2
Utilise Logistic Regression avec Age et Fare
"""

import sys
import os
sys.path.insert(0, 'src')

import pandas as pd
from data import load_data, clean_data, get_features, get_target
from model import create_model, train, predict, save_model


def main():
    print("="*50)
    print("TITANIC - VERSION 2 (Logistic Regression)")
    print("="*50)
    
    # Charger
    print("\n1. Chargement des données...")
    train_data = load_data("data/raw/train.csv")
    test_data = load_data("data/raw/test.csv")
    print(f"Train: {len(train_data)} lignes")
    print(f"Test: {len(test_data)} lignes")
    
    # Nettoyer
    print("\n2. Nettoyage...")
    train_data = clean_data(train_data)
    test_data = clean_data(test_data)
    
    # Features
    print("\n3. Extraction des features...")
    X_train = get_features(train_data)
    y_train = get_target(train_data)
    X_test = get_features(test_data)
    print(f"Features: {list(X_train.columns)}")
    
    # Entraîner
    print("\n4. Entraînement (Logistic Regression)...")
    model = create_model()
    model = train(model, X_train, y_train)
    
    # Évaluer
    print("\n5. Évaluation...")
    score = model.score(X_train, y_train)
    print(f"Score: {score:.2%}")
    
    # Prédire
    print("\n6. Prédictions...")
    predictions = predict(model, X_test)
    survivors = predictions.sum()
    print(f"Survivants: {survivors}/{len(predictions)}")
    
    # Sauvegarder
    print("\n7. Sauvegarde...")
    save_model(model, "models/logistic_model.pkl")
    
    submission = pd.DataFrame({
        'PassengerId': test_data['PassengerId'],
        'Survived': predictions
    })
    submission.to_csv('submission.csv', index=False)
    
    print("\n" + "="*50)
    print("TERMINÉ !")
    print("="*50)


if __name__ == "__main__":
    main()
