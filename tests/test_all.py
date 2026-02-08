"""
Tests pour version 2
"""

import sys
sys.path.insert(0, 'src')

import pandas as pd
from data import load_data, clean_data, get_features
from model import create_model, train


def test_load():
    """Test chargement"""
    data = load_data("data/raw/train.csv")
    assert len(data) == 891
    print("✓ Test chargement OK")


def test_clean():
    """Test nettoyage"""
    data = load_data("data/raw/train.csv")
    data = clean_data(data)
    assert data['Age'].isna().sum() == 0
    print("✓ Test nettoyage OK")


def test_model():
    """Test modèle"""
    data = load_data("data/raw/train.csv")
    data = clean_data(data)
    X = get_features(data)
    y = data['Survived']
    
    model = create_model()
    model = train(model, X, y)
    
    assert hasattr(model, 'coef_')
    print("✓ Test modèle OK")


if __name__ == "__main__":
    test_load()
    test_clean()
    test_model()
    print("\nTous les tests passent !")
