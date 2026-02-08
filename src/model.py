"""
Module du modèle
Utilise Logistic Regression
"""

from sklearn.linear_model import LogisticRegression
import pickle


def create_model():
    """Crée un modèle Logistic Regression"""
    return LogisticRegression(max_iter=1000)


def train(model, X, y):
    """Entraîne le modèle"""
    model.fit(X, y)
    return model


def predict(model, X):
    """Fait des prédictions"""
    return model.predict(X)


def save_model(model, path):
    """Sauvegarde le modèle"""
    with open(path, 'wb') as f:
        pickle.dump(model, f)
