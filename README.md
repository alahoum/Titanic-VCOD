# Titanic Project - Version 2

## Description

Version alternative utilisant Logistic Regression.

## Différences avec la version originale

- **Modèle** : Logistic Regression (au lieu de Random Forest)
- **Features** : Pclass, Sex, Age, Fare (4 features au lieu de Pclass, Sex, SibSp, Parch)
- **Nettoyage** : Utilise la moyenne pour Age (au lieu de médiane)

## Installation

```bash
pip install -r requirements.txt
```

## Utilisation

```bash
python run.py
```

## Tests

```bash
python tests/test_all.py
```

## Structure

```
titanic-version2/
├── src/
│   ├── data.py        # Gestion des données
│   └── model.py       # Modèle Logistic Regression
├── tests/
│   └── test_all.py
├── data/raw/
├── run.py
└── README.md
```

## Résultats

- **Modèle** : Logistic Regression
- **Score** : ~79%
- **Features** : 4 (Pclass, Sex, Age, Fare)

## Auteur

Version alternative pour comparaison
