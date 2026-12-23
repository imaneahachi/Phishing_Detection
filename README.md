# Détection du phishing par régression logistique

## Présentation du projet

Ce projet consiste à développer un modèle de **détection des sites de
phishing** à l'aide de la régression logistique, implémentée à partir de
zéro avec **Python et NumPy**, sans utiliser le modèle
`LogisticRegression` de Scikit-learn.

L'objectif est de distinguer automatiquement les sites légitimes des
sites frauduleux à partir de caractéristiques numériques liées aux URL,
aux noms de domaine et à certaines informations techniques associées aux
sites web.

## Objectifs

-   Préparer et analyser un jeu de données de détection du phishing.
-   Implémenter la régression logistique manuellement.
-   Utiliser la fonction sigmoïde pour obtenir une probabilité de
    classification.
-   Entraîner le modèle avec la descente de gradient et la fonction de
    coût Binary Cross-Entropy.
-   Étudier l'effet de la réduction de dimension avec PCA.
-   Comparer plusieurs paramètres d'entraînement et techniques de
    régularisation.
-   Évaluer les performances à l'aide de plusieurs métriques.

## Jeu de données

Le fichier utilisé dans le projet est `dataset_small.csv`.

Après le nettoyage, le jeu de données contient :

  Élément                         Valeur
  ------------------------- ------------
  Observations                    57 405
  Variables explicatives              98
  Variable cible              `phishing`
  Sites de phishing (`1`)         30 497
  Sites légitimes (`0`)           26 908

Le jeu de données initial contenait 58 645 observations et 112 colonnes.
Le prétraitement a notamment consisté à supprimer 1 240 doublons et 13
colonnes constantes.

La variable cible est définie comme suit :

-   `1` : site de phishing.
-   `0` : site légitime.

Les variables explicatives décrivent notamment la structure des URL et
des domaines, ainsi que certaines caractéristiques techniques et
informations de réputation.

> **Données :** vérifiez les conditions de licence et de redistribution
> du jeu de données avant de publier `dataset_small.csv` sur GitHub. Si
> sa redistribution n'est pas autorisée, ne publiez pas le fichier et
> indiquez dans cette section comment l'obtenir.

## Méthodologie

### 1. Prétraitement

Les principales étapes sont :

-   Séparation des variables explicatives `X` et de la cible `y`.
-   Division stratifiée des données en un ensemble d'entraînement (80 %)
    et un ensemble de test (20 %).
-   Standardisation des variables avec `StandardScaler`.
-   Ajustement du scaler uniquement sur les données d'entraînement, puis
    application aux données de test afin d'éviter la fuite de données.

### 2. Régression logistique implémentée à partir de zéro

Le modèle calcule d'abord une combinaison linéaire :

\[ z = Xw + b \]

Puis applique la fonction sigmoïde :

\[ `\sigma`{=tex}(z) = `\frac{1}{1 + e^{-z}}`{=tex} \]

La sortie représente la probabilité qu'un site appartienne à la classe
phishing. Un seuil de 0,5 est utilisé pour obtenir la classe prédite.

L'entraînement repose sur :

1.  L'initialisation des poids et du biais.
2.  Le calcul des probabilités prédites.
3.  Le calcul de la fonction de coût Binary Cross-Entropy.
4.  Le calcul des gradients.
5.  La mise à jour des paramètres par descente de gradient.
6.  La répétition de ces étapes pendant le nombre d'itérations choisi.

### 3. Réduction de dimension avec PCA

PCA a été testé afin de réduire le nombre de variables tout en
conservant une part importante de la variance :

  Variance conservée     Nombre de composantes
  -------------------- -----------------------
  90 %                                      33
  95 %                                      40
  98 %                                      46

Les performances obtenues avec PCA ont été comparées à celles du modèle
sans PCA.

### 4. Optimisation

Plusieurs nombres d'itérations et taux d'apprentissage ont été testés.
Les régularisations L1 et L2 ont également été étudiées afin d'observer
leur effet sur le modèle.

## Résultats

La meilleure configuration obtenue parmi les expériences réalisées est :

-   **Réduction PCA :** non appliquée.
-   **Nombre d'itérations :** 15 000.
-   **Taux d'apprentissage :** 0,10.

Performances sur l'ensemble de test :

  Métrique      Résultat
  ----------- ----------
  Accuracy       89,91 %
  Precision      89,67 %
  Recall         91,56 %
  F1-score       90,61 %
  MCC             0,7974

Matrice de confusion :

                    Prédit légitime   Prédit phishing
  --------------- ----------------- -----------------
  Réel légitime               4 739               643
  Réel phishing                 515             5 584

Ces résultats correspondent aux expériences réalisées dans le cadre du
projet. Les comparaisons d'hyperparamètres ont utilisé le même ensemble
de test ; une évaluation future avec un ensemble de validation distinct
et un test final indépendant permettrait une estimation plus rigoureuse
de la généralisation.

## Technologies utilisées

-   Python
-   NumPy
-   Pandas
-   Scikit-learn (prétraitement, séparation des données et PCA)
-   Matplotlib (visualisation)

## Installation

1.  Cloner le dépôt :

``` bash
git clone https://github.com/USERNAME/REPOSITORY.git
cd REPOSITORY
```

2.  Créer un environnement virtuel :

``` bash
python -m venv venv
```

3.  Activer l'environnement virtuel.

Sous Windows :

``` bash
venv\\Scripts\\activate
```

Sous Linux ou macOS :

``` bash
source venv/bin/activate
```

4.  Installer les dépendances :

``` bash
pip install numpy pandas scikit-learn matplotlib
```

## Exécution

Ouvrez le projet dans votre éditeur Python, vérifiez le chemin du
fichier `dataset_small.csv`, puis exécutez le script principal du
projet.

``` bash
python NOM_DU_SCRIPT.py
```

Remplacez `NOM_DU_SCRIPT.py` par le nom réel de votre fichier Python
principal.

## Organisation du dépôt

L'organisation exacte dépend des fichiers que vous choisissez de
publier. Une structure possible est :

``` text
phishing-detection/
├── dataset/
│   └── dataset_small.csv
├── notebooks/
│   └── experiments.ipynb
├── src/
│   └── logistic_regression.py
├── results/
│   └── figures/
├── requirements.txt
└── README.md
```

Adaptez cette arborescence aux fichiers réellement présents dans votre
dépôt. Ne créez pas de dossiers ou de fichiers vides uniquement pour
correspondre à cet exemple.

## Limites et perspectives

-   Tester d'autres algorithmes de classification.
-   Étudier des méthodes de sélection de variables.
-   Utiliser une validation croisée ou un ensemble de validation
    indépendant pour le réglage des hyperparamètres.
-   Évaluer le modèle sur un jeu de test final qui n'a pas été utilisé
    pendant les expérimentations.

## Auteurs

-   Ouiam Bensiali
-   Imane Ahachi

**Encadrant :** Moncef El Filali

**Établissement :** Université Mohammed Premier --- Faculté des Sciences
Appliquées de Nador\
**Formation :** Master Sciences des Données et Systèmes Intelligents\
**Module :** Machine Learning\
**Année universitaire :** 2026--2027
