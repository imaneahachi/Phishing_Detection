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

| Élément | Valeur |
|---|---:|
| Observations | 57 405 |
| Variables explicatives | 98 |
| Variable cible | `phishing` |
| Sites de phishing (`1`) | 30 497 |
| Sites légitimes (`0`) | 26 908 |

Le jeu de données initial contenait 58 645 observations et 112 colonnes.
Le prétraitement a notamment consisté à supprimer 1 240 doublons et 13
colonnes constantes.

La variable cible est définie comme suit :

-   `1` : site de phishing.
-   `0` : site légitime.

Les variables explicatives décrivent notamment la structure des URL et
des domaines, ainsi que certaines caractéristiques techniques et
informations de réputation.

### Source et licence

Le fichier `dataset_small.csv` provient du *Phishing Websites Dataset* de
Grega Vrbančič, publié sur
[Mendeley Data](https://data.mendeley.com/datasets/72ptz43s9v/1) sous
licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Il est
redistribué ici sans modification ; le nettoyage décrit ci-dessus est
effectué dans le notebook.

Référence :

> G. Vrbančič, I. Jr. Fister, V. Podgorelec. *Datasets for Phishing
> Websites Detection*. Data in Brief, Vol. 33, 2020.
> DOI : [10.1016/j.dib.2020.106438](https://doi.org/10.1016/j.dib.2020.106438)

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

```math
z = Xw + b
```

Puis applique la fonction sigmoïde :

```math
\sigma(z) = \frac{1}{1 + e^{-z}}
```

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

| Variance conservée | Nombre de composantes |
|---:|---:|
| 90 % | 33 |
| 95 % | 40 |
| 98 % | 46 |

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

| Métrique | Résultat |
|---|---:|
| Accuracy | 89,91 % |
| Precision | 89,67 % |
| Recall | 91,56 % |
| F1-score | 90,61 % |
| MCC | 0,7974 |

Matrice de confusion :

| | Prédit légitime | Prédit phishing |
|---|---:|---:|
| **Réel légitime** | 4 739 | 643 |
| **Réel phishing** | 515 | 5 584 |

Ces résultats correspondent aux expériences réalisées dans le cadre du
projet. Les comparaisons d'hyperparamètres ont utilisé le même ensemble
de test ; une évaluation future avec un ensemble de validation distinct
et un test final indépendant permettrait une estimation plus rigoureuse
de la généralisation.

## Technologies utilisées

-   Python
-   NumPy
-   Pandas
-   Scikit-learn (prétraitement, séparation des données, PCA et métriques)
-   Matplotlib et Seaborn (visualisation)
-   Jupyter Notebook / Google Colab

## Installation

1.  Cloner le dépôt :

``` bash
git clone https://github.com/imaneahachi/Phishing_Detection.git
cd Phishing_Detection
```

2.  Créer un environnement virtuel :

``` bash
python -m venv venv
```

3.  Activer l'environnement virtuel.

Sous Windows :

``` bash
venv\Scripts\activate
```

Sous Linux ou macOS :

``` bash
source venv/bin/activate
```

4.  Installer les dépendances :

``` bash
pip install numpy pandas scikit-learn matplotlib seaborn notebook
```

## Exécution

Tout le projet se trouve dans le notebook `notebooks/ml.ipynb`.

### En local

``` bash
jupyter notebook notebooks/ml.ipynb
```

Le notebook a été réalisé sur Google Colab. Pour l'exécuter en local :

1.  N'exécutez pas la cellule qui monte Google Drive (`drive.mount`).
2.  Remplacez le chemin du jeu de données par :

``` python
df = pd.read_csv("../dataset/dataset_small.csv")
```

### Sur Google Colab

Copiez le dossier du projet dans votre Google Drive sous le nom
`Phishing_Detection`, à la racine de « Mon Drive », puis ouvrez le
notebook dans Colab. Le chemin du jeu de données est déjà configuré.

## Organisation du dépôt

``` text
Phishing_Detection/
├── dataset/
│   ├── dataset_small.csv
│   └── lien_data.txt
├── notebooks/
│   └── ml.ipynb
├── .gitignore
├── Détection du phishing par régression logistique from scratch.pptx
├── README.md
├── Script.docx
└── Script.pdf
```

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

**Établissement :** Université Mohammed Premier — Faculté des Sciences
Appliquées de Nador\
**Formation :** Master Sciences des Données et Systèmes Intelligents\
**Module :** Machine Learning\
**Année universitaire :** 2026–2027
