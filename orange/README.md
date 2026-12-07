# Exploration visuelle avec Orange Data Mining

Orange Data Mining est utilisé en complément du pipeline Python reproductible pour l'exploration visuelle des données PlantVillage et l'analyse des résultats en soutenance.

## Générer / régénérer le fichier de données

Après avoir lancé `dvc repro` (qui télécharge les 28 vraies photos PlantVillage vérifiées par SHA-256) :

```powershell
.\.venv\Scripts\python.exe training/export_orange_data.py
```

Cela produit `orange/data/plantvillage_tomato_orange.csv` contenant les descripteurs colorimétriques (R/G/B, ratio vert, zones brunes, luminosité, texture) **et les prédictions réelles du modèle ConvNeXt-Base** sur chaque feuille.

## Ouvrir le workflow `.ows`

1. Ouvrir [agripredict_exploration.ows](agripredict_exploration.ows) dans **Orange Data Mining 3**.
2. Double-cliquer sur **PlantVillage Tomato (CSV)** et sélectionner `orange/data/plantvillage_tomato_orange.csv` (`class_id` est déjà configuré comme variable cible `class`).
3. Explorer :
   - **Distribution des 4 classes** : équilibre des classes (`healthy`, `early_blight`, `late_blight`, `leaf_mold`).
   - **Descripteurs par maladie (Box Plot)** : différences de `green_ratio`, `brown_ratio` et `brightness`.
   - **PCA → Projection 2D (Scatter Plot)** : séparation visuelle des feuilles.
   - **Comparaison (CV) → Matrice de confusion** : baseline tabulaire vs Deep Learning ConvNeXt-Base.
