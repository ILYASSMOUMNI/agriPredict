# AgriPredict

Projet académique MLOps pour l’analyse de feuilles de tomate. Une interface React et une app Flutter utilisent la même API FastAPI pour envoyer une photo, afficher une prédiction et retrouver l’analyse par parcelle dans l’historique. Les résultats indiquent la version du modèle.

## Tester sur Windows

### API locale

Python 3.11 ou 3.12 et PowerShell. Depuis la racine du projet, démarrer en **mode simulation** pour vérifier le parcours avant le premier entraînement. Ce mode affiche un résultat d’exemple fixe, sans score, marqué « Simulation » dans les deux interfaces et dans l’historique.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e './backend[dev,inference]'
$env:AGRIPREDICT_MODE = 'demo'
.\.venv\Scripts\python.exe -m uvicorn agripredict.api:create_app --factory
```

L’API écoute sur `http://127.0.0.1:8000` et sa documentation est sur `/docs`. L’historique utilise SQLite par défaut dans `data/agripredict.db`.

Si Windows ouvre le Microsoft Store avec la commande `python`, utilisez le chemin complet vers votre Python installé pour créer l’environnement, par exemple `& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m venv .venv`.

Pour démarrer l’API et PostgreSQL avec Docker Desktop, utiliser un terminal à la racine à la place d’Uvicorn.

```powershell
$env:AGRIPREDICT_MODE = 'demo'
docker compose up --build
```

### Interface React

Dans un autre terminal, avec Node.js 22.12 ou ultérieur.

```powershell
cd web
npm.cmd ci
npm.cmd run dev
```

Ouvrir `http://127.0.0.1:5173`. Pour une autre URL d’API, renseigner `VITE_API_URL` dans `web/.env.local` avant de lancer Vite.

### Flutter sur Android ou Chrome

Utiliser Flutter 3.41.4 ou une version compatible. Pour Android, démarrer un téléphone virtuel dans **Android Studio → Device Manager**. Glisser une photo JPEG ou PNG sur l’émulateur, puis l’ouvrir depuis **Choisir une photo** dans AgriPredict.

```powershell
cd mobile
flutter pub get
flutter devices
flutter run -d ID_EMULATEUR
```

Le lancement Android en mode debug utilise `http://10.0.2.2:8000` pour joindre Windows. On peut aussi vérifier le parcours dans Chrome.

```powershell
flutter run -d chrome --web-port=8080
```

Pour joindre une API distante depuis Flutter, passer `--dart-define=API_BASE_URL=https://ton-api`. Si nécessaire, renseigner les origines web autorisées côté API dans `AGRIPREDICT_CORS_ORIGINS`.

## Entraîner sur Google Colab

1. Ouvrir [AgriPredict_Colab.ipynb](training/AgriPredict_Colab.ipynb) dans [Google Colab](https://colab.research.google.com/) et activer un GPU.
2. Saisir l’URL GitHub du dépôt dans le notebook. La préparation télécharge la version couleur de [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage), conserve quatre classes de tomate et sépare l’entraînement, la validation et le test par identifiant de feuille.
3. Lancer **ConvNeXt-Base**. MLflow journalise les paramètres, le F1 macro, le rappel par classe, la matrice de confusion et les artefacts. Le notebook conserve les résultats dans Drive. La préparation du jeu de données télécharge une archive publique de plusieurs gigaoctets.
4. Copier `model.onnx` et `manifest.json` dans `artifacts/model/` à la racine. Redémarrer l’API avec `$env:AGRIPREDICT_MODE = 'trained'`. Dans ce mode, l’API renvoie HTTP 503 pour une analyse si l’artefact manque.
5. Pour comparer **DINOv3 ViT-L/16**, activer un accès aux [poids Meta](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) dans Hugging Face, puis ajouter le secret Colab `HF_TOKEN`. Cette expérience entraîne une tête sur l’encodeur gelé et produit les métriques et les poids de la tête. L’export ONNX de cette première version couvre ConvNeXt.

Pour consulter MLflow plus tard, récupérer la base et les artefacts de l’expérience dans Drive. Les résultats PlantVillage constituent le test interne. La mesure de généralisation sur [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) et la segmentation avec PlantSeg sont les prochaines étapes du projet.

## Vérifications et GitHub

Le workflow [GitHub Actions](.github/workflows/ci.yml) lance les tests API et Flutter, la compilation des interfaces et la construction de l’image Docker. Il publie aussi un APK Android de débogage comme artefact de la vérification. Les données, les exports de modèles et les références visuelles locales sont ignorés par Git.

Après avoir créé un dépôt GitHub vide, lancer ces commandes à la racine et remplacer l’adresse par celle du dépôt.

```powershell
git init -b main
git add .
git commit -m "Démarrer AgriPredict"
git remote add origin https://github.com/TON-COMPTE/AgriPredict.git
git push -u origin main
```
