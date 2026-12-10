# AgriPredict

Projet académique MLOps pour l’analyse de feuilles de tomate. Une interface React et une app Flutter utilisent la même API FastAPI pour envoyer une photo, afficher une prédiction et retrouver l’analyse par parcelle dans l’historique. Les résultats indiquent la version du modèle.

## Déclaration d’usage de l’IA et sources

L’assistant IA OpenAI Codex a servi à choisir l’architecture et les modèles candidats, à préparer le notebook Colab et les scripts d’entraînement, à développer l’API et les interfaces React et Flutter, puis à mettre en place la reproduction DVC, la promotion MLflow, le suivi de dérive, les tests, GitHub Actions et cette documentation. L’équipe reste responsable du code livré, de sa vérification et de son explication à la soutenance.

Le notebook a été écrit pour AgriPredict. La modélisation s’appuie sur les images publiques de [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage), les poids ImageNet de [ConvNeXt-Base dans Torchvision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.convnext_base.html) et les poids [DINOv3 ViT-L/16 publiés par Meta](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m).

Les tests utilisent des images synthétiques. Pour les démonstrations, utiliser des photos de feuilles publiques ou sans personne identifiable et des noms de parcelles fictifs. Les jeux de données, l’historique local et les artefacts de modèles restent hors de Git.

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

### App native sur iPhone

La cible iOS se trouve dans [`mobile/ios`](mobile/ios). Après avoir ajouté les changements à la branche par défaut du dépôt, ouvrir **Actions → AgriPredict iOS IPA → Run workflow**, puis récupérer `agripredict-ios-unsigned`. Le workflow compile sur un serveur macOS hébergé par GitHub et empaquette `AgriPredict-unsigned.ipa` sans signature. [Workflow iOS](.github/workflows/ios-ipa.yml)

Avec xtool configuré sous Ubuntu WSL et l’iPhone connecté et reconnu, signer et installer l’IPA via `xtool install AgriPredict-unsigned.ipa`. Cette étape utilise un compte Apple pour autoriser l’installation sur l’appareil. [Guide xtool](https://xtool.sh/documentation/xtool/installation-linux/)

Au premier lancement, toucher **Configurer le serveur** et saisir l’adresse de l’API, par exemple `http://192.168.1.20:8082`. Autoriser l’accès au réseau local si iOS le demande. L’app mémorise cette adresse. Si elle change, ouvrir **Adresse du serveur** via l’icône des réglages pour la modifier.

Le serveur local doit tourner sur le PC pour analyser une photo. Sur le même réseau, une réservation DHCP dans le routeur permet de conserver une adresse IP pour le PC. L’aperçu Safari utilise cette même adresse tant que le serveur est en cours d’exécution.

## Suivre les analyses et les parcelles

- Créer une parcelle sous **Parcelles**. Lors d’une analyse, renseigner le nom de cette parcelle ou le renseigner plus tard dans la fiche d’analyse.
- Ouvrir une **fiche de suivi** depuis le résultat ou l’historique pour ajouter une note, passer l’observation à **À surveiller** ou **Clôturée**, ou télécharger le rapport PDF.
- Dans une parcelle, cocher deux observations pour comparer leurs photos et leurs notes. La répartition des prédictions utilise les observations récentes dont le score dépasse le seuil du modèle.
- Pour une analyse avec photo, l’explication masque successivement 16 zones du recadrage utilisé par le modèle. La couleur traduit la baisse relative du score de la classe prédite sur cette image. [Méthode de sensibilité par occlusion](https://arxiv.org/abs/1311.2901)
- La **fiche modèle** sur le web affiche l’évaluation interne de la version active. Placer le fichier `evaluation.json` de l’expérience à côté du manifeste du modèle. Le champ `model_version` doit correspondre à `version` du manifeste.
- La comparaison ConvNeXt/DINOv3 s’affiche lorsque les rapports sont présents dans `artifacts/convnext-training/evaluation.json` et `artifacts/dinov3-training/evaluation.json`. Elle présente les F1 macro et le nombre d’erreurs sur le test interne.

Les nouvelles analyses manuelles conservent un aperçu de la photo dans la base locale. Les anciennes analyses restent consultables et peuvent recevoir des notes de suivi. Pour la démonstration, utiliser les photos publiques et les parcelles fictives.

Dans Flutter, ouvrir une **Fiche d’analyse**, puis **Ouvrir le rapport PDF**. Le rapport s’affiche dans l’app. L’icône de téléchargement permet d’enregistrer le document. Le [lot de photos de test](data/test-photos) contient des feuilles saines et des exemples de chaque maladie prise en charge. [Attribution des images](data/test-photos/attribution.txt)

Le modèle actif attend un gros plan d’une feuille de tomate. Il distingue une feuille saine de trois maladies (alternariose, mildiou et moisissure des feuilles). L’analyse de feuilles d’autres cultures, de fruits et de légumes demande des données et une validation propres à ces usages. L’API invite à reprendre la photo quand le filtre la juge hors périmètre ou que le score de maladie est insuffisant. Elle ne crée alors ni observation, ni plan d’action, ni alerte. Le filtre constitue un premier contrôle et peut se tromper sur une photo de terrain.

## Surveiller une parcelle par caméra

Orienter la caméra vers une feuille de tomate à portée de l’objectif. Chaque caméra a un identifiant unique. L’API déclenche une suspicion après trois captures successives qui indiquent la même maladie avec un score suffisant. Une capture saine, hors périmètre ou incertaine interrompt la série. Pour une même caméra et une même maladie, le délai entre deux alertes est de 30 minutes. Les alertes s’affichent dans React et dans l’onglet **Alertes** de Flutter. Le marquage comme lu est partagé dans cette installation locale.

Une suspicion de mildiou avec un score suffisant est prioritaire. Une analyse manuelle la signale dès le résultat. Pour les notifications système Android, ouvrir **Alertes**, puis **Activer les notifications**, et autoriser leur affichage. L’app ouverte et reliée à l’API vérifie les alertes toutes les huit secondes. La version Flutter Web affiche les alertes dans l’application. La livraison lorsque l’app Android est fermée nécessitera un service push configuré, par exemple [Firebase Cloud Messaging](https://firebase.google.com/docs/cloud-messaging/flutter/receive-messages).

### Webcam dans React

Sur la page locale, ouvrir **Surveillance**, saisir la parcelle et cliquer sur **Connecter la webcam**. Le navigateur demande l’autorisation et capture une image toutes les 15 secondes tant que l’onglet reste actif. Le bouton **Activer les notifications Windows** permet d’afficher les nouvelles alertes sur le bureau pendant que la page est ouverte.

### Webcam USB ou caméra IP en continu

Lancer l’agent sur le PC relié à la caméra avec l’API démarrée. L’agent fonctionne tant que le terminal et le PC restent actifs.

```powershell
.\.venv\Scripts\python.exe -m pip install -e './backend[camera]'
$env:AGRIPREDICT_CAMERA_SOURCE = '0'
.\.venv\Scripts\python.exe -m agripredict.camera_agent --camera serre-2 --plot 'Serre 2'
```

Pour une caméra IP, donner son adresse RTSP locale dans `AGRIPREDICT_CAMERA_SOURCE`. Conserver les éventuels identifiants RTSP dans l’environnement du terminal. Par défaut, l’agent analyse une image toutes les 30 secondes. L’option `--interval` règle cette fréquence. L’option `--api` change l’adresse du serveur.

### Démonstration sans caméra

Avec l’API en mode simulation, envoyer une photo de test trois fois à une seconde d’intervalle.

```powershell
.\.venv\Scripts\python.exe -m agripredict.camera_agent --camera demo-serre --plot 'Serre démo' --demo-image 'C:\chemin\feuille.jpg' --interval 1 --max-frames 3
```

L’alerte porte la mention **Simulation**. Pour répéter aussitôt la démonstration, utiliser un nouvel identifiant de caméra. Les captures sont analysées dans l’API. Les statuts et les alertes sont conservés en base.

## Entraîner sur Google Colab

1. Ouvrir [AgriPredict_Colab.ipynb](training/AgriPredict_Colab.ipynb) dans [Google Colab](https://colab.research.google.com/) et activer un GPU.
2. Saisir l’URL GitHub du dépôt dans le notebook. La préparation télécharge la version couleur de [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage), conserve quatre classes de tomate et sépare l’entraînement, la validation et le test par identifiant de feuille.
3. Lancer **ConvNeXt-Base**. MLflow journalise les paramètres, le F1 macro, le rappel par classe, la matrice de confusion et les artefacts. Le notebook conserve les résultats dans Drive. La préparation du jeu de données télécharge une archive publique de plusieurs gigaoctets.
4. Copier `model.onnx` et `manifest.json` dans `artifacts/model/` à la racine. Redémarrer l’API avec `$env:AGRIPREDICT_MODE = 'trained'`. Dans ce mode, l’API renvoie HTTP 503 pour une analyse si l’export ou son filtre d’entrée manque.
5. Pour comparer **DINOv3 ViT-L/16**, activer un accès aux [poids Meta](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) dans Hugging Face, puis ajouter le secret Colab `HF_TOKEN`. Cette expérience entraîne une tête sur l’encodeur gelé et produit les métriques et les poids de la tête. L’export ONNX de cette première version couvre ConvNeXt.

Pour consulter MLflow plus tard, récupérer la base et les artefacts de l’expérience dans Drive. Les résultats PlantVillage constituent le test interne. La mesure de généralisation sur [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) et la segmentation avec PlantSeg sont les prochaines étapes du projet.

Le filtre d’entrée fourni correspond à l’empreinte du ConvNeXt-Base de la démonstration. Il a été ajusté avec des images de [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage), de [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) et des documents générés. Les références visuelles conservées dans le filtre proviennent de photos de feuilles. Pour un nouvel export ConvNeXt, placer les gros plans de tomate et les exemples hors périmètre dans les sous-dossiers `fit/tomato` et `fit/other`, puis réserver des images distinctes dans `verify/tomato` et `verify/other`. Avec `scikit-learn` installé, lancer `python training/train_image_guard.py --images <dossier> --output artifacts/model/input-guard.json` et vérifier les erreurs affichées avant la promotion. L’option `--other-reference-glob` permet de limiter les références hors périmètre à un sous-ensemble des images, par exemple aux feuilles d’autres cultures nommées `leaf-*`.

## Vérifications et GitHub

Le workflow [GitHub Actions](.github/workflows/ci.yml) lance les tests API et Flutter, la compilation des interfaces et la construction de l’image Docker. Il publie aussi un APK Android de débogage comme artefact de la vérification. Les données, les exports de modèles et les références visuelles locales sont ignorés par Git.

## Démonstration MLOps

Installer les outils dans le même environnement que l’API. Ces commandes PowerShell se lancent à la racine du projet. Les fichiers d’export de ConvNeXt doivent être dans `artifacts/model/` et les rapports Colab dans `artifacts/convnext-training/` et `artifacts/dinov3-training/`.

```powershell
$env:PATH = (Resolve-Path .venv/Scripts).Path + [IO.Path]::PathSeparator + $env:PATH
python -m pip install -e './backend[inference,ops]'
dvc repro
python -m agripredict.registry import-runs
python -m agripredict.registry register
python -m agripredict.registry promote --version 1
python -m agripredict.registry status
```

`dvc repro` récupère 28 photos publiques épinglées par révision et SHA-256, charge l’export ONNX et vérifie une photo indépendante par classe. Les 24 autres photos de groupes distincts servent à la référence de luminosité. Ce contrôle court est celui de la soutenance. Le réentraînement sur le jeu complet reste exécutable dans Colab.

Avec les photos déjà préparées, `dvc repro --force --single-item check_release` rejoue le contrôle ONNX en direct.

Dans MLflow, sélectionner l’expérience **AgriPredict · Comparaison Colab** pour comparer les deux évaluations importées. Dans le registre **AgriPredict-Tomate**, l’alias `champion` indique la version promue. Utiliser le numéro affiché par `register` si le registre contient déjà des versions. La promotion vérifie le paquet et écrit le pointeur de déploiement. Redémarrer l’API pour charger ce paquet. Une autre version enregistrée peut être activée avec la même commande de promotion et son numéro.

Depuis la racine du projet, lancer MLflow dans un terminal PowerShell. Le serveur lit la base utilisée par le registre. Ouvrir ensuite [MLflow](http://127.0.0.1:5001).

```powershell
.\.venv\Scripts\mlflow.exe server --backend-store-uri sqlite:///artifacts/operations/mlflow.db --host 127.0.0.1 --port 5001
```

Dans l’application web, ouvrir **MLOps**, cliquer sur **Lot témoin**, puis sur **Simuler des photos sombres**. Le journal conserve ces résultats. Le graphique compare la distribution de luminosité moyenne. L’alerte se déclenche à une distance de Jensen–Shannon de 0,15 avec au minimum 12 captures. Ces réglages et la référence PlantVillage servent à la démonstration. Pour un suivi terrain, constituer une référence par environnement de prise de vue et mesurer le rappel sur des données annotées. [Distance de Jensen–Shannon](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.jensenshannon.html)

## Outils MLOps complémentaires (FLAML, Orange, Prefect, Node-RED)

### FLAML AutoML (comparaison dans MLflow)

Compare une approche AutoML tabulaire (`rf`, `extra_tree`, `lrl1`, `lgbm`) aux modèles Deep Learning (**ConvNeXt-Base** et **DINOv3**) dans la même expérience MLflow (`AgriPredict · Comparaison Colab`) :

```powershell
.\.venv\Scripts\python.exe training/train_flaml.py --tracking-uri http://127.0.0.1:5001 --time-budget 15
```

### Orange Data Mining (exploration visuelle)

Génère `orange/data/plantvillage_tomato_orange.csv` à partir des 28 vraies photos PlantVillage (descripteurs visuels + prédictions ConvNeXt-Base), prêt à ouvrir dans [`orange/agripredict_exploration.ows`](orange/agripredict_exploration.ows) :

```powershell
.\.venv\Scripts\python.exe training/export_orange_data.py
```

### Prefect (orchestration du pipeline MLOps)

Orchestre la vérification du modèle ONNX, les fixtures PlantVillage, le contrôle des 4 classes, la référence de dérive, l'enregistrement/promotion `champion` dans MLflow, FLAML (optionnel) et l'export Orange :

```powershell
.\.venv\Scripts\python.exe -m pip install 'prefect>=3,<4'
.\.venv\Scripts\prefect.exe server start --host 127.0.0.1 --port 4200
```

Ouvrir [Prefect](http://127.0.0.1:4200). Laisser le serveur tourner et lancer le pipeline dans un deuxième terminal PowerShell. Cette commande exécute les contrôles et l’enregistrement. Retirer `--no-promote` pour activer la promotion du modèle.

```powershell
$env:PREFECT_API_URL = 'http://127.0.0.1:4200/api'
.\.venv\Scripts\python.exe -m orchestration.agripredict_flow --tracking-uri http://127.0.0.1:5001 --no-promote
```

### Node-RED & profils Docker Compose

Les workflows importables sont dans [`automation/nodered/flows.json`](automation/nodered/flows.json) (4 scénarios : nouvelle analyse, prédiction incertaine, alerte caméra, surveillance `/health` & dérive), sécurisés par `adminAuth` ([`settings.js`](automation/nodered/settings.js)) et `X-Webhook-Secret`.

Les refus de photo manuelle sont renvoyés directement à l’utilisateur et ne publient aucun événement Node-RED.

Avec Docker Desktop démarré, générer le hash du mot de passe administrateur, puis lancer le service et ses dépendances. Ouvrir [Node-RED](http://127.0.0.1:1880) et saisir `admin` ainsi que le mot de passe choisi, sauf si `NODERED_ADMIN_USER` a été personnalisé. La configuration ci-dessous branche les événements de l’API Docker sur les workflows du dépôt.

```powershell
docker run --rm -it --entrypoint npx nodered/node-red:4.0 --no-install node-red admin hash-pw
$env:NODERED_ADMIN_PASSWORD_HASH = Read-Host 'Collez le hash bcrypt affiché'
$env:AGRIPREDICT_NODERED_WEBHOOK_URL = 'http://nodered:1880'
docker compose --profile automation up -d --build nodered
docker compose logs -f nodered
```

Profils disponibles dans [`compose.yaml`](compose.yaml) (voir [`.env.example`](.env.example)) :

- `docker compose up --build` : API + PostgreSQL 17
- `docker compose --profile mlops up --build` : + MLflow (`:5001`) + Prefect (`:4200`)
- `docker compose --profile automation up --build` : + Node-RED (`:1880`)
- `docker compose --profile full up --build` : tous les services

## Publier le code sur GitHub

Après avoir créé un dépôt GitHub vide, lancer ces commandes à la racine et remplacer l’adresse par celle du dépôt.

```powershell
git init -b main
git add .
git commit -m "Démarrer AgriPredict"
git remote add origin https://github.com/TON-COMPTE/AgriPredict.git
git push -u origin main
```
