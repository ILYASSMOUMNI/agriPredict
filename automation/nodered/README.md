# Automatisation opérationnelle avec Node-RED

Node-RED réagit aux événements envoyés par l'API FastAPI (sans jamais exécuter d'inférence ML).

## Scénarios inclus (`flows.json`)
1. **Nouvelle analyse** (`POST /agripredict/events/diagnosis`) : traite chaque diagnostic manuel et signale les feuilles malades.
2. **Prédiction incertaine** (`POST /agripredict/events/uncertain`) : crée un ticket prioritaire de vérification expert.
3. **Alerte caméra** (`POST /agripredict/events/camera-alert`) : escalade les alertes de surveillance après 3 captures consécutives concordantes.
4. **Surveillance API, modèle `champion` & dérive** : polling périodique de `/health` (alerte après 3 échecs) et `/api/v1/operations` (détection changement de version et dérive de luminosité).

## Lancement avec Docker Compose
```powershell
docker compose --profile automation up --build
```
Interface protégée par `adminAuth` sur `http://127.0.0.1:1880` (remplacer `NODERED_ADMIN_PASSWORD_HASH` et `AGRIPREDICT_WEBHOOK_SECRET` dans `.env` avant production).
