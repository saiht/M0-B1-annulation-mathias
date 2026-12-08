# Escale Atlantique — API de prédiction d'annulation

API REST qui estime la probabilité qu'une réservation d'hôtel soit annulée. Elle expose un modèle scikit-learn déjà entraîné par l'équipe data d'Escale Atlantique (un hôtel urbain et un resort), pour que le service réservations affiche ce score au moment de la saisie.

Brief **M0-B1** de la mission FastIA.

## Prérequis

- Python 3.11 ou plus récent (testé en 3.11 et 3.12)
- Docker, pour le lancement en conteneur

## Installation

```bash
git clone <url-du-repo>
cd <dossier-du-repo>
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

Les versions sont figées dans `requirements.txt`. Celle de scikit-learn doit rester identique à celle qui a servi à entraîner le modèle (voir `model/model_info.json`), sinon le fichier `.joblib` peut ne plus se charger.

## Lancement en local

```bash
uvicorn app.main:app --reload
```

- Santé du service : http://localhost:8000/health
- Documentation interactive (Swagger) : http://localhost:8000/docs

Si le port 8000 est déjà pris, ajouter `--port 8010` et adapter les adresses.

## Lancement avec Docker

```bash
docker build -t fastia-annulation:dev .
docker run --rm -p 8000:8000 fastia-annulation:dev
```

Depuis la machine hôte :

```bash
curl http://localhost:8000/health
```

```json
{"status":"ok","model_loaded":true}
```

L'image embarque un `HEALTHCHECK` qui interroge `/health` toutes les 30 secondes. `docker ps` affiche `healthy` une vingtaine de secondes après le démarrage.

Si le port 8000 est déjà pris sur l'hôte : `-p 8010:8000`, puis `curl http://localhost:8010/health`.

## Tests

```bash
pytest -v
```

58 tests, en moins de 2 secondes :

| Fichier | Ce qui est vérifié |
|---|---|
| `tests/test_health.py` | `/health` répond 200 avec le modèle chargé ; la documentation OpenAPI est disponible |
| `tests/test_predict.py` | une réservation valide renvoie 200 avec un booléen et une probabilité entre 0 et 1 ; les deux hôtels sont acceptés ; 20 réservations réelles de l'échantillon donnent une prédiction cohérente avec la probabilité ; une valeur invalide ou un champ manquant renvoie 422 ; le service continue de répondre après une erreur ; `/predict/batch` renvoie les mêmes résultats que `/predict`, dans le même ordre, et refuse un lot vide, trop grand ou contenant une réservation invalide |
| `tests/test_info.py` | `/info` reflète `model/model_info.json` ; les colonnes annoncées sont celles que `/predict` accepte |

## Utilisation de l'API

### `GET /health`

Indique si le service est en vie et si le modèle est chargé.

### `POST /predict`

Reçoit une réservation, renvoie la prédiction et la probabilité d'annulation.

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @data/exemple_reservation.json
```

Corps de la requête (`data/exemple_reservation.json`) :

```json
{
  "hotel": "Resort Hotel",
  "lead_time": 164,
  "arrival_date_month": "November",
  "stays_in_weekend_nights": 2,
  "stays_in_week_nights": 5,
  "adults": 2,
  "children": 0,
  "market_segment": "Online TA",
  "deposit_type": "No Deposit",
  "customer_type": "Transient",
  "country": "FRA",
  "adr": 61.2,
  "previous_cancellations": 0,
  "total_of_special_requests": 0,
  "required_car_parking_spaces": 1
}
```

Format de la réponse :

| Champ | Type | Sens |
|---|---|---|
| `annulation` | booléen | le modèle prédit-il une annulation ? |
| `probabilite_annulation` | nombre entre 0 et 1 | probabilité estimée d'annulation |

Réponse obtenue avec l'exemple ci-dessus :

```json
{"annulation": false, "probabilite_annulation": 0.0002650075603368605}
```

Cette réservation est jugée très sûre. À l'inverse, la même avec `"deposit_type": "Non Refund"` (acompte non remboursable) donne :

```json
{"annulation": true, "probabilite_annulation": 0.9920237439268502}
```

Une entrée invalide (champ manquant, type d'hôtel inconnu, valeur négative) renvoie une erreur `422` qui détaille le champ en cause. Par exemple, avec `"hotel": "Motel"` :

```json
{"detail": [{"type": "literal_error", "loc": ["body", "hotel"], "msg": "Input should be 'City Hotel' or 'Resort Hotel'", "input": "Motel", "ctx": {"expected": "'City Hotel' or 'Resort Hotel'"}}]}
```

### `POST /predict/batch`

Même chose pour plusieurs réservations en un seul appel : le corps est une liste de réservations (de 1 à 1 000), la réponse une liste de prédictions dans le même ordre.

```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d "[$(cat data/exemple_reservation.json), $(cat data/exemple_reservation.json)]"
```

```json
[
  {"annulation": false, "probabilite_annulation": 0.0002650075603368605},
  {"annulation": false, "probabilite_annulation": 0.0002650075603368605}
]
```

Si une seule réservation du lot est invalide, tout le lot est refusé en `422` ; l'erreur indique la position de la réservation fautive et le champ en cause.

### `GET /info`

Renvoie la fiche d'identité du modèle servi.

```json
{
  "nom": "cancellation_model",
  "version": "1.0.0",
  "date_entrainement": "2026-10-27",
  "algorithme": "HistGradientBoostingClassifier",
  "colonnes_attendues": ["hotel", "arrival_date_month", "market_segment", "deposit_type", "customer_type", "country", "lead_time", "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children", "adr", "previous_cancellations", "total_of_special_requests", "required_car_parking_spaces"]
}
```

### Champs d'une réservation

| Champ | Sens |
|---|---|
| `hotel` | `City Hotel` ou `Resort Hotel` |
| `lead_time` | nombre de jours entre la réservation et l'arrivée |
| `arrival_date_month` | mois d'arrivée, en anglais (`November`) |
| `stays_in_weekend_nights`, `stays_in_week_nights` | nuits de week-end et de semaine |
| `adults`, `children` | nombre de voyageurs |
| `market_segment` | canal de réservation : `Aviation`, `Complementary`, `Corporate`, `Direct`, `Groups`, `Offline TA/TO`, `Online TA` |
| `deposit_type` | type d'acompte : `No Deposit`, `Non Refund`, `Refundable` |
| `customer_type` | type de client : `Contract`, `Group`, `Transient`, `Transient-Party` |
| `country` | pays d'origine, code en majuscules de 2 ou 3 lettres (`FRA`) |
| `adr` | tarif moyen par nuit |
| `previous_cancellations` | annulations passées du client |
| `total_of_special_requests` | nombre de demandes spéciales |
| `required_car_parking_spaces` | places de parking demandées |

Tous les champs sont obligatoires et les nombres ne peuvent pas être négatifs.

## Logs

Chaque appel à `/predict` et à `/predict/batch` (une ligne par lot) est journalisé dans la console et dans `logs/api.log` : horodatage, niveau, réservation reçue, prédiction et durée de traitement.

```
2026-12-08 11:02:27.946 | INFO     | app.main:predict:84 - predict | entrée={'hotel': 'City Hotel', …} | annulation=True | proba=0.9927 | durée=14.3 ms
```

Le fichier tourne à 5 Mo ; les anciens fichiers sont compressés et supprimés au bout de 7 jours. Le dossier `logs/` est créé au démarrage et n'est pas versionné.

Les requêtes refusées par la validation (422) n'atteignent pas la route et ne sont donc pas journalisées dans ce fichier.

Avec Docker, pour conserver les logs sur la machine hôte :

```bash
docker run --rm -p 8000:8000 -v "$PWD/logs:/app/logs" fastia-annulation:dev
```

## Le modèle

| | |
|---|---|
| Algorithme | `HistGradientBoostingClassifier` (scikit-learn 1.6.1) |
| Version | 1.0.0, entraîné le 27/10/2026 sur 95 512 réservations |
| Mesures sur le jeu de test | exactitude 0,857 · F1 0,797 · ROC AUC 0,933 |

Le fichier `.joblib` contient un pipeline complet : la préparation des données (encodage des catégories) et le modèle. L'API lui passe donc les valeurs brutes, sans les encoder elle-même. Fiche complète : `model/model_info.json`.

Variable d'environnement : `MODEL_PATH` permet de charger un autre fichier de modèle (par défaut `model/cancellation_model.joblib`).

## Structure

```
app/
  main.py            application FastAPI : chargement du modèle (lifespan), /health, /predict, /predict/batch, /info
  schemas.py         schémas Pydantic des entrées et des sorties
model/
  cancellation_model.joblib   modèle livré, à ne pas modifier
  model_info.json             fiche d'identité du modèle
  train_baseline.py           script d'entraînement, pour information
data/
  hotel_bookings_sample.csv   extrait du jeu d'entraînement (1 000 réservations)
  exemple_reservation.json    exemple de corps de requête pour /predict
tests/               tests pytest (client de test FastAPI)
mini-cours/          supports de cours du brief
Dockerfile           image du service
pytest.ini           configuration de pytest
requirements.txt     dépendances, versions figées
```

## Données

Extrait de *Hotel Booking Demand* — N. Antonio, A. de Almeida, L. Nunes (2019), *Data in Brief* 22, 41-49. Licence CC BY 4.0.
