"""API de prédiction d'annulation — Escale Atlantique (mission FastIA)."""

import json
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import joblib
import pandas as pd
from fastapi import Body, FastAPI, HTTPException
from loguru import logger

from app.schemas import Booking, ModelInfo, PredictionResponse

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT_DIR / "model" / "cancellation_model.joblib"))

# La fiche d'identité du modèle est livrée à côté de lui
MODEL_INFO_PATH = MODEL_PATH.parent / "model_info.json"
LOG_PATH = ROOT_DIR / "logs" / "api.log"

# Taille maximale d'un lot pour /predict/batch : évite qu'une seule requête monopolise le service
BATCH_MAX = 1000

# Objets partagés par toutes les requêtes (ici : le modèle)
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Exécuté UNE fois au démarrage : on configure les logs, puis on charge le modèle

    # On repart de zéro : sans remove(), chaque démarrage (les tests relancent le lifespan)
    # ajouterait le fichier une fois de plus et les lignes seraient écrites en double
    logger.remove()
    # La console : c'est ce que `docker logs` affiche
    logger.add(sys.stderr, level="INFO")
    # Le fichier : le dossier logs/ est créé automatiquement
    logger.add(
        LOG_PATH,
        level="INFO",
        rotation="5 MB",  # nouveau fichier quand celui-ci atteint 5 Mo
        retention="7 days",  # les fichiers de plus de 7 jours sont supprimés
        compression="zip",  # les anciens fichiers sont compressés
        encoding="utf-8",
    )

    state["model"] = joblib.load(MODEL_PATH)
    logger.info("Modèle chargé depuis {}", MODEL_PATH)
    if MODEL_INFO_PATH.exists():
        state["model_info"] = json.loads(MODEL_INFO_PATH.read_text(encoding="utf-8"))
    yield
    # Exécuté à l'arrêt du serveur
    state.clear()


app = FastAPI(
    title="Escale Atlantique — Prédiction d'annulation",
    description="Estime la probabilité qu'une réservation soit annulée.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    """Le service est-il en vie, et le modèle chargé ?"""
    return {"status": "ok", "model_loaded": "model" in state}


@app.post("/predict", response_model=PredictionResponse)
def predict(booking: Booking) -> PredictionResponse:
    """Prédit l'annulation d'une réservation et sa probabilité."""
    start = time.perf_counter()
    model = state.get("model")

    if model is None:
        logger.error("predict | modèle non chargé")
        raise HTTPException(status_code=503, detail="Le modèle de prédiction n'est pas disponible.")

    # Une ligne, une colonne par champ : le pipeline retrouve ses colonnes par leur nom
    features = pd.DataFrame([booking.model_dump()])

    # predict -> classe (0 ou 1) ; predict_proba -> [P(classe 0), P(classe 1)]
    annulation = bool(model.predict(features)[0])
    probabilite = float(model.predict_proba(features)[0, 1])

    # perf_counter est l'horloge prévue pour mesurer une durée ; x 1000 pour des millisecondes
    duree_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "predict | entrée={} | annulation={} | proba={:.4f} | durée={:.1f} ms",
        booking.model_dump(),
        annulation,
        probabilite,
        duree_ms,
    )

    return PredictionResponse(annulation=annulation, probabilite_annulation=probabilite)


@app.post("/predict/batch", response_model=list[PredictionResponse])
def predict_batch(
    bookings: Annotated[list[Booking], Body(min_length=1, max_length=BATCH_MAX)],
) -> list[PredictionResponse]:
    """Prédit l'annulation de plusieurs réservations en un seul appel.

    Les réponses sont renvoyées dans l'ordre des réservations reçues.
    Si une seule réservation est invalide, tout le lot est refusé (422).
    """
    start = time.perf_counter()
    model = state.get("model")

    if model is None:
        logger.error("predict/batch | modèle non chargé")
        raise HTTPException(status_code=503, detail="Le modèle de prédiction n'est pas disponible.")

    # Un seul DataFrame de N lignes et un seul appel au modèle :
    # bien plus rapide que N appels à /predict
    features = pd.DataFrame([booking.model_dump() for booking in bookings])
    annulations = model.predict(features)
    probabilites = model.predict_proba(features)[:, 1]

    duree_ms = (time.perf_counter() - start) * 1000
    # Une ligne par lot, pas par réservation : le fichier reste lisible
    logger.info(
        "predict/batch | réservations={} | annulations prédites={} | durée={:.1f} ms",
        len(bookings),
        int(annulations.sum()),
        duree_ms,
    )

    return [
        PredictionResponse(annulation=bool(annulation), probabilite_annulation=float(probabilite))
        for annulation, probabilite in zip(annulations, probabilites)
    ]


@app.get("/info", response_model=ModelInfo)
def info() -> ModelInfo:
    """La fiche d'identité du modèle servi : nom, date d'entraînement, colonnes attendues."""
    model_info = state.get("model_info")

    if model_info is None:
        raise HTTPException(status_code=404, detail="La fiche du modèle n'est pas disponible.")

    return ModelInfo(
        nom=model_info["model_name"],
        version=model_info["version"],
        date_entrainement=model_info["trained_on"],
        algorithme=model_info["algorithm"],
        colonnes_attendues=model_info["features"],
    )
