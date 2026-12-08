"""API de prédiction d'annulation — Escale Atlantique (mission FastIA)."""

import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from app.schemas import Booking, PredictionResponse

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT_DIR / "model" / "cancellation_model.joblib"))

# Objets partagés par toutes les requêtes (ici : le modèle)
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Exécuté UNE fois au démarrage : on charge le modèle en mémoire
    state["model"] = joblib.load(MODEL_PATH)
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
    model = state.get("model")

    if model is None:
        raise HTTPException(status_code=503, detail="Le modèle de prédiction n'est pas disponible.")

    # Une ligne, une colonne par champ : le pipeline retrouve ses colonnes par leur nom
    features = pd.DataFrame([booking.model_dump()])

    # predict -> classe (0 ou 1) ; predict_proba -> [P(classe 0), P(classe 1)]
    annulation = bool(model.predict(features)[0])
    probabilite = float(model.predict_proba(features)[0, 1])

    return PredictionResponse(annulation=annulation, probabilite_annulation=probabilite)
