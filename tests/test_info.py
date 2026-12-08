"""Tests de la route /info."""

import json
from pathlib import Path

from app.schemas import Booking

MODEL_INFO = json.loads(
    (Path(__file__).resolve().parent.parent / "model" / "model_info.json").read_text(encoding="utf-8")
)


def test_info_decrit_le_modele_servi(client):
    response = client.get("/info")

    assert response.status_code == 200
    corps = response.json()
    assert corps["nom"] == MODEL_INFO["model_name"]
    assert corps["version"] == MODEL_INFO["version"]
    assert corps["date_entrainement"] == MODEL_INFO["trained_on"]
    assert corps["algorithme"] == MODEL_INFO["algorithm"]
    assert corps["colonnes_attendues"] == MODEL_INFO["features"]


def test_les_colonnes_annoncees_sont_celles_que_predict_accepte(client):
    # Garde-fou : si le modèle change de colonnes, le schéma d'entrée doit suivre
    colonnes = client.get("/info").json()["colonnes_attendues"]

    assert sorted(colonnes) == sorted(Booking.model_fields)
