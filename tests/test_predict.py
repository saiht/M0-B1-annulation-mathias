"""Tests de la route /predict.

La fixture `client` vient de conftest.py : elle démarre l'application
(donc charge le modèle) avant chaque test.
"""

import csv
import json
from pathlib import Path

import pytest

from app.schemas import Booking

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Une réservation valide, celle de l'exemple fourni. Chaque test en fait une copie
# et ne change que le champ qui l'intéresse.
RESERVATION = json.loads((DATA_DIR / "exemple_reservation.json").read_text(encoding="utf-8"))


def reservations_du_csv(nombre: int) -> list[dict]:
    """Les premières réservations de l'échantillon, réduites aux champs de l'API."""
    champs = list(Booking.model_fields)
    with (DATA_DIR / "hotel_bookings_sample.csv").open(encoding="utf-8") as fichier:
        lignes = [{champ: ligne[champ] for champ in champs} for ligne in csv.DictReader(fichier)]
    # On écarte les lignes sans pays : l'API exige ce champ
    return [ligne for ligne in lignes if ligne["country"]][:nombre]


# --- Cas valide ---------------------------------------------------------------


def test_predict_reservation_valide(client):
    response = client.post("/predict", json=RESERVATION)

    assert response.status_code == 200
    corps = response.json()
    # La réponse contient exactement les deux champs annoncés, du bon type
    assert set(corps) == {"annulation", "probabilite_annulation"}
    assert isinstance(corps["annulation"], bool)
    assert 0 <= corps["probabilite_annulation"] <= 1


# --- Tests paramétrés : la même fonction, rejouée avec plusieurs entrées ---------


@pytest.mark.parametrize("hotel", ["City Hotel", "Resort Hotel"])
def test_predict_accepte_les_deux_hotels(client, hotel):
    response = client.post("/predict", json={**RESERVATION, "hotel": hotel})

    assert response.status_code == 200


@pytest.mark.parametrize("reservation", reservations_du_csv(20))
def test_predict_sur_des_reservations_reelles(client, reservation):
    response = client.post("/predict", json=reservation)

    assert response.status_code == 200
    corps = response.json()
    assert 0 <= corps["probabilite_annulation"] <= 1
    # Prédiction et probabilité racontent la même histoire :
    # annulation prédite si, et seulement si, la probabilité atteint 0,5
    assert corps["annulation"] == (corps["probabilite_annulation"] >= 0.5)


def test_predict_distingue_un_profil_sur_dun_profil_a_risque(client):
    # Réservation tardive, avec parking et sans acompte : le client a peu de raisons d'annuler
    sur = {**RESERVATION, "lead_time": 2, "required_car_parking_spaces": 1}
    # Réservée 300 jours à l'avance, acompte non remboursable, client ayant déjà annulé
    a_risque = {
        **RESERVATION,
        "hotel": "City Hotel",
        "lead_time": 300,
        "deposit_type": "Non Refund",
        "previous_cancellations": 1,
        "required_car_parking_spaces": 0,
    }

    proba_sur = client.post("/predict", json=sur).json()["probabilite_annulation"]
    proba_risque = client.post("/predict", json=a_risque).json()["probabilite_annulation"]

    assert proba_sur < 0.5 < proba_risque


# --- Cas invalides : l'API répond 422 sans appeler le modèle ----------------------


@pytest.mark.parametrize(
    ("champ", "valeur"),
    [
        ("hotel", "Motel"),  # hors de la liste fermée
        ("arrival_date_month", "Novembre"),  # mois en français
        ("deposit_type", "Gratuit"),
        ("adults", -1),  # nombre négatif
        ("lead_time", -10),
        ("adr", -50.0),
        ("lead_time", "beaucoup"),  # mauvais type
        ("country", "france"),  # pas un code pays
    ],
)
def test_predict_refuse_une_valeur_invalide(client, champ, valeur):
    response = client.post("/predict", json={**RESERVATION, champ: valeur})

    assert response.status_code == 422
    # Le message d'erreur désigne bien le champ fautif
    assert response.json()["detail"][0]["loc"] == ["body", champ]


@pytest.mark.parametrize("champ", list(RESERVATION))
def test_predict_refuse_un_champ_manquant(client, champ):
    incomplete = {cle: valeur for cle, valeur in RESERVATION.items() if cle != champ}

    response = client.post("/predict", json=incomplete)

    assert response.status_code == 422


def test_le_service_survit_a_une_entree_invalide(client):
    # Critère 3 : une erreur 422 ne fait pas tomber le service
    client.post("/predict", json={**RESERVATION, "hotel": "Motel"})

    assert client.get("/health").status_code == 200
    assert client.post("/predict", json=RESERVATION).status_code == 200


# --- /predict/batch : plusieurs réservations en un appel ---------------------------


def test_batch_renvoie_une_prediction_par_reservation(client):
    reservations = reservations_du_csv(10)

    response = client.post("/predict/batch", json=reservations)

    assert response.status_code == 200
    corps = response.json()
    assert len(corps) == len(reservations)
    for prediction in corps:
        assert set(prediction) == {"annulation", "probabilite_annulation"}
        assert 0 <= prediction["probabilite_annulation"] <= 1


def test_batch_donne_les_memes_resultats_que_predict_dans_le_meme_ordre(client):
    reservations = reservations_du_csv(10)

    par_lot = client.post("/predict/batch", json=reservations).json()
    une_par_une = [client.post("/predict", json=r).json() for r in reservations]

    assert [p["annulation"] for p in par_lot] == [p["annulation"] for p in une_par_une]
    for lot, unitaire in zip(par_lot, une_par_une):
        # approx : les calculs par lot et unitaires peuvent différer à la dernière décimale
        assert lot["probabilite_annulation"] == pytest.approx(unitaire["probabilite_annulation"])


def test_batch_refuse_le_lot_entier_si_une_reservation_est_invalide(client):
    lot = [RESERVATION, {**RESERVATION, "hotel": "Motel"}, RESERVATION]

    response = client.post("/predict/batch", json=lot)

    assert response.status_code == 422
    # L'erreur désigne la position de la réservation fautive (1) et son champ
    assert response.json()["detail"][0]["loc"] == ["body", 1, "hotel"]


def test_batch_refuse_un_lot_vide(client):
    assert client.post("/predict/batch", json=[]).status_code == 422


def test_batch_refuse_un_lot_trop_grand(client):
    from app.main import BATCH_MAX

    response = client.post("/predict/batch", json=[RESERVATION] * (BATCH_MAX + 1))

    assert response.status_code == 422


def test_batch_refuse_une_reservation_seule_hors_liste(client):
    # Le corps doit être une liste, même pour une seule réservation
    assert client.post("/predict/batch", json=RESERVATION).status_code == 422
