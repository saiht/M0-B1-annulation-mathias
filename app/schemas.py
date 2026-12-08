"""Schémas Pydantic : format des entrées et des sorties de l'API."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# Comment lire les annotations ci-dessous :
#
#   champ: Literal["a", "b"]      la valeur doit être exactement "a" ou "b"
#   champ: int = Field(ge=0)      un entier supérieur ou égal à 0 (ge = « greater or equal »)
#   champ: str = Field(pattern=…) un texte qui respecte l'expression régulière
#
# Un champ sans valeur par défaut est obligatoire. Si une règle n'est pas
# respectée, FastAPI répond 422 avant même d'appeler la fonction de la route.

Mois = Literal[
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]  # fmt: skip


class Booking(BaseModel):
    """Une réservation, telle que saisie dans le logiciel de gestion hôtelière.

    Les noms de champs sont ceux du jeu de données d'entraînement :
    le modèle attend exactement ces colonnes.
    """

    # L'exemple affiché et pré-rempli dans Swagger (/docs)
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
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
                "required_car_parking_spaces": 1,
            }
        }
    )

    # --- Listes fermées : les seules valeurs que le modèle a vues à l'entraînement ---
    hotel: Literal["City Hotel", "Resort Hotel"]
    arrival_date_month: Mois
    deposit_type: Literal["No Deposit", "Non Refund", "Refundable"]
    customer_type: Literal["Contract", "Group", "Transient", "Transient-Party"]
    # Valeurs relevées dans l'échantillon de 1 000 réservations (data/) :
    # à élargir si le service réservations utilise un autre canal
    market_segment: Literal[
        "Aviation", "Complementary", "Corporate", "Direct", "Groups", "Offline TA/TO", "Online TA"
    ]

    # --- Pays : trop de valeurs pour une liste fermée, on vérifie seulement la forme ---
    # Code pays en majuscules, 2 ou 3 lettres ("FRA", "PRT"…). Un pays que le modèle
    # n'a jamais vu est accepté : son pipeline le range dans une catégorie « rare ».
    country: str = Field(pattern=r"^[A-Z]{2,3}$")

    # --- Nombres : jamais négatifs. Pas de plafond, pour ne pas refuser de vraies réservations ---
    lead_time: int = Field(ge=0, description="Jours entre la réservation et l'arrivée")
    stays_in_weekend_nights: int = Field(ge=0)
    stays_in_week_nights: int = Field(ge=0)
    adults: int = Field(ge=0)
    children: int = Field(ge=0)
    adr: float = Field(ge=0, description="Tarif moyen par nuit")
    previous_cancellations: int = Field(ge=0)
    total_of_special_requests: int = Field(ge=0)
    required_car_parking_spaces: int = Field(ge=0)


class PredictionResponse(BaseModel):
    """Réponse de /predict."""

    annulation: bool
    probabilite_annulation: float = Field(ge=0, le=1)


class ModelInfo(BaseModel):
    """Réponse de /info : la fiche d'identité du modèle servi."""

    nom: str
    version: str
    date_entrainement: date
    algorithme: str
    colonnes_attendues: list[str]
