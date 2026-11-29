"""Contrat commun a toutes les sources d'indices marche.

Le pipeline ne connait que cette interface. Passer d'un jeu synthetique a un
flux reel (Pink Sheet Banque mondiale, extraction LME, fichier fournisseur)
se fait en ajoutant une classe ici et en changeant une ligne de
`config/settings.yaml` - aucun module aval n'est touche.

Format pivot impose a toutes les sources : table longue
`[date, index, price]`, une ligne par couple (date, indice), triee, sans
doublon, index en minuscules.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

PIVOT_COLUMNS = ["date", "index", "price"]


class SourceError(RuntimeError):
    """Echec de recuperation ou donnees non conformes au format pivot."""


class MarketDataSource(ABC):
    """Source d'indices de prix matieres premieres."""

    name: str = "abstract"

    @abstractmethod
    def fetch(self, start: str, end: str, indices: list[str]) -> pd.DataFrame:
        """Retourne la table longue `[date, index, price]` sur la periode."""

    # -- utilitaires partages --------------------------------------------
    @staticmethod
    def validate(frame: pd.DataFrame) -> pd.DataFrame:
        """Verifie et normalise le format pivot.

        Appelee par chaque source avant de rendre la main : une source tierce
        qui change son schema doit echouer ici, bruyamment, et pas trois
        modules plus loin dans un merge silencieusement vide.
        """
        missing = set(PIVOT_COLUMNS) - set(frame.columns)
        if missing:
            raise SourceError(f"Colonnes manquantes dans la source : {sorted(missing)}")

        out = frame.loc[:, PIVOT_COLUMNS].copy()
        out["date"] = pd.to_datetime(out["date"])
        out["index"] = out["index"].astype(str).str.strip().str.lower()
        out["price"] = pd.to_numeric(out["price"], errors="coerce")

        if out["price"].isna().all():
            raise SourceError("Aucun prix numerique exploitable dans la source.")
        if (out["price"] <= 0).any():
            raise SourceError("Prix negatifs ou nuls : indice probablement mal mappe.")

        duplicated = out.duplicated(subset=["date", "index"]).sum()
        if duplicated:
            raise SourceError(f"{duplicated} couples (date, indice) en double.")

        return out.sort_values(["index", "date"]).reset_index(drop=True)

    @staticmethod
    def to_wide(frame: pd.DataFrame) -> pd.DataFrame:
        """Table longue -> matrice `date x indice`, pratique pour l'analyse."""
        wide = frame.pivot(index="date", columns="index", values="price")
        wide.columns.name = None
        return wide.sort_index()
