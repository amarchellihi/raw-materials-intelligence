"""Cache local des series d'indices (Parquet).

Deux raisons d'avoir un cache plutot que de reinterroger la source :
1. les sources publiques sont lentes et parfois indisponibles ; le pipeline
   doit rester executable hors ligne ;
2. la mise a jour est incrementale - on ne reecrit que les couples
   (date, indice) nouveaux ou revises, ce qui preserve l'historique deja
   telecharge si la source tronque sa profondeur.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .base import MarketDataSource


class IndexStore:
    def __init__(self, cache_dir: str | Path, filename: str = "indices.parquet") -> None:
        self.cache_dir = Path(cache_dir)
        self.path = self.cache_dir / filename

    # -- lecture ----------------------------------------------------------
    def exists(self) -> bool:
        return self.path.exists()

    @staticmethod
    def empty_frame() -> pd.DataFrame:
        """Table vide mais **typee**.

        `pd.DataFrame(columns=[...])` cree des colonnes de dtype `object`.
        Concatenee a des donnees reelles, une telle table contamine le type de
        la colonne `price`, qui devient `object` : les series restent
        lisibles et s'affichent normalement, mais `np.log` echoue plus loin
        dans le pipeline avec une erreur qui ne designe pas la cause. D'ou le
        typage explicite ici.
        """
        return pd.DataFrame(
            {
                "date": pd.Series(dtype="datetime64[ns]"),
                "index": pd.Series(dtype="object"),
                "price": pd.Series(dtype="float64"),
            }
        )

    def read(self) -> pd.DataFrame:
        if not self.exists():
            return self.empty_frame()
        frame = pd.read_parquet(self.path)
        frame["price"] = pd.to_numeric(frame["price"], errors="coerce")
        return frame.sort_values(["index", "date"]).reset_index(drop=True)

    # -- ecriture ---------------------------------------------------------
    def upsert(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Fusionne `frame` dans le cache ; les nouvelles valeurs gagnent."""
        incoming = MarketDataSource.validate(frame)
        existing = self.read()

        # Ne concatener que des tables non vides : meme typee, une table vide
        # peut faire basculer les dtypes selon la version de pandas.
        parts = [frame for frame in (existing, incoming) if not frame.empty]
        merged = pd.concat(parts, ignore_index=True) if parts else self.empty_frame()
        # `keep="last"` : la donnee fraichement recuperee remplace l'ancienne,
        # ce qui gere les revisions d'indices publies avec retard.
        merged = merged.drop_duplicates(subset=["date", "index"], keep="last")
        merged = merged.sort_values(["index", "date"]).reset_index(drop=True)

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        merged.to_parquet(self.path, index=False)
        return merged

    def coverage(self) -> pd.DataFrame:
        """Profondeur d'historique par indice - controle de fraicheur."""
        frame = self.read()
        if frame.empty:
            return pd.DataFrame(columns=["index", "start", "end", "n_points"])
        return (
            frame.groupby("index")["date"]
            .agg(start="min", end="max", n_points="count")
            .reset_index()
        )
