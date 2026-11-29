"""Sources fichier : CSV et Excel fournis par l'utilisateur.

Cas d'usage reel : la plupart des indices de polymeres et d'aciers speciaux
viennent d'un abonnement (Argus, Platts, Fastmarkets) ou d'un extract
fournisseur, livres en CSV ou en Excel. Cette source les absorbe sans code
specifique grace a une table de correspondance de colonnes declaree en
configuration.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .base import MarketDataSource, SourceError


class TabularSource(MarketDataSource):
    """Lit un fichier large (`date` + une colonne par indice) ou deja long."""

    name = "tabular"

    def __init__(
        self,
        path: str | Path,
        column_map: dict[str, str] | None = None,
        date_column: str = "date",
        sheet_name: str | int = 0,
    ) -> None:
        self.path = Path(path)
        self.column_map = column_map or {}
        self.date_column = date_column
        self.sheet_name = sheet_name

    def _read_raw(self) -> pd.DataFrame:
        if not self.path.exists():
            raise SourceError(
                f"Fichier source introuvable : {self.path}. "
                f"Renseignez `ingestion.csv_path` ou basculez sur la source 'synthetic'."
            )
        suffix = self.path.suffix.lower()
        if suffix in {".xlsx", ".xls"}:
            return pd.read_excel(self.path, sheet_name=self.sheet_name)
        return pd.read_csv(self.path)

    def fetch(self, start: str, end: str, indices: list[str]) -> pd.DataFrame:
        raw = self._read_raw()

        if {"index", "price"}.issubset(raw.columns):
            long = raw.rename(columns={self.date_column: "date"})
        else:
            if self.date_column not in raw.columns:
                raise SourceError(
                    f"Colonne de date '{self.date_column}' absente. "
                    f"Colonnes vues : {list(raw.columns)[:12]}"
                )
            renamed = raw.rename(columns=self.column_map)
            keep = [c for c in renamed.columns if c in indices]
            if not keep:
                raise SourceError(
                    "Aucune colonne ne correspond aux indices demandes apres "
                    "application de la correspondance. Verifiez `column_map`."
                )
            long = renamed.melt(
                id_vars=[self.date_column],
                value_vars=keep,
                var_name="index",
                value_name="price",
            ).rename(columns={self.date_column: "date"})

        long = long.dropna(subset=["price"])
        frame = self.validate(long)
        frame = frame[frame["index"].isin(indices)]
        mask = (frame["date"] >= pd.Timestamp(start)) & (frame["date"] <= pd.Timestamp(end))
        return frame.loc[mask].reset_index(drop=True)
