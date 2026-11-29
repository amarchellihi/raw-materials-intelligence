"""Collecte des indices de marche."""

from __future__ import annotations

from typing import Any

from .base import MarketDataSource, SourceError
from .store import IndexStore
from .synthetic import SyntheticSource
from .tabular import TabularSource
from .worldbank import WorldBankPinkSheetSource

__all__ = [
    "IndexStore",
    "MarketDataSource",
    "SourceError",
    "SyntheticSource",
    "TabularSource",
    "WorldBankPinkSheetSource",
    "build_source",
]


def build_source(ingestion_config: dict[str, Any]) -> MarketDataSource:
    """Instancie la source declaree dans `config/settings.yaml`."""
    kind = str(ingestion_config.get("source", "synthetic")).lower()

    if kind == "synthetic":
        return SyntheticSource(
            seed=int(ingestion_config.get("synthetic_seed", 20270201)),
            frequency=ingestion_config.get("frequency", "MS"),
        )
    if kind in {"csv", "excel", "tabular"}:
        return TabularSource(
            path=ingestion_config["csv_path"],
            column_map=ingestion_config.get("column_map"),
            date_column=ingestion_config.get("date_column", "date"),
        )
    if kind == "worldbank":
        return WorldBankPinkSheetSource(
            url=ingestion_config.get("worldbank_url") or None,
            column_map=ingestion_config.get("column_map"),
        )
    raise SourceError(
        f"Source inconnue : '{kind}'. Valeurs admises : synthetic, csv, worldbank."
    )
