"""Source publique : Pink Sheet de la Banque mondiale (prix mensuels).

Portee reelle de cette source
-----------------------------
Le Pink Sheet est public, mensuel, profond (depuis 1960) et sans licence
restrictive, ce qui en fait la bonne source de reference pour les **metaux de
base et l'energie**. Il ne couvre PAS les aciers inoxydables ni les polymeres
techniques : ces indices relevent de fournisseurs commerciaux et passent par
`TabularSource`. Le pipeline combine donc les deux - c'est une contrainte du
monde reel, pas une limite de l'implementation.

Separation telechargement / parsing
-----------------------------------
`_download` est le seul point qui touche le reseau ; `parse` est une fonction
pure sur des octets. Consequence : la logique de parsing est couverte par les
tests unitaires sans acces reseau (cf. `tests/test_ingestion.py`), et un
changement de mise en page du fichier amont echoue sur une erreur explicite
au lieu de produire une table vide.
"""

from __future__ import annotations

import io

import pandas as pd

from .base import MarketDataSource, SourceError

DEFAULT_URL = (
    "https://thedocs.worldbank.org/en/doc/"
    "18675f1d1639c7a34d463f59263ba0a2-0050012025/related/CMO-Historical-Data-Monthly.xlsx"
)

# Intitules Pink Sheet -> indices internes. Les intitules amont sont instables
# d'une revision a l'autre ; la correspondance est donc declarative et le
# controle de couverture explicite plus bas.
COLUMN_MAP: dict[str, str] = {
    "Aluminum": "aluminium",
    "Copper": "copper",
    "Nickel": "nickel",
    "Zinc": "zinc",
    "Iron ore, cfr spot": "cold_rolled_steel",   # proxy amont, cf. docs/DATA.md
    "Natural gas, Europe": "electricity",        # proxy amont, cf. docs/DATA.md
}

SHEET_NAME = "Monthly Prices"


class WorldBankPinkSheetSource(MarketDataSource):
    name = "worldbank"

    def __init__(
        self,
        url: str = DEFAULT_URL,
        column_map: dict[str, str] | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.url = url
        self.column_map = column_map or dict(COLUMN_MAP)
        self.timeout = timeout

    # -- reseau (non teste unitairement, par construction) ---------------
    def _download(self) -> bytes:
        try:
            import httpx
        except ImportError as exc:  # pragma: no cover - dependance optionnelle
            raise SourceError(
                "httpx est requis pour la source worldbank : pip install '.[llm]'"
            ) from exc
        try:  # pragma: no cover - depend du reseau
            response = httpx.get(self.url, timeout=self.timeout, follow_redirects=True)
            response.raise_for_status()
            return response.content
        except Exception as exc:  # pragma: no cover
            raise SourceError(f"Telechargement du Pink Sheet impossible : {exc}") from exc

    # -- parsing (fonction pure, testee) ---------------------------------
    @staticmethod
    def _parse_period(value: object) -> pd.Timestamp | None:
        """Convertit le format Pink Sheet `1960M01` en horodatage."""
        text = str(value).strip()
        if "M" not in text:
            return None
        year, _, month = text.partition("M")
        try:
            return pd.Timestamp(year=int(year), month=int(month), day=1)
        except ValueError:
            return None

    def parse(self, payload: bytes, indices: list[str]) -> pd.DataFrame:
        try:
            raw = pd.read_excel(io.BytesIO(payload), sheet_name=SHEET_NAME, header=None)
        except Exception as exc:
            raise SourceError(f"Feuille '{SHEET_NAME}' illisible : {exc}") from exc

        # L'en-tete du Pink Sheet comporte plusieurs lignes de titres et
        # d'unites avant les donnees. On localise la ligne d'en-tete comme
        # celle qui contient le plus d'intitules connus.
        header_row, best = None, 0
        for position in range(min(12, len(raw))):
            hits = sum(
                1 for cell in raw.iloc[position].tolist()
                if str(cell).strip() in self.column_map
            )
            if hits > best:
                header_row, best = position, hits
        if header_row is None:
            raise SourceError(
                "Aucune colonne connue trouvee dans l'en-tete : la mise en page "
                "du Pink Sheet a probablement change, mettez COLUMN_MAP a jour."
            )

        frame = raw.iloc[header_row + 1 :].copy()
        frame.columns = [str(c).strip() for c in raw.iloc[header_row].tolist()]
        period_column = frame.columns[0]

        frame["date"] = frame[period_column].map(self._parse_period)
        frame = frame.dropna(subset=["date"])

        renamed = frame.rename(columns=self.column_map)
        available = [c for c in renamed.columns if c in indices]
        if not available:
            raise SourceError("Aucun des indices demandes n'est couvert par le Pink Sheet.")

        long = renamed.melt(
            id_vars=["date"], value_vars=available, var_name="index", value_name="price"
        )
        long["price"] = pd.to_numeric(long["price"], errors="coerce")
        return self.validate(long.dropna(subset=["price"]))

    # -- interface --------------------------------------------------------
    def coverage_gap(self, indices: list[str]) -> list[str]:
        """Indices demandes que cette source ne peut pas fournir."""
        return sorted(set(indices) - set(self.column_map.values()))

    def fetch(self, start: str, end: str, indices: list[str]) -> pd.DataFrame:
        frame = self.parse(self._download(), indices)
        mask = (frame["date"] >= pd.Timestamp(start)) & (frame["date"] <= pd.Timestamp(end))
        return frame.loc[mask].reset_index(drop=True)
