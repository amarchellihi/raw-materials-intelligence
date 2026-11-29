"""Volatilite et regimes de volatilite."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import MONTHS_PER_YEAR, log_returns

REGIME_LABELS = ("low", "medium", "high")


def rolling_volatility(prices: pd.Series, window: int, annualise: bool = True) -> pd.Series:
    """Ecart-type glissant des log-rendements."""
    vol = log_returns(prices).rolling(window).std()
    return vol * np.sqrt(MONTHS_PER_YEAR) if annualise else vol


def ewma_volatility(
    prices: pd.Series, lam: float = 0.94, annualise: bool = True
) -> pd.Series:
    """Volatilite EWMA (convention RiskMetrics).

    Reagit plus vite qu'une fenetre glissante a un changement de regime, parce
    qu'elle pondere les observations recentes au lieu de leur donner le meme
    poids qu'a celles qui sortent de la fenetre.
    """
    if not 0.0 < lam < 1.0:
        raise ValueError("lam doit etre dans ]0, 1[.")
    squared = log_returns(prices) ** 2
    variance = squared.ewm(alpha=1.0 - lam, adjust=False).mean()
    vol = np.sqrt(variance)
    return vol * np.sqrt(MONTHS_PER_YEAR) if annualise else vol


def volatility_regime(
    vol: pd.Series,
    quantiles: tuple[float, float] = (0.33, 0.66),
    min_periods: int = 36,
) -> pd.Series:
    """Classe chaque date en regime bas / moyen / haut.

    Les seuils sont des quantiles **glissants expansifs** : a la date `t`, on
    ne compare la volatilite qu'a l'historique disponible jusqu'a `t`. Prendre
    les quantiles de l'echantillon complet serait plus lisible mais
    introduirait un biais de look-ahead : un pic de 2026 redefinirait
    retroactivement ce qui comptait comme << volatilite haute >> en 2018, et
    les alertes historiques seraient incomparables aux alertes du jour.
    """
    low_q, high_q = quantiles
    if not 0.0 < low_q < high_q < 1.0:
        raise ValueError("quantiles doit verifier 0 < bas < haut < 1.")

    lower = vol.expanding(min_periods=min_periods).quantile(low_q)
    upper = vol.expanding(min_periods=min_periods).quantile(high_q)

    regime = pd.Series(pd.NA, index=vol.index, dtype="object")
    regime[vol <= lower] = "low"
    regime[(vol > lower) & (vol <= upper)] = "medium"
    regime[vol > upper] = "high"
    regime[lower.isna() | vol.isna()] = pd.NA
    return regime


def volatility_table(
    wide: pd.DataFrame,
    windows: tuple[int, ...] = (3, 6, 12),
    ewma_lambda: float = 0.94,
    quantiles: tuple[float, float] = (0.33, 0.66),
) -> pd.DataFrame:
    """Tableau de synthese volatilite, une ligne par indice."""
    rows = []
    for name in wide.columns:
        prices = wide[name].dropna()
        ewma = ewma_volatility(prices, lam=ewma_lambda)
        regime = volatility_regime(ewma, quantiles=quantiles)
        row: dict[str, object] = {"index": name}
        for window in windows:
            row[f"vol_{window}m"] = rolling_volatility(prices, window).iloc[-1]
        row["vol_ewma"] = ewma.iloc[-1]
        row["vol_regime"] = regime.iloc[-1]
        row["months_in_regime"] = _months_in_current_regime(regime.dropna())
        rows.append(row)
    return pd.DataFrame(rows).set_index("index")


def _months_in_current_regime(regime: pd.Series) -> int:
    """Nombre de mois consecutifs passes dans le regime courant."""
    if regime.empty:
        return 0
    current = regime.iloc[-1]
    count = 0
    for value in reversed(regime.tolist()):
        if value != current:
            break
        count += 1
    return count
