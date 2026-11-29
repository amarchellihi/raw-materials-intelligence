"""Construction des variables explicatives.

Regle appliquee partout dans ce module : **toute variable disponible a la date
`t` ne doit utiliser que de l'information connue a `t`**. Les moyennes et
volatilites glissantes sont donc calculees en fenetre fermee a droite, puis
decalees d'un pas avant d'etre utilisees comme predicteurs. C'est la source
numero un de resultats de backtest flatteurs et faux dans ce genre de projet :
une moyenne mobile centree ou non decalee fait fuiter le futur et produit des
scores que la production ne reproduira jamais.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MONTHS_PER_YEAR = 12


def log_returns(prices: pd.Series) -> pd.Series:
    """Log-rendements mensuels."""
    return np.log(prices.astype(float)).diff()


def to_log_returns(wide: pd.DataFrame) -> pd.DataFrame:
    return np.log(wide.astype(float)).diff()


def ensure_float(frame: pd.DataFrame) -> pd.DataFrame:
    """Garantit des colonnes numeriques en sortie de cache."""
    return frame.astype(float)


def build_feature_matrix(
    prices: pd.Series,
    exogenous: pd.DataFrame | None = None,
    lags: tuple[int, ...] = (1, 2, 3, 6, 12),
    windows: tuple[int, ...] = (3, 6, 12),
) -> pd.DataFrame:
    """Matrice de variables pour la prevision d'un indice.

    Parameters
    ----------
    prices
        Serie de prix de l'indice cible, indexee par date.
    exogenous
        Autres indices. Seules leurs valeurs **retardees** sont utilisees : a
        la date `t`, le prix du cuivre du mois `t` n'est pas un predicteur
        legitime du prix de l'aluminium du mois `t + h` dans un systeme qui
        tourne en debut de mois.
    """
    # Cast unique en tete : les prix peuvent arriver en dtype `object` apres
    # un aller-retour par un cache, et `np.log` echoue alors sans designer la
    # cause reelle.
    log_prices = np.log(prices.astype(float))
    returns = log_returns(prices)
    features = pd.DataFrame(index=prices.index)

    for lag in lags:
        features[f"ret_lag{lag}"] = returns.shift(lag)

    for window in windows:
        rolled = returns.rolling(window)
        features[f"ret_mean{window}"] = rolled.mean().shift(1)
        features[f"ret_vol{window}"] = rolled.std().shift(1)
        features[f"mom{window}"] = log_prices.diff(window).shift(1)

    # Ecart au niveau moyen long : capte le retour a la moyenne partiel des
    # matieres premieres sans imposer de stationnarite.
    long_mean = log_prices.rolling(24, min_periods=12).mean()
    features["gap_long_mean"] = (log_prices - long_mean).shift(1)

    features["month_sin"] = np.sin(2 * np.pi * prices.index.month / 12)
    features["month_cos"] = np.cos(2 * np.pi * prices.index.month / 12)

    if exogenous is not None and not exogenous.empty:
        exo_returns = to_log_returns(exogenous)
        for column in exo_returns.columns:
            features[f"exo_{column}_lag1"] = exo_returns[column].shift(1)
            features[f"exo_{column}_mean3"] = (
                exo_returns[column].rolling(3).mean().shift(1)
            )

    return features


def forward_log_return(prices: pd.Series, horizon: int) -> pd.Series:
    """Cible : log-rendement cumule sur `horizon` mois a partir de `t`.

    Modeliser le rendement cumule plutot que le niveau evite d'apprendre la
    tendance de l'echantillon d'entrainement et rend la cible comparable
    entre matieres de niveaux de prix tres differents.
    """
    log_prices = np.log(prices.astype(float))
    return log_prices.shift(-horizon) - log_prices
