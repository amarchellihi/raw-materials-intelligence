"""Tendance et intensite du mouvement de prix.

Un acheteur a besoin de trois reponses distinctes, souvent confondues :
1. **Ou va le prix ?** -> pente de tendance, et surtout sa significativite.
2. **Le dernier mouvement est-il anormal ?** -> z-score du rendement.
3. **Ou se situe-t-on dans l'historique ?** -> percentile du niveau.

La significativite compte autant que la pente : sur des series aussi bruitees,
une pente de +8 % par an non significative ne justifie aucune decision de
couverture, alors qu'une pente de +4 % hautement significative, oui.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .features import MONTHS_PER_YEAR, log_returns


def trend_slope(prices: pd.Series, window: int = 12) -> dict[str, float]:
    """Regression OLS du log-prix sur le temps, sur les `window` derniers mois.

    Retourne la pente annualisee, son t-stat et son p-value. Le t-stat est la
    grandeur qui dit s'il faut agir ; la pente seule ne le dit pas.
    """
    series = prices.dropna().iloc[-window:]
    if len(series) < 4:
        return {"slope_annual": np.nan, "t_stat": np.nan, "p_value": np.nan, "r2": np.nan}

    time = np.arange(len(series), dtype=float)
    result = stats.linregress(time, np.log(series.to_numpy(dtype=float)))

    # Un ecart-type nul signifie un ajustement exact, pas une valeur
    # manquante. Le traiter comme tel renvoyait NaN sur une serie
    # parfaitement tendancielle - donc une tendance indiscutable presentee
    # comme non mesurable. Le cas est rare sur des prix reels mais frequent
    # sur des series de test, ou il masque les erreurs qu'on cherche.
    # Une serie constante donne un ecart-type non pas nul mais NaN : les deux
    # cas sont degeneres et doivent etre traites ensemble.
    stderr = float(result.stderr)
    if stderr == 0.0 or not np.isfinite(stderr):
        if result.slope > 0:
            t_stat = np.inf
        elif result.slope < 0:
            t_stat = -np.inf
        else:
            t_stat = 0.0
    else:
        t_stat = float(result.slope / stderr)

    return {
        "slope_annual": float(result.slope * MONTHS_PER_YEAR),
        "t_stat": float(t_stat),
        "p_value": float(result.pvalue),
        "r2": float(result.rvalue**2),
    }


def momentum(prices: pd.Series, windows: tuple[int, ...] = (1, 3, 6, 12)) -> dict[str, float]:
    """Variations relatives sur plusieurs horizons."""
    series = prices.dropna()
    out: dict[str, float] = {}
    for window in windows:
        if len(series) > window:
            out[f"chg_{window}m"] = float(series.iloc[-1] / series.iloc[-1 - window] - 1.0)
        else:
            out[f"chg_{window}m"] = np.nan
    return out


def return_zscore(prices: pd.Series, lookback: int = 36) -> float:
    """Z-score du dernier log-rendement contre sa distribution recente.

    Fenetre fermee avant le dernier point : le rendement evalue n'entre pas
    dans le calcul de sa propre moyenne et de son propre ecart-type, sinon la
    statistique est mecaniquement attenuee.
    """
    returns = log_returns(prices).dropna()
    if len(returns) < lookback // 2:
        return np.nan
    history = returns.iloc[-lookback:-1]
    last = returns.iloc[-1]
    sigma = history.std()
    if not sigma or np.isnan(sigma):
        return np.nan
    return float((last - history.mean()) / sigma)


def level_percentile(prices: pd.Series, lookback: int | None = None) -> float:
    """Percentile du prix courant dans son historique (0-100)."""
    series = prices.dropna()
    if lookback:
        series = series.iloc[-lookback:]
    if len(series) < 12:
        return np.nan
    return float(stats.percentileofscore(series.to_numpy(), series.iloc[-1]))


def trend_table(wide: pd.DataFrame, window: int = 12) -> pd.DataFrame:
    """Synthese tendance, une ligne par indice."""
    rows = []
    for name in wide.columns:
        prices = wide[name].dropna()
        row: dict[str, object] = {"index": name, "last_price": float(prices.iloc[-1])}
        row.update(momentum(prices))
        row.update(trend_slope(prices, window=window))
        row["return_zscore"] = return_zscore(prices)
        row["level_percentile"] = level_percentile(prices)
        rows.append(row)
    return pd.DataFrame(rows).set_index("index")
