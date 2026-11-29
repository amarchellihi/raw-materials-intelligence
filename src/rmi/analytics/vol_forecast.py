"""Prevision de volatilite - la grandeur qui, elle, est previsible.

Pourquoi ce module existe
-------------------------
Le backtest de `forecast.py` donne un resultat sans ambiguite : sur ces
series, aucun modele ne bat durablement la marche aleatoire pour prevoir le
**niveau** de prix a six mois. Ce n'est pas un defaut d'implementation, c'est
une propriete connue des marches de matieres premieres, et la conclusion
correcte n'est pas de sophistiquer le modele jusqu'a ce qu'un backtest
devienne flatteur.

La conclusion correcte est de changer de grandeur cible. Les rendements sont
quasi imprevisibles, mais leur **dispersion** ne l'est pas : la volatilite
est fortement autocorrelee (clustering), donc partiellement previsible. Et
c'est justement la grandeur dont un acheteur a besoin, parce que la decision
qu'il prend n'est pas << le prix va-t-il monter ? >> mais << dois-je couvrir,
et sur quelle part du volume ? >>. Cette decision depend du risque, pas d'une
esperance de prix.

D'ou l'architecture de tout le projet : la prevision de prix sert de scenario
central neutre, et la prevision de volatilite alimente les intervalles, le
Monte Carlo d'impact et les seuils d'alerte.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .features import MONTHS_PER_YEAR, log_returns

VOL_MODELS = ("naive_realised", "ewma", "xgboost")


def realised_volatility(returns: pd.Series, window: int) -> pd.Series:
    """Volatilite realisee annualisee sur fenetre glissante fermee."""
    return returns.rolling(window).std() * np.sqrt(MONTHS_PER_YEAR)


def forward_realised_volatility(prices: pd.Series, horizon: int) -> pd.Series:
    """Cible : volatilite realisee sur les `horizon` mois a venir.

    A la date `t`, la valeur est l'ecart-type annualise des rendements des
    mois `t+1` a `t+horizon`. Elle n'est donc connue qu'en `t + horizon` :
    c'est bien une cible de prevision, pas une variable contemporaine.
    """
    returns = log_returns(prices)
    forward = returns.shift(-horizon).rolling(horizon).std() * np.sqrt(MONTHS_PER_YEAR)
    return forward


def _vol_features(prices: pd.Series) -> pd.DataFrame:
    """Variables de prevision de volatilite, toutes causales."""
    returns = log_returns(prices)
    absolute = returns.abs()
    features = pd.DataFrame(index=prices.index)

    for window in (3, 6, 12, 24):
        features[f"rv_{window}"] = realised_volatility(returns, window)
        features[f"absmean_{window}"] = absolute.rolling(window).mean()

    for lam in (0.85, 0.94):
        variance = (returns**2).ewm(alpha=1.0 - lam, adjust=False).mean()
        features[f"ewma_{int(lam * 100)}"] = np.sqrt(variance) * np.sqrt(MONTHS_PER_YEAR)

    # Pente de la structure par terme de volatilite : une vol courte tres
    # au-dessus de la vol longue signale un episode de stress en cours, qui
    # se degonfle statistiquement.
    features["term_slope"] = features["rv_3"] / features["rv_12"]
    features["ret_skew_12"] = returns.rolling(12).skew()
    features["ret_kurt_12"] = returns.rolling(12).kurt()
    features["drawdown_12"] = prices / prices.rolling(12).max() - 1.0

    return features.shift(1)   # decalage : rien de contemporain ne fuit


def walk_forward_volatility_backtest(
    wide: pd.DataFrame,
    horizon: int = 6,
    folds: int = 24,
    min_train_months: int = 48,
    xgb_params: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Backtest walk-forward de la prevision de volatilite.

    Trois modeles :
    - `naive_realised` : la volatilite des `horizon` derniers mois se
      reproduit. C'est la reference a battre, l'equivalent de la marche
      aleatoire pour les prix.
    - `ewma` : volatilite EWMA courante, qui pondere les observations
      recentes.
    - `xgboost` : apprentissage sur la structure par terme de volatilite et
      les moments d'ordre superieur.
    """
    from xgboost import XGBRegressor

    xgb_params = xgb_params or {}
    records: list[dict[str, Any]] = []

    for name in wide.columns:
        prices = wide[name].dropna()
        returns = log_returns(prices)
        features = _vol_features(prices)
        target = forward_realised_volatility(prices, horizon)

        last_origin = len(prices) - horizon - 1
        first_origin = max(min_train_months, last_origin - folds + 1)
        if first_origin > last_origin:
            continue

        for position in range(first_origin, last_origin + 1):
            origin_date = prices.index[position]
            actual = target.iloc[position]
            if pd.isna(actual):
                continue

            history_returns = returns.iloc[: position + 1]
            naive = float(realised_volatility(history_returns, horizon).iloc[-1])
            ewma_variance = (history_returns**2).ewm(alpha=1.0 - 0.94, adjust=False).mean()
            ewma = float(np.sqrt(ewma_variance.iloc[-1]) * np.sqrt(MONTHS_PER_YEAR))

            # Fuite temporelle a eviter ici : la cible de la ligne `j` est la
            # volatilite realisee de `j+1` a `j+horizon`, donc elle n'est
            # connue qu'en `j + horizon`. Entrainer sur toutes les lignes
            # jusqu'a l'origine incorporerait `horizon` etiquettes encore
            # inconnues a cette date. L'entrainement s'arrete donc a
            # `origine - horizon`.
            #
            # L'erreur est spectaculaire si on l'oublie : sur ce jeu de
            # donnees elle faisait passer le skill de ~0.15 a 0.985 avec une
            # correlation de 0.9998 - un resultat qu'il faut lire comme
            # l'aveu d'une fuite, jamais comme une reussite.
            train_end = position - horizon + 1
            train = (
                features.iloc[:train_end]
                .join(target.rename("__target__"))
                .dropna()
                if train_end > 0
                else pd.DataFrame()
            )
            if len(train) >= 36:
                model = XGBRegressor(
                    objective="reg:squarederror", random_state=0, n_jobs=1,
                    **{k: v for k, v in xgb_params.items() if k != "random_state"},
                )
                model.fit(train.drop(columns="__target__"), train["__target__"])
                candidate = features.iloc[[position]]
                boosted = (
                    float(model.predict(candidate)[0])
                    if not candidate.isna().to_numpy().any() else naive
                )
            else:
                boosted = naive

            for model_name, prediction in (
                ("naive_realised", naive), ("ewma", ewma), ("xgboost", boosted)
            ):
                if np.isnan(prediction):
                    continue
                records.append(
                    {
                        "index": name,
                        "origin": origin_date,
                        "model": model_name,
                        "predicted": prediction,
                        "actual": float(actual),
                    }
                )

    predictions = pd.DataFrame(records)
    if predictions.empty:
        return predictions, pd.DataFrame()
    return predictions, _vol_metrics(predictions)


def _vol_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    """Metriques de prevision de volatilite, skill relatif au modele naif."""
    def score(group: pd.DataFrame) -> pd.DataFrame:
        baseline = group[group["model"] == "naive_realised"]
        baseline_mae = float((baseline["actual"] - baseline["predicted"]).abs().mean())
        rows = []
        for model, subset in group.groupby("model"):
            error = subset["actual"] - subset["predicted"]
            mae = float(error.abs().mean())
            rows.append(
                {
                    "model": model,
                    "n_forecasts": int(len(subset)),
                    "mae": mae,
                    "rmse": float(np.sqrt((error**2).mean())),
                    "skill_vs_naive": (
                        float(1.0 - mae / baseline_mae) if baseline_mae else np.nan
                    ),
                    "correlation": float(
                        subset["predicted"].corr(subset["actual"])
                    ),
                }
            )
        return pd.DataFrame(rows).set_index("model")

    per_index = frame.groupby("index", group_keys=True).apply(score, include_groups=False)
    overall = score(frame).assign(index="__all__").reset_index()
    return pd.concat([overall, per_index.reset_index()], ignore_index=True)


def select_volatility_model(metrics: pd.DataFrame) -> dict[str, str]:
    """Modele de volatilite retenu par matiere, sur la MAE de backtest."""
    per_index = metrics[metrics["index"] != "__all__"]
    return {
        name: str(group.sort_values("mae")["model"].iloc[0])
        for name, group in per_index.groupby("index")
    }


def produce_volatility_forecasts(
    wide: pd.DataFrame,
    horizon: int = 6,
    chosen: dict[str, str] | None = None,
    xgb_params: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Volatilite annualisee attendue sur les `horizon` prochains mois.

    Sortie utilisee en aval pour :
    - l'intervalle de prevision de prix (dispersion a l'horizon) ;
    - le Monte Carlo d'impact budgetaire ;
    - les seuils d'alerte, qui doivent etre relatifs au risque courant et non
      absolus (un mouvement de 5 % sur le verre et sur le nickel ne sont pas
      le meme evenement).
    """
    from xgboost import XGBRegressor

    chosen = chosen or {}
    xgb_params = xgb_params or {}
    rows = []

    for name in wide.columns:
        prices = wide[name].dropna()
        returns = log_returns(prices)
        model_name = chosen.get(name, "ewma")

        naive = float(realised_volatility(returns, horizon).iloc[-1])
        ewma_variance = (returns**2).ewm(alpha=1.0 - 0.94, adjust=False).mean()
        ewma = float(np.sqrt(ewma_variance.iloc[-1]) * np.sqrt(MONTHS_PER_YEAR))

        if model_name == "xgboost":
            features = _vol_features(prices)
            target = forward_realised_volatility(prices, horizon)
            train = (
                features.iloc[: len(prices) - horizon]
                .join(target.rename("__target__"))
                .dropna()
            )
            if len(train) >= 36:
                model = XGBRegressor(
                    objective="reg:squarederror", random_state=0, n_jobs=1,
                    **{k: v for k, v in xgb_params.items() if k != "random_state"},
                )
                model.fit(train.drop(columns="__target__"), train["__target__"])
                candidate = features.iloc[[-1]]
                prediction = (
                    float(model.predict(candidate)[0])
                    if not candidate.isna().to_numpy().any() else ewma
                )
            else:
                prediction = ewma
        elif model_name == "naive_realised":
            prediction = naive
        else:
            prediction = ewma

        prediction = float(max(prediction, 1e-4))
        rows.append(
            {
                "index": name,
                "vol_model": model_name,
                "vol_forecast_annual": prediction,
                "vol_current_ewma": ewma,
                "vol_realised_6m": naive,
                # Dispersion attendue du log-prix a l'horizon : racine du temps.
                "sigma_horizon_log": prediction * np.sqrt(horizon / MONTHS_PER_YEAR),
            }
        )
    return pd.DataFrame(rows).set_index("index")
