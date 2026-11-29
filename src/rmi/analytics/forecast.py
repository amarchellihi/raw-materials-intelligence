"""Prevision des indices et mesure honnete de sa qualite.

Le point de depart
------------------
Un prix de matiere premiere est tres proche d'une marche aleatoire. La
consequence pratique est brutale : **la meilleure prevision naive du prix dans
six mois est le prix d'aujourd'hui**, et un modele qui ne bat pas cette
reference n'apporte rien, quelle que soit sa sophistication.

Un MAPE de 8 % a six mois n'a donc aucune signification en soi. La seule
metrique qui en a est le *skill* relatif :

    skill = 1 - MAE(modele) / MAE(marche aleatoire)

Positif, le modele apporte de l'information ; nul ou negatif, il n'apporte
rien. Ce module calcule et publie systematiquement cette metrique, y compris
quand elle est defavorable aux modeles appris - c'est le resultat attendu sur
une partie des matieres, et le masquer rendrait tout le reste suspect.

Protocole de validation
-----------------------
Validation **walk-forward a fenetre expansive** : a chaque origine `t`, on
n'entraine que sur l'information disponible en `t`, et on evalue la prevision
faite pour `t + h`. Pas de validation croisee aleatoire (elle melangerait
passe et futur), pas de split unique (il ne donnerait qu'une observation de
l'erreur).

L'intervalle de prevision est construit a partir des **residus de backtest**,
pas de l'intervalle theorique du modele : il integre ainsi la mauvaise
specification du modele, et pas seulement son bruit suppose.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .features import build_feature_matrix, forward_log_return, log_returns

ForecastFn = Callable[[pd.Series, pd.DataFrame | None, int, dict[str, Any]], float]


# ---------------------------------------------------------------------------
# Modeles. Chacun renvoie un log-rendement cumule prevu sur `horizon` mois.
# Signature stateless volontaire : le modele ne voit que les donnees passees
# en argument, ce qui rend une fuite temporelle structurellement impossible.
# ---------------------------------------------------------------------------

def forecast_random_walk(
    prices: pd.Series, exog: pd.DataFrame | None, horizon: int, params: dict[str, Any]
) -> float:
    """Reference : le prix ne bouge pas. C'est la barre a franchir."""
    return 0.0


def forecast_drift(
    prices: pd.Series, exog: pd.DataFrame | None, horizon: int, params: dict[str, Any]
) -> float:
    """Marche aleatoire avec derive estimee sur tout l'historique disponible."""
    returns = log_returns(prices).dropna()
    if returns.empty:
        return 0.0
    return float(returns.mean() * horizon)


def forecast_sarimax(
    prices: pd.Series, exog: pd.DataFrame | None, horizon: int, params: dict[str, Any]
) -> float:
    """SARIMAX(1,1,1) sur le log-prix.

    L'ordre est volontairement fixe et minimal. Une selection d'ordre par AIC
    a chaque origine de backtest serait defendable, mais couterait un ordre de
    grandeur en temps de calcul pour un gain nul sur ce type de serie, ou la
    difference d'integration domine tout le reste.
    """
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    series = np.log(prices.astype(float)).dropna()
    if len(series) < 24:
        return 0.0
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = SARIMAX(
                series, order=(1, 1, 1), trend="c",
                enforce_stationarity=False, enforce_invertibility=False,
            ).fit(disp=False)
            predicted = float(fitted.forecast(steps=horizon).iloc[-1])
        return predicted - float(series.iloc[-1])
    except Exception:
        # Un echec de convergence ne doit pas interrompre un backtest de
        # plusieurs centaines d'ajustements : on retombe sur la reference.
        return 0.0


def forecast_xgboost(
    prices: pd.Series, exog: pd.DataFrame | None, horizon: int, params: dict[str, Any]
) -> float:
    """Gradient boosting sur variables retardees, cible = rendement cumule."""
    from xgboost import XGBRegressor

    features = build_feature_matrix(prices, exogenous=exog)
    target = forward_log_return(prices, horizon)

    frame = features.join(target.rename("__target__"))
    train = frame.dropna()
    if len(train) < 36:
        return 0.0

    model = XGBRegressor(
        objective="reg:squarederror",
        random_state=0,
        n_jobs=1,
        **{k: v for k, v in params.items() if k != "random_state"},
    )
    model.fit(train.drop(columns="__target__"), train["__target__"])

    latest = features.iloc[[-1]].ffill()
    if latest.isna().to_numpy().any():
        return 0.0
    return float(model.predict(latest)[0])


MODELS: dict[str, ForecastFn] = {
    "random_walk": forecast_random_walk,
    "drift": forecast_drift,
    "sarimax": forecast_sarimax,
    "xgboost": forecast_xgboost,
}


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------

@dataclass
class BacktestResult:
    predictions: pd.DataFrame
    metrics: pd.DataFrame
    residual_sigma: dict[str, float] = field(default_factory=dict)


def _metrics_from_predictions(frame: pd.DataFrame) -> pd.DataFrame:
    """Metriques par modele, dont le skill relatif a la marche aleatoire."""
    rows = []
    baseline = frame[frame["model"] == "random_walk"]
    baseline_mae = float((baseline["actual"] - baseline["predicted"]).abs().mean())

    for model, group in frame.groupby("model"):
        error = group["actual"] - group["predicted"]
        mae = float(error.abs().mean())
        rmse = float(np.sqrt((error**2).mean()))
        mape = float((error.abs() / group["actual"].abs()).mean() * 100)
        smape = float(
            (
                2 * error.abs() / (group["actual"].abs() + group["predicted"].abs())
            ).mean() * 100
        )
        # Precision directionnelle : le modele predit-il le bon sens de
        # variation ? Souvent plus actionnable qu'une erreur en niveau pour
        # une decision de couverture.
        actual_direction = np.sign(group["actual"] - group["last_price"])
        predicted_direction = np.sign(group["predicted"] - group["last_price"])
        considered = actual_direction != 0
        hit_rate = (
            float((actual_direction[considered] == predicted_direction[considered]).mean() * 100)
            if considered.any() else np.nan
        )
        rows.append(
            {
                "model": model,
                "n_forecasts": int(len(group)),
                "mae": mae,
                "rmse": rmse,
                "mape_pct": mape,
                "smape_pct": smape,
                "skill_vs_rw": float(1.0 - mae / baseline_mae) if baseline_mae else np.nan,
                "direction_accuracy_pct": hit_rate,
            }
        )
    return pd.DataFrame(rows).set_index("model").sort_values("mae")


def walk_forward_backtest(
    wide: pd.DataFrame,
    horizon: int = 6,
    folds: int = 8,
    min_train_months: int = 48,
    models: list[str] | None = None,
    xgb_params: dict[str, Any] | None = None,
    use_exogenous: bool = True,
) -> BacktestResult:
    """Backtest walk-forward sur tous les indices et tous les modeles."""
    selected = models or list(MODELS)
    unknown = sorted(set(selected) - set(MODELS))
    if unknown:
        raise ValueError(f"Modeles inconnus : {unknown}")
    if "random_walk" not in selected:
        selected = ["random_walk", *selected]   # indispensable au calcul du skill

    xgb_params = xgb_params or {}
    records: list[dict[str, Any]] = []

    for name in wide.columns:
        prices = wide[name].dropna()
        exog = wide.drop(columns=[name]) if use_exogenous else None

        # Origines evaluables : il faut `horizon` mois de recul pour connaitre
        # la verite terrain, et `min_train_months` d'historique pour entrainer.
        last_origin = len(prices) - horizon - 1
        first_origin = max(min_train_months, last_origin - folds + 1)
        if first_origin > last_origin:
            continue

        for position in range(first_origin, last_origin + 1):
            history = prices.iloc[: position + 1]
            exog_history = exog.iloc[: position + 1] if exog is not None else None
            last_price = float(history.iloc[-1])
            actual = float(prices.iloc[position + horizon])

            for model in selected:
                cumulative = MODELS[model](history, exog_history, horizon, xgb_params)
                records.append(
                    {
                        "index": name,
                        "origin": history.index[-1],
                        "target_date": prices.index[position + horizon],
                        "model": model,
                        "last_price": last_price,
                        "predicted": last_price * float(np.exp(cumulative)),
                        "actual": actual,
                    }
                )

    predictions = pd.DataFrame(records)
    if predictions.empty:
        return BacktestResult(predictions, pd.DataFrame())

    overall = _metrics_from_predictions(predictions)
    per_index = (
        predictions.groupby("index", group_keys=True)
        .apply(_metrics_from_predictions, include_groups=False)
        .reset_index()
    )

    # Ecart-type des residus en log, par indice, pour le meilleur modele :
    # alimente les intervalles de prevision et le Monte Carlo d'impact.
    sigma: dict[str, float] = {}
    for index_name, group in predictions.groupby("index"):
        best = (
            per_index[per_index["index"] == index_name]
            .sort_values("mae")["model"].iloc[0]
        )
        subset = group[group["model"] == best]
        log_error = np.log(subset["actual"] / subset["predicted"])
        sigma[index_name] = float(log_error.std(ddof=1)) if len(log_error) > 2 else np.nan

    metrics = pd.concat(
        [overall.assign(index="__all__").reset_index(), per_index], ignore_index=True
    )
    return BacktestResult(predictions, metrics, sigma)


def best_model_per_index(metrics: pd.DataFrame) -> dict[str, str]:
    """Modele retenu par indice : celui de MAE minimale sur le backtest."""
    per_index = metrics[metrics["index"] != "__all__"]
    return {
        name: group.sort_values("mae")["model"].iloc[0]
        for name, group in per_index.groupby("index")
    }


def produce_forecasts(
    wide: pd.DataFrame,
    chosen: dict[str, str],
    horizon: int = 6,
    xgb_params: dict[str, Any] | None = None,
    residual_sigma: dict[str, float] | None = None,
    use_exogenous: bool = True,
) -> pd.DataFrame:
    """Prevision a `horizon` depuis la fin des donnees, avec intervalle.

    L'intervalle a 80 % s'appuie sur l'ecart-type des residus de backtest du
    modele retenu. C'est un intervalle *empirique* : il refletre la
    performance reellement constatee hors echantillon, et non la confiance que
    le modele accorde a lui-meme.
    """
    xgb_params = xgb_params or {}
    residual_sigma = residual_sigma or {}
    rows = []

    for name in wide.columns:
        prices = wide[name].dropna()
        exog = wide.drop(columns=[name]) if use_exogenous else None
        model = chosen.get(name, "random_walk")
        cumulative = MODELS[model](prices, exog, horizon, xgb_params)

        last_price = float(prices.iloc[-1])
        central = last_price * float(np.exp(cumulative))
        sigma = residual_sigma.get(name, np.nan)
        if np.isnan(sigma):
            low = high = np.nan
        else:
            low = central * float(np.exp(-1.2816 * sigma))   # quantile 10 %
            high = central * float(np.exp(1.2816 * sigma))   # quantile 90 %

        rows.append(
            {
                "index": name,
                "model": model,
                "last_date": prices.index[-1],
                "last_price": last_price,
                "horizon_months": horizon,
                "forecast": central,
                "forecast_low80": low,
                "forecast_high80": high,
                "expected_change_pct": 100.0 * (central / last_price - 1.0),
                "residual_sigma_log": sigma,
            }
        )
    return pd.DataFrame(rows).set_index("index")


def holdout_model_selection(
    predictions: pd.DataFrame, selection_fraction: float = 0.5
) -> tuple[dict[str, str], pd.DataFrame]:
    """Selection de modele sur fenetre anterieure, evaluation sur la suivante.

    Pourquoi ce decoupage
    ---------------------
    Choisir, pour chaque matiere, le modele de MAE minimale *sur le backtest*
    puis publier cette MAE est un biais de selection classique. Avec quatre
    modeles et quelques dizaines d'origines, le gagnant est en partie le plus
    chanceux, et la performance annoncee n'est pas reproductible. Sur ce jeu
    de donnees, le skill du << meilleur modele par indice >> ressort ainsi
    nettement au-dessus de ce que la periode suivante confirme.

    Le protocole retenu separe donc les deux usages :
    - les premieres origines (`selection_fraction`) servent **uniquement** a
      choisir le modele par matiere ;
    - les origines suivantes servent **uniquement** a mesurer ce que ce choix
      donne reellement.

    La metrique publiee est celle de la seconde fenetre. Elle est plus basse
    que la metrique in-sample, et c'est la bonne.
    """
    if predictions.empty:
        return {}, pd.DataFrame()

    chosen: dict[str, str] = {}
    evaluation_rows: list[pd.DataFrame] = []

    for name, group in predictions.groupby("index"):
        origins = sorted(group["origin"].unique())
        if len(origins) < 4:
            chosen[name] = "random_walk"
            evaluation_rows.append(group)
            continue

        cut = max(2, int(len(origins) * selection_fraction))
        selection_origins, evaluation_origins = origins[:cut], origins[cut:]
        if not evaluation_origins:
            chosen[name] = "random_walk"
            continue

        selection = group[group["origin"].isin(selection_origins)]
        scores = (
            selection.assign(abs_error=(selection["actual"] - selection["predicted"]).abs())
            .groupby("model")["abs_error"].mean().sort_values()
        )
        chosen[name] = str(scores.index[0])
        evaluation_rows.append(group[group["origin"].isin(evaluation_origins)])

    if not evaluation_rows:
        return chosen, pd.DataFrame()

    evaluation = pd.concat(evaluation_rows, ignore_index=True)
    metrics = (
        evaluation.groupby("index", group_keys=True)
        .apply(_metrics_from_predictions, include_groups=False)
        .reset_index()
    )
    overall = _metrics_from_predictions(evaluation).assign(index="__all__").reset_index()
    full = pd.concat([overall, metrics], ignore_index=True)

    # Marque le modele effectivement retenu pour chaque matiere.
    full["selected"] = [
        chosen.get(row["index"]) == row["model"] for _, row in full.iterrows()
    ]
    return chosen, full


def selected_model_performance(
    chosen: dict[str, str], holdout_metrics: pd.DataFrame
) -> pd.DataFrame:
    """Performance hors echantillon des seuls modeles retenus."""
    if holdout_metrics.empty:
        return pd.DataFrame()
    rows = holdout_metrics[
        (holdout_metrics["index"] != "__all__") & (holdout_metrics["selected"])
    ]
    return rows.set_index("index")[
        ["model", "n_forecasts", "mae", "mape_pct", "skill_vs_rw", "direction_accuracy_pct"]
    ]
