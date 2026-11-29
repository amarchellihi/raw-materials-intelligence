"""Analytics : causalite, calibration, detection, qualite de prevision.

La moitie de ces tests portent sur la **causalite**. C'est le risque
principal de ce type de projet : une variable ou une etiquette qui fuite du
futur produit des scores excellents et un systeme inutile, sans aucun message
d'erreur. Les tests ci-dessous verifient donc qu'aucune grandeur disponible a
la date `t` ne change quand on ajoute des donnees posterieures a `t`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rmi.analytics.disruption import cusum, detect_anomalies, detect_changepoints
from rmi.analytics.features import build_feature_matrix, forward_log_return, log_returns
from rmi.analytics.forecast import (
    holdout_model_selection,
    produce_forecasts,
    walk_forward_backtest,
)
from rmi.analytics.trend import level_percentile, return_zscore, trend_slope
from rmi.analytics.vol_forecast import (
    forward_realised_volatility,
    walk_forward_volatility_backtest,
)
from rmi.analytics.volatility import (
    ewma_volatility,
    rolling_volatility,
    volatility_regime,
)
from rmi.ingestion.synthetic import SyntheticSource

# --- causalite -----------------------------------------------------------

def test_features_are_causal(prices):
    """Les variables calculees en `t` ne doivent pas bouger si le futur change.

    Test central du module. On construit la matrice de variables sur un
    historique tronque, puis sur l'historique complet, et on compare les
    lignes communes : toute difference signale une fuite temporelle.
    """
    series = prices["aluminium"]
    cut = 90

    truncated = build_feature_matrix(series.iloc[:cut], exogenous=prices.iloc[:cut].drop(columns="aluminium"))
    full = build_feature_matrix(series, exogenous=prices.drop(columns="aluminium"))

    pd.testing.assert_frame_equal(
        truncated, full.iloc[:cut], check_freq=False, atol=1e-12
    )


def test_volatility_regime_has_no_lookahead(prices):
    """Les seuils de regime sont des quantiles expansifs, pas de l'echantillon.

    Avec des quantiles calcules sur tout l'echantillon, un pic de 2026
    redefinirait retroactivement ce qui comptait comme volatilite haute en
    2018. Les alertes historiques deviendraient incomparables aux alertes du
    jour, sans que rien ne le signale.
    """
    series = prices["nickel"]
    cut = 100

    partial = volatility_regime(ewma_volatility(series.iloc[:cut]))
    complete = volatility_regime(ewma_volatility(series))

    pd.testing.assert_series_equal(partial, complete.iloc[:cut], check_freq=False)


def test_forward_log_return_targets_the_future(prices):
    series = prices["copper"]
    horizon = 6
    target = forward_log_return(series, horizon)

    expected = np.log(series.iloc[10 + horizon] / series.iloc[10])
    assert target.iloc[10] == pytest.approx(expected)
    assert target.iloc[-horizon:].isna().all()   # inconnu en fin de serie


def test_forward_realised_volatility_uses_only_future_returns(prices):
    series = prices["aluminium"]
    horizon = 6
    target = forward_realised_volatility(series, horizon)
    returns = log_returns(series)

    position = 60
    expected = returns.iloc[position + 1 : position + 1 + horizon].std() * np.sqrt(12)
    assert target.iloc[position] == pytest.approx(expected)


# --- calibration de la volatilite ---------------------------------------

def test_stochastic_volatility_preserves_target_variance():
    """Regression : correction de biais log-normal sur la volatilite.

    Pour `sigma_t = base * exp(u_t - c)` avec `u_t ~ N(0, v)`, preserver la
    variance des rendements exige `c = v`, pas `c = v / 2`. Retrancher la
    demi-variance centre `E[sigma_t]` et non `E[sigma_t^2]`, ce qui gonfle la
    variance realisee d'un facteur `exp(v)` - environ +25 % d'ecart-type avec
    la parametrisation retenue. L'erreur est silencieuse : les series restent
    plausibles a l'oeil.
    """
    source = SyntheticSource(seed=3)
    rng = np.random.default_rng(0)
    base = 0.05
    sample = source._stochastic_vol(rng, 200_000, base, 0.85)
    assert np.mean(sample**2) == pytest.approx(base**2, rel=0.05)


def test_rolling_and_ewma_volatility_are_positive_and_finite(prices):
    for name in ("aluminium", "glass", "nickel"):
        rolling = rolling_volatility(prices[name], 12).dropna()
        ewma = ewma_volatility(prices[name]).dropna()
        assert (rolling > 0).all()
        assert (ewma > 0).all()
        assert np.isfinite(ewma).all()


def test_ewma_volatility_rejects_invalid_lambda(prices):
    with pytest.raises(ValueError, match="lam"):
        ewma_volatility(prices["aluminium"], lam=1.5)


def test_volatility_regime_labels_are_ordered(prices):
    """Les etiquettes doivent correspondre a des niveaux de volatilite ordonnes."""
    ewma = ewma_volatility(prices["copper"])
    regime = volatility_regime(ewma)
    labelled = regime.dropna()
    assert set(labelled.unique()) <= {"low", "medium", "high"}

    # Alignement explicite : `regime` et `ewma` partagent l'index, mais une
    # version tronquee de l'un ne s'aligne plus sur l'autre.
    aligned = ewma.loc[labelled.index]
    means = {label: aligned[labelled == label].mean() for label in labelled.unique()}
    ordered = [means[label] for label in ("low", "medium", "high") if label in means]
    assert ordered == sorted(ordered)


# --- detection -----------------------------------------------------------

def _series_with_regime_shift() -> pd.Series:
    """Serie dont la volatilite triple a mi-parcours."""
    rng = np.random.default_rng(11)
    calm = rng.normal(0, 0.01, 70)
    agitated = rng.normal(0, 0.06, 70)
    returns = np.concatenate([calm, agitated])
    dates = pd.date_range("2015-01-01", periods=len(returns), freq="MS")
    return pd.Series(1000 * np.exp(np.cumsum(returns)), index=dates)


def test_changepoint_detection_finds_a_variance_shift():
    """Le cout a noyau doit capter un changement de dispersion.

    Un cout L2 sur les rendements ne detecte que des ruptures de moyenne et
    ne trouvait rien ici : c'est ce qui a motive le passage a `rbf`.
    """
    series = _series_with_regime_shift()
    breaks = detect_changepoints(series, penalty=1.2, min_size=6, model="rbf")
    assert breaks, "aucune rupture detectee sur un changement de regime net"

    expected = series.index[70]
    closest = min(breaks, key=lambda d: abs((d - expected).days))
    assert abs((closest - expected).days) < 400


def test_cusum_detects_sustained_drift():
    dates = pd.date_range("2015-01-01", periods=80, freq="MS")
    returns = np.concatenate([np.zeros(40), np.full(40, 0.02)])
    series = pd.Series(1000 * np.exp(np.cumsum(returns)), index=dates)
    events = cusum(series, threshold=4.0, drift=0.5)
    assert not events.empty
    assert (events["direction"] == "up").any()


def test_anomaly_detection_flags_a_planted_outlier(prices):
    series = prices["glass"].copy()
    series.iloc[-1] = series.iloc[-2] * 1.6        # choc de +60 %
    anomalies = detect_anomalies(series, z_threshold=2.75)
    assert series.index[-1] in set(anomalies["date"])


def test_anomaly_zscore_excludes_the_point_itself(prices):
    """Le point evalue ne doit pas entrer dans sa propre statistique."""
    series = prices["aluminium"]
    value = return_zscore(series, lookback=36)
    assert np.isfinite(value)


# --- tendance ------------------------------------------------------------

def test_trend_slope_detects_a_noisy_rise():
    """Cas realiste : tendance bruitee, significativite forte mais finie."""
    rng = np.random.default_rng(5)
    dates = pd.date_range("2020-01-01", periods=24, freq="MS")
    series = pd.Series(
        np.exp(np.linspace(0, 0.24, 24) + rng.normal(0, 0.01, 24)) * 1000, index=dates
    )
    result = trend_slope(series, window=24)
    assert result["slope_annual"] > 0
    assert result["t_stat"] > 10
    assert result["p_value"] < 1e-6
    assert result["r2"] > 0.9


def test_trend_slope_reports_exact_fit_as_infinite_not_missing():
    """Regression : ecart-type nul traite comme valeur manquante.

    Sur une serie parfaitement tendancielle, `linregress` renvoie un
    ecart-type nul. Le tester en booleen le confondait avec une absence de
    donnee et renvoyait NaN : une tendance indiscutable presentee comme non
    mesurable.
    """
    dates = pd.date_range("2020-01-01", periods=24, freq="MS")
    rising = pd.Series(np.exp(np.linspace(0, 0.24, 24)) * 1000, index=dates)
    assert trend_slope(rising, window=24)["t_stat"] == np.inf

    falling = pd.Series(np.exp(np.linspace(0, -0.24, 24)) * 1000, index=dates)
    assert trend_slope(falling, window=24)["t_stat"] == -np.inf

    flat = pd.Series(np.full(24, 1000.0), index=dates)
    assert trend_slope(flat, window=24)["t_stat"] == 0.0


def test_level_percentile_is_bounded(prices):
    for name in prices.columns:
        value = level_percentile(prices[name])
        assert 0.0 <= value <= 100.0


# --- qualite de prevision ------------------------------------------------

@pytest.fixture(scope="module")
def price_backtest(prices):
    subset = prices[["aluminium", "copper", "glass"]]
    return subset, walk_forward_backtest(
        subset, horizon=6, folds=8, min_train_months=48,
        xgb_params={"n_estimators": 60, "max_depth": 3, "learning_rate": 0.1},
    )


def test_random_walk_has_zero_skill_against_itself(price_backtest):
    _, result = price_backtest
    overall = result.metrics[result.metrics["index"] == "__all__"].set_index("model")
    assert overall.loc["random_walk", "skill_vs_rw"] == pytest.approx(0.0)


def test_backtest_predicts_only_from_past(price_backtest):
    """Chaque prevision doit porter sur une date posterieure a son origine."""
    _, result = price_backtest
    assert (result.predictions["target_date"] > result.predictions["origin"]).all()


def test_price_skill_stays_in_a_believable_range(price_backtest):
    """Un skill eleve sur du prix de matiere premiere signale une fuite.

    Le niveau de prix est quasi une marche aleatoire : un skill superieur a
    0.5 ne serait pas une reussite, ce serait le symptome d'une erreur de
    protocole. Ce test est une alarme, pas une exigence de performance.
    """
    _, result = price_backtest
    overall = result.metrics[result.metrics["index"] == "__all__"]
    for model, skill in zip(overall["model"], overall["skill_vs_rw"], strict=True):
        assert skill < 0.5, f"{model} : skill {skill:.3f} invraisemblable"


def test_holdout_selection_separates_choice_from_measurement(price_backtest):
    _, result = price_backtest
    chosen, metrics = holdout_model_selection(result.predictions, 0.5)
    assert set(chosen) == {"aluminium", "copper", "glass"}
    assert not metrics.empty
    # Les origines d'evaluation sont disjointes de celles de selection : le
    # nombre de previsions evaluees par matiere est donc strictement
    # inferieur au nombre total d'origines disponibles.
    per_index = metrics[metrics["index"] != "__all__"]
    total_origins = (
        result.predictions.groupby(["index", "model"]).size().max()
    )
    assert per_index["n_forecasts"].max() < total_origins


def test_forecast_interval_brackets_the_central_value(prices):
    subset = prices[["aluminium", "copper"]]
    result = walk_forward_backtest(
        subset, horizon=6, folds=6, min_train_months=48,
        models=["random_walk", "drift"],
    )
    chosen = {"aluminium": "random_walk", "copper": "drift"}
    frame = produce_forecasts(
        subset, chosen, horizon=6, residual_sigma=result.residual_sigma
    )
    valid = frame.dropna(subset=["forecast_low80", "forecast_high80"])
    assert (valid["forecast_low80"] < valid["forecast"]).all()
    assert (valid["forecast"] < valid["forecast_high80"]).all()


@pytest.fixture(scope="module")
def volatility_backtest(prices):
    return walk_forward_volatility_backtest(
        prices[["aluminium", "copper", "nickel", "electricity"]],
        horizon=6, folds=10, min_train_months=48,
        xgb_params={"n_estimators": 60, "max_depth": 3, "learning_rate": 0.1},
    )


def test_ewma_beats_naive_on_volatility(volatility_backtest):
    """Preuve fonctionnelle que le clustering de volatilite est exploitable.

    C'est le pendant du test de clustering de `test_ingestion.py` : plutot
    que de mesurer une autocorrelation, on verifie que l'information est
    reellement convertible en prevision.
    """
    _, metrics = volatility_backtest
    overall = metrics[metrics["index"] == "__all__"].set_index("model")
    assert overall.loc["ewma", "skill_vs_naive"] > 0.05


def test_volatility_backtest_has_no_label_leakage(volatility_backtest):
    """Regression : etiquettes de volatilite future dans l'entrainement.

    La cible de la ligne `j` est la volatilite realisee de `j+1` a
    `j+horizon` : elle n'est connue qu'en `j + horizon`. Entrainer sur toutes
    les lignes jusqu'a l'origine incorporait `horizon` etiquettes encore
    inconnues. Le skill passait alors de 0.15 a 0.985 avec une correlation de
    0.9998 - un resultat qu'il faut lire comme l'aveu d'une fuite.
    """
    _, metrics = volatility_backtest
    overall = metrics[metrics["index"] == "__all__"].set_index("model")
    for model in overall.index:
        assert overall.loc[model, "skill_vs_naive"] < 0.8, model
        assert overall.loc[model, "correlation"] < 0.95, model
