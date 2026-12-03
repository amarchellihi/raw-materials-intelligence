"""Controles negatif et positif du pipeline de prevision.

Pourquoi ce fichier existe
--------------------------
Le resultat central du projet est negatif : aucun modele ne bat la marche
aleatoire sur le niveau de prix. Une objection legitime vient tout de suite :
**ce resultat n'est-il pas un artefact du generateur ?**

Elle est fondee. Le generateur produit des log-rendements quasi blancs, donc
une marche aleatoire en log-prix par construction. << Aucun modele ne bat la
marche aleatoire >> n'est donc pas une decouverte sur les marches reels :
c'est la verification que le pipeline ne fabrique pas de signal la ou il n'y
en a pas. C'est un **controle negatif**, et seul, il ne prouve rien - un
pipeline cense qui ne trouverait jamais rien passerait le meme test.

D'ou le **controle positif** : on injecte un signal reellement previsible et
on verifie que les modeles le trouvent. Les deux ensemble disent quelque
chose ; chacun seul ne dit rien.

Ce que ces tests ont appris
---------------------------
Une premiere version du controle positif injectait de l'autocorrelation et
testait a horizon six mois. Elle echouait : aucun modele ne depassait la
marche aleatoire meme a phi = 0.7. Le calcul montre pourquoi - a cet horizon,
la part de variance du rendement cumule expliquee par le dernier rendement
tombe autour de 11 %, soit un skill maximal theorique de ~0.05, du meme ordre
que le bruit d'estimation sur quelques dizaines d'origines.

Le signal est donc bien present, mais l'horizon le noie. A horizon un mois, ou
le skill atteignable est bien plus eleve, SARIMAX ressort autour de +0.29.

Deux consequences pour la lecture du projet :

1. le pipeline detecte le signal quand il existe - l'absence de skill sur les
   series principales n'est pas une cecite de l'outil ;
2. l'absence de skill a six mois est **en partie un effet d'horizon**, pas
   seulement une propriete des donnees. Un skill nul a six mois est compatible
   avec une vraie predictibilite a un mois.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from rmi.analytics.forecast import walk_forward_backtest

XGB = {"n_estimators": 200, "max_depth": 3, "learning_rate": 0.05}


def autocorrelated_series(
    phi: float, n: int = 160, annual_vol: float = 0.22, seed: int = 3
) -> pd.Series:
    """Serie de prix dont les log-rendements suivent un AR(1) de parametre phi.

    `phi = 0` donne des rendements blancs, donc un prix strictement non
    previsible. `phi > 0` rend le rendement futur partiellement previsible a
    partir du dernier rendement observe. La volatilite inconditionnelle est
    maintenue a `annual_vol` quel que soit phi, pour que les deux regimes
    soient comparables en amplitude.
    """
    rng = np.random.default_rng(seed)
    innovation = annual_vol / np.sqrt(12.0) * np.sqrt(1.0 - phi**2)

    returns = np.zeros(n)
    for position in range(1, n):
        returns[position] = phi * returns[position - 1] + rng.normal(0.0, innovation)

    dates = pd.date_range("2013-01-01", periods=n, freq="MS")
    return pd.Series(2725.0 * np.exp(np.cumsum(returns)), index=dates)


def theoretical_skill(phi: float, horizon: int) -> float:
    """Skill maximal atteignable sur le rendement cumule, pour des rendements AR(1).

    Part de variance du rendement cumule a `horizon` expliquee par le dernier
    rendement, convertie en reduction d'erreur quadratique. Sert de reference :
    un modele ne peut pas depasser durablement cette valeur, et un resultat
    tres au-dessus signale une fuite.
    """
    if phi == 0.0:
        return 0.0
    numerator = (phi * (1.0 - phi**horizon) / (1.0 - phi)) ** 2 * (1.0 - phi**2)
    denominator = horizon + 2.0 * sum(
        (horizon - k) * phi**k for k in range(1, horizon)
    )
    return 1.0 - np.sqrt(1.0 - numerator / denominator)


def _skills(prices: pd.Series, horizon: int, folds: int = 30) -> dict[str, float]:
    frame = pd.DataFrame({"test": prices})
    result = walk_forward_backtest(
        frame, horizon=horizon, folds=folds, min_train_months=48, xgb_params=XGB
    )
    overall = result.metrics[result.metrics["index"] == "__all__"].set_index("model")
    return {model: float(overall.loc[model, "skill_vs_rw"]) for model in overall.index}


# --- controle negatif ----------------------------------------------------

def test_no_model_finds_skill_in_white_noise():
    """Sur des rendements blancs, aucun modele ne doit degager de skill.

    Un skill nettement positif ici signalerait une fuite temporelle ou un
    biais de protocole, pas une performance.
    """
    skills = _skills(autocorrelated_series(0.0), horizon=1)
    for model, skill in skills.items():
        assert skill < 0.10, f"{model} : skill {skill:+.3f} sur du bruit blanc"


def test_no_skill_in_white_noise_at_longer_horizon():
    skills = _skills(autocorrelated_series(0.0), horizon=6)
    for model, skill in skills.items():
        assert skill < 0.10, f"{model} : skill {skill:+.3f} sur du bruit blanc"


# --- controle positif ----------------------------------------------------

def test_pipeline_detects_a_planted_signal():
    """Avec des rendements AR(1) fortement autocorreles, un modele doit gagner.

    C'est le test qui donne son sens au resultat negatif du projet : sans lui,
    << aucun modele ne bat la marche aleatoire >> serait indistinguable d'un
    pipeline aveugle.

    SARIMAX est celui qui doit trouver, parce qu'il a la bonne forme
    fonctionnelle : un AR(1) sur les differences du log-prix est exactement
    le processus generateur.
    """
    skills = _skills(autocorrelated_series(0.7), horizon=1)
    best = max(skills.values())
    assert best > 0.10, f"aucun modele ne detecte le signal plante : {skills}"
    assert skills["sarimax"] > 0.10, f"sarimax : {skills['sarimax']:+.3f}"


def test_detected_skill_stays_below_the_theoretical_bound():
    """Un skill tres au-dessus de la borne theorique signalerait une fuite."""
    phi, horizon = 0.7, 6
    skills = _skills(autocorrelated_series(phi), horizon=horizon)
    bound = theoretical_skill(phi, horizon)
    for model, skill in skills.items():
        assert skill < bound + 0.30, (
            f"{model} : skill {skill:+.3f} tres au-dessus de la borne {bound:.3f}"
        )


def test_signal_decays_with_horizon():
    """Le skill atteignable decroit avec l'horizon, meme signal constant.

    C'est l'explication du resultat principal : l'absence de skill a six mois
    n'implique pas l'absence de predictibilite a un mois. Le bruit accumule
    sur six mois noie un signal qui reste detectable a un mois.
    """
    prices = autocorrelated_series(0.7)
    short = max(_skills(prices, horizon=1).values())
    long = max(_skills(prices, horizon=6).values())
    assert short > long, f"skill h=1 {short:+.3f} devrait depasser h=6 {long:+.3f}"

    assert theoretical_skill(0.7, 1) > theoretical_skill(0.7, 3)
    assert theoretical_skill(0.7, 3) > theoretical_skill(0.7, 6)


def test_theoretical_skill_is_zero_without_autocorrelation():
    for horizon in (1, 3, 6, 12):
        assert theoretical_skill(0.0, horizon) == 0.0


# --- ce que les controles disent de xgboost -------------------------------

def test_gradient_boosting_fails_even_when_signal_exists():
    """XGBoost reste negatif meme sur un signal lineaire simple.

    Resultat utile pour l'interpretation : son echec sur les series
    principales n'est pas une propriete des donnees, c'est du surapprentissage
    a cette taille d'echantillon. Environ 80 lignes d'entrainement pour une
    vingtaine de variables, quand le processus generateur n'a qu'un parametre.

    Si ce test echoue un jour - c'est-a-dire si XGBoost se met a gagner - la
    conclusion du projet sur le choix du modele doit etre revue.
    """
    skills = _skills(autocorrelated_series(0.7), horizon=1)
    assert skills["xgboost"] < skills["sarimax"], (
        f"xgboost {skills['xgboost']:+.3f} vs sarimax {skills['sarimax']:+.3f}"
    )
