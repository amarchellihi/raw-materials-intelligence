"""Scenarios << What if ? >> deterministes et simulation Monte Carlo.

Deux usages distincts
---------------------
Les **scenarios deterministes** repondent a une question posee : << et si
l'aluminium prend 15 % ? >>. Ils servent a instruire un arbitrage, pas a
estimer un risque : rien ne dit qu'un tel choc est probable.

La **simulation Monte Carlo** repond a la question inverse : << quelle est la
distribution de l'ecart budgetaire a l'horizon ? >>. Elle fournit les
quantiles qui permettent de provisionner et de dimensionner une couverture.

Le role de la correlation
-------------------------
C'est le point qui change le resultat du simple au double. Les matieres
premieres ne bougent pas independamment : les metaux de base partagent un
facteur macro, les polymeres partagent un facteur energie. Simuler chaque
matiere separement revient a supposer que les hausses des unes compensent les
baisses des autres, ce qui **sous-estime severement** la queue de
distribution du portefeuille. La simulation utilise donc la matrice de
correlation empirique des log-rendements, et le module publie l'ecart avec
l'hypothese d'independance pour que cette sous-estimation soit chiffree et
non supposee.

Forme lineaire de l'ecart
-------------------------
L'ecart net est affine en prix, ce qui rend la simulation exacte et
vectorisable sans boucle :

    ecart_net(P) = const + somme_i  coef_i * (P_i - P_budget,i)
    coef_i       = (1 - h_i) * V_budget,i + (V_attendu,i - V_budget,i)
    const        = effets volume + mix (deterministes)

`coef_i` se lit directement : la part non couverte du volume budgete, plus la
revision de volume. C'est la sensibilite en euros a un euro de variation du
prix unitaire.

Convention d'horizon - a lire avant d'interpreter les montants
--------------------------------------------------------------
Les volumes du portefeuille sont **annuels**, la dispersion de prix est celle
de l'**horizon de prevision** (six mois par defaut). Les montants simules
repondent donc a la question : << si le prix s'etablit au niveau de
l'horizon et s'y maintient sur le reste de l'exercice, quel est l'ecart
budgetaire annuel ? >>. C'est la convention d'un pilotage budgetaire, et elle
est volontairement conservatrice : elle ne moyenne pas le prix sur la
trajectoire, elle retient le niveau atteint.

Deux consequences a ne pas perdre de vue. D'une part, allonger l'horizon
elargit la distribution, ce qui est attendu. D'autre part, les montants ne
sont pas une perte realisee : la part couverte est deja figee, et le reste
s'achete au fil de l'annee a des prix moyens, donc moins disperses que le
prix ponctuel a l'horizon.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..config import Config
from .variance import variance_decomposition, variance_summary


@dataclass
class MonteCarloResult:
    quantiles: pd.Series
    samples: np.ndarray
    probability_above: dict[float, float]
    independent_quantiles: pd.Series
    correlation_uplift: float
    contributions: pd.DataFrame


def sensitivity_coefficients(config: Config) -> pd.Series:
    """Sensibilite de l'ecart net a une variation unitaire de prix."""
    return pd.Series(
        {
            key: (1.0 - position.hedge_ratio) * position.annual_volume
            + (position.volume_outlook - position.annual_volume)
            for key, position in config.positions.items()
        }
    )


def apply_shocks(spot: pd.Series, shocks: dict[str, float], config: Config) -> pd.Series:
    """Applique des chocs relatifs par matiere a un vecteur de prix.

    Les chocs sont declares par **nom de matiere** dans la configuration, et
    traduits ici vers les noms d'indices : la configuration metier ne doit
    pas avoir a connaitre la nomenclature des indices de marche.
    """
    shocked = spot.copy().astype(float)
    for material_key, magnitude in (shocks or {}).items():
        if material_key not in config.materials:
            raise KeyError(f"Choc declare sur une matiere inconnue : '{material_key}'")
        index_name = config.materials[material_key].market_index
        if index_name in shocked.index:
            shocked[index_name] = shocked[index_name] * (1.0 + float(magnitude))
    return shocked


def run_scenarios(
    config: Config,
    spot: pd.Series,
    forecast: pd.Series | None = None,
    scenarios: list[dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Evalue chaque scenario deterministe de la configuration.

    Le scenario de base part de la prevision centrale quand elle est
    disponible, du prix courant sinon. Les chocs s'appliquent **par-dessus**
    cette base : un choc de +15 % se lit comme << 15 % au-dessus de ce que
    l'on anticipe deja >>, et non comme un retour au prix spot.
    """
    base = forecast if forecast is not None else spot
    rows = []

    for scenario in scenarios or []:
        prices = apply_shocks(base, scenario.get("shocks", {}), config)
        decomposition = variance_decomposition(config, prices)
        summary = variance_summary(decomposition)
        worst = decomposition["net_variance"].astype(float)
        rows.append(
            {
                "scenario": scenario["id"],
                "label": scenario.get("label", scenario["id"]),
                "net_variance": float(summary["net_variance"]),
                "net_price_effect": float(summary["net_price_effect"]),
                "hedge_shield": float(summary["hedge_shield"]),
                "volume_effect": float(summary["volume_effect"]),
                "mix_effect": float(summary["mix_effect"]),
                "worst_material": str(worst.idxmax()),
                "worst_material_impact": float(worst.max()),
            }
        )
    return pd.DataFrame(rows).set_index("scenario")


def monte_carlo_variance(
    config: Config,
    spot: pd.Series,
    sigma_horizon: pd.Series,
    correlation: pd.DataFrame,
    forecast: pd.Series | None = None,
    n_simulations: int = 10_000,
    seed: int = 7,
    quantiles: tuple[float, ...] = (0.10, 0.50, 0.90),
    thresholds: tuple[float, ...] = (0.0, 5e6, 1e7),
) -> MonteCarloResult:
    """Distribution de l'ecart budgetaire net a l'horizon de prevision.

    Parameters
    ----------
    sigma_horizon
        Ecart-type du log-prix a l'horizon, par indice. Issu de la prevision
        de volatilite (`analytics.vol_forecast`), qui est la grandeur
        reellement previsible de ce systeme.
    correlation
        Matrice de correlation des log-rendements mensuels.
    forecast
        Prevision centrale. Sert d'esperance de la distribution ; a defaut,
        la distribution est centree sur le prix courant (hypothese de marche
        aleatoire, coherente avec le resultat du backtest de prix).
    """
    materials = list(config.positions)
    indices = [config.materials[key].market_index for key in materials]

    centre = forecast if forecast is not None else spot
    mu = np.array(
        [np.log(float(centre[name]) / float(spot[name])) for name in indices]
    )
    sigma = np.array([float(sigma_horizon.get(name, 0.0)) for name in indices])

    matrix = correlation.reindex(index=indices, columns=indices).to_numpy(dtype=float)
    matrix = np.nan_to_num(matrix, nan=0.0)
    np.fill_diagonal(matrix, 1.0)

    # Une matrice de correlation empirique est semi-definie positive, mais le
    # bruit numerique peut la rendre tout juste non factorisable. Le ridge
    # minimal garantit la factorisation sans deformer la structure.
    try:
        factor = np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError:
        factor = np.linalg.cholesky(
            matrix + np.eye(len(indices)) * 1e-8
        )

    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((n_simulations, len(indices)))
    correlated = noise @ factor.T
    simulated_prices = (
        np.array([float(spot[name]) for name in indices])
        * np.exp(mu + sigma * correlated)
    )

    coefficients = sensitivity_coefficients(config).reindex(materials).to_numpy(dtype=float)
    budget_prices = np.array([config.positions[key].budget_price for key in materials])

    # Partie deterministe : effets volume et mix, invariants aux prix.
    reference = variance_decomposition(config, spot)
    constant = float(
        reference["volume_effect"].sum() + reference["mix_effect"].sum()
    )

    deltas = simulated_prices - budget_prices
    samples = constant + deltas @ coefficients

    # Contre-factuel sans correlation, pour chiffrer la sous-estimation.
    independent = constant + (
        np.array([float(spot[name]) for name in indices])
        * np.exp(mu + sigma * noise)
        - budget_prices
    ) @ coefficients

    quantile_series = pd.Series(
        np.quantile(samples, quantiles), index=[f"p{int(q * 100)}" for q in quantiles]
    )
    independent_series = pd.Series(
        np.quantile(independent, quantiles),
        index=[f"p{int(q * 100)}" for q in quantiles],
    )

    spread = float(quantile_series.iloc[-1] - quantile_series.iloc[0])
    independent_spread = float(independent_series.iloc[-1] - independent_series.iloc[0])
    uplift = spread / independent_spread - 1.0 if independent_spread else np.nan

    contributions = pd.DataFrame(
        {
            "sensitivity_eur_per_unit": coefficients,
            "sigma_horizon_log": sigma,
            # Contribution a l'ecart-type du portefeuille, hors correlation.
            "standalone_risk_eur": np.abs(coefficients)
            * np.array([float(spot[name]) for name in indices])
            * sigma,
        },
        index=materials,
    ).sort_values("standalone_risk_eur", ascending=False)

    return MonteCarloResult(
        quantiles=quantile_series,
        samples=samples,
        probability_above={
            float(t): float((samples > t).mean()) for t in thresholds
        },
        independent_quantiles=independent_series,
        correlation_uplift=float(uplift),
        contributions=contributions,
    )
